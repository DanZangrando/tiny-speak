"""Corridas en disco: `runs/<id>/` con status.json, history.jsonl, provenance.json y log.txt.

El estado vive en archivos para sobrevivir a recargas y reinicios. La cola es
el conjunto de corridas con `status: queued`; el worker (api/worker.py) las toma.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from api import config_store, schema
from api.paths import REPO, runs_dir

TERMINAL = {"done", "failed", "cancelled"}


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def run_dir(run_id: str) -> Path:
    if not run_id or "/" in run_id or ".." in run_id:
        raise KeyError(run_id)
    return runs_dir() / run_id


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------


def get(run_id: str) -> dict | None:
    d = run_dir(run_id)
    st = read_json(d / "status.json")
    if st is None:
        return None
    st["provenance"] = read_json(d / "provenance.json")
    st["cancel_requested"] = (d / "cancel").exists()
    return st


def list_runs(step: str | None = None, status: str | None = None, language: str | None = None,
              model_type: str | None = None) -> list[dict]:
    out = []
    for d in runs_dir().iterdir():
        if not d.is_dir():
            continue
        st = read_json(d / "status.json")
        if not st:
            continue
        if step and st.get("step") != step:
            continue
        if status and st.get("status") != status:
            continue
        if language and st.get("language") != language:
            continue
        if model_type and st.get("model_type") != model_type:
            continue
        out.append(st)
    out.sort(key=lambda s: s.get("created", ""), reverse=True)
    return out


def history(run_id: str) -> list[dict]:
    p = run_dir(run_id) / "history.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def log_tail(run_id: str, lines: int = 80) -> str:
    p = run_dir(run_id) / "log.txt"
    if not p.exists():
        return ""
    return "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


# ---------------------------------------------------------------------------
# Escritura de estado (la usa el proceso de la tarea)
# ---------------------------------------------------------------------------


def update(run_id: str, **fields: Any) -> dict:
    p = run_dir(run_id) / "status.json"
    st = read_json(p, {})
    st.update(fields)
    st["updated"] = now()
    write_json(p, st)
    return st


# ---------------------------------------------------------------------------
# Modelos oficiales: runs/official.json {model_type: {lang: run_id}}
# Una corrida nueva nunca pisa la oficial: hay que promoverla.
# ---------------------------------------------------------------------------


def official() -> dict:
    return read_json(runs_dir() / "official.json", {}) or {}


def promote(run_id: str) -> dict:
    st = get(run_id)
    if not st:
        raise KeyError(run_id)
    if st.get("status") != "done" or not st.get("model_type"):
        raise ValueError("Sólo se promueve un entrenamiento terminado.")
    off = official()
    off.setdefault(st["model_type"], {})[st["language"]] = run_id
    write_json(runs_dir() / "official.json", off)
    return off


# ---------------------------------------------------------------------------
# Creación
# ---------------------------------------------------------------------------


class RunError(ValueError):
    def __init__(self, errors: list[dict]):
        super().__init__(errors)
        self.errors = errors


def _resolve_inputs(step: schema.Step, lang: str, inputs: dict) -> tuple[dict, list[dict]]:
    """Para cada modelo de entrada: run_id explícito o el oficial de ese idioma."""
    needed = schema.STEP_INPUTS.get(step.id, {})
    resolved: dict[str, str] = {}
    errors: list[dict] = []
    off = official()
    for mt in needed:
        given = inputs.get(mt)
        rid = given.get(lang) if isinstance(given, dict) else given
        rid = rid or off.get(mt, {}).get(lang)
        label = schema.MODEL_TYPES[mt].label
        if not rid:
            errors.append({"key": f"inputs.{mt}", "message": f"Falta una corrida terminada de {label} para {lang} (elegila o promové una como oficial)."})
            continue
        st = get(rid)
        if not st or st.get("model_type") != mt:
            errors.append({"key": f"inputs.{mt}", "message": f"{rid} no es una corrida de {label}."})
        elif st.get("status") != "done":
            errors.append({"key": f"inputs.{mt}", "message": f"La corrida {rid} de {label} no terminó."})
        elif st.get("language") != lang:
            errors.append({"key": f"inputs.{mt}", "message": f"La corrida {rid} es de {st.get('language')}, no de {lang}."})
        else:
            resolved[mt] = rid
    return resolved, errors


def create(step_id: str, params: dict | None, languages: list[str] | None, seeds: list[int] | None,
           inputs: dict | None = None) -> dict:
    if step_id not in schema.STEPS_BY_ID:
        raise RunError([{"key": "step", "message": f"Paso desconocido: {step_id}"}])
    step = schema.STEPS_BY_ID[step_id]
    if step.kind not in ("generate", "train"):
        raise RunError([{"key": "step", "message": f"{step.label} no se corre como tarea."}])
    base = config_store.current_values(step_id)["values"]
    clean, errors = schema.validate(step_id, {**base, **(params or {})})
    if errors:
        raise RunError(errors)

    batch_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    jobs: list[tuple[str | None, int | None, dict]] = []
    if step.kind == "generate":
        jobs.append((None, None, {}))
    else:
        langs = languages or config_store.languages()
        bad = [l for l in langs if l not in ("es", "fr", "en")]
        if bad:
            raise RunError([{"key": "languages", "message": f"Idioma no válido: {', '.join(bad)}"}])
        seed_list = seeds or [42]
        if any((not isinstance(s, int)) or isinstance(s, bool) or s < 0 for s in seed_list):
            raise RunError([{"key": "seeds", "message": "Las semillas son enteros ≥ 0."}])
        all_errors: list[dict] = []
        for lang in langs:
            resolved, errs = _resolve_inputs(step, lang, inputs or {})
            all_errors += errs
            for s in seed_list:
                jobs.append((lang, s, resolved))
        if all_errors:
            raise RunError(all_errors)

    run_ids = []
    created = now()
    for i, (lang, seed, resolved) in enumerate(jobs):
        rid = f"{batch_id}-{step_id}" + (f"-{lang}" if lang else "") + (f"-s{seed}" if seed is not None else "")
        status = {
            "id": rid, "batch_id": batch_id, "step": step_id, "step_label": step.label, "kind": step.kind,
            "queue": step.queue, "model_type": step.model_type, "language": lang, "seed": seed,
            "params": clean, "inputs": resolved, "split_ratios": config_store.split_ratios(),
            "status": "queued", "progress": 0.0, "message": "En cola", "error": None,
            "created": created, "order": i, "started": None, "finished": None, "outputs": {},
        }
        write_json(run_dir(rid) / "status.json", status)
        run_ids.append(rid)
    return {"batch_id": batch_id, "run_ids": run_ids}


def cancel(run_id: str) -> dict:
    st = get(run_id)
    if not st:
        raise KeyError(run_id)
    if st["status"] == "queued":
        return update(run_id, status="cancelled", message="Cancelada antes de empezar", finished=now())
    if st["status"] == "running":
        (run_dir(run_id) / "cancel").touch()
        return update(run_id, message="Cancelación pedida…")
    return st


# ---------------------------------------------------------------------------
# Procedencia
# ---------------------------------------------------------------------------


def git_info() -> dict:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return ""

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD") or None, "branch": git("rev-parse", "--abbrev-ref", "HEAD") or None,
            "dirty": bool(status)}


def versions() -> dict:
    import platform
    from importlib import metadata

    out = {"python": platform.python_version()}
    for pkg in ("torch", "pytorch-lightning", "numpy", "librosa", "gTTS", "fastapi"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def dataset_hash(cfg: dict | None = None) -> str:
    """Huella del listado de muestras en la configuración (lo que leen los entrenamientos)."""
    cfg = config_store.load() if cfg is None else cfg
    keys = ("generated_samples", "phoneme_samples")
    blob = {k: cfg.get(k) for k in keys}
    blob["visual"] = cfg.get("visual_dataset", {}).get("generated_images")
    return hashlib.sha256(json.dumps(blob, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
