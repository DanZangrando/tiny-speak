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

from api import config_store, configs, reports, schema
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
    st["judge_gate"] = judge_gate(st) if st.get("model_type") in schema.JUDGE_MODEL_TYPES else None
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
        st["judge_gate"] = judge_gate(st) if st.get("model_type") in schema.JUDGE_MODEL_TYPES else None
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
# Compuerta de los jueces: judge_gate.json = {passed, metric, value, threshold, split, …}
# La escribe training/judge_gate.py junto al juez. La API sólo la lee: no decide umbrales.
# ---------------------------------------------------------------------------

JUDGE_GATE_FILE = "judge_gate.json"


def judge_gate(st: dict) -> dict:
    """Compuerta del juez que produjo (o produce) una corrida de la app."""
    out_dir = (st.get("outputs") or {}).get("dir") or st.get("output_dir")
    if not out_dir:
        return reports.gate_from(None, None)
    return reports.gate_at(out_dir)


def _override_record(gate: dict, action: str) -> dict:
    return {"allow_unvalidated_judge": True, "action": action, "at": now(), "gate": gate}


# ---------------------------------------------------------------------------
# Creación
# ---------------------------------------------------------------------------


class RunError(ValueError):
    def __init__(self, errors: list[dict]):
        super().__init__(errors)
        self.errors = errors


class JudgeGateRunError(RunError):
    """Las únicas fallas son jueces sin validar: la API responde 409."""


def _exists(rel: str, name: str) -> bool:
    return (reports.BASE / rel / name).is_file()


def check_inputs(step: schema.Step, cfg: str, lang: str, seed: int,
                 allow_unvalidated_judge: bool = False) -> tuple[list[dict], dict]:
    """Lo que tiene que existir antes de lanzar (leído de la configuración) y la compuerta de los jueces.

    Devuelve (errores, jueces usados sin validar). Un juez sin pasar la compuerta sólo entra con
    `allow_unvalidated_judge`, que queda en la corrida y en su procedencia.
    """
    errors: list[dict] = []
    unvalidated: dict[str, dict] = {}
    tag = f"{cfg}/{lang}/s{seed}"
    if step.runner == "centroids":
        d = configs.output_dir("judges", cfg, lang, seed)
        if not _exists(d, "best_model.ckpt"):
            errors.append({"key": "config", "message": f"No hay juez entrenado en {d} (falta best_model.ckpt)."})
        return errors, unvalidated
    out = configs.output_dir("judges" if step.runner == "judge" else step.runner, cfg, lang, seed)
    if _exists(out, "test_report.json"):
        errors.append({"key": "seeds", "message": f"Ya existe {out}: el lanzador no pisa una corrida terminada. Elegí otra semilla."})
    if step.runner == "judge":
        return errors, unvalidated
    try:
        step_dir = {"eyes": "eyes", "reader": "reader"}[step.runner or ""]
        cfg_raw = configs.load(step_dir, cfg)
        dirs = configs.input_dirs(step_dir, cfg, lang)
    except (KeyError, ValueError):
        return errors + [{"key": "config", "message": f"No existe la configuración {cfg}."}], unvalidated
    for key, d in dirs.items():
        label = configs.INPUT_LABELS[key]
        if key == "eyes":
            if cfg_raw.get("input") == "lectura" and not _exists(d, "imagined.pt"):
                errors.append({"key": f"inputs.{key}", "message": f"[{tag}] Falta {d}/imagined.pt: entrená TinyEyes antes ({label})."})
            continue
        if not _exists(d, "centroids.pt"):
            errors.append({"key": f"inputs.{key}", "message": f"[{tag}] Falta {d}/centroids.pt: entrená el juez y calculá sus centroides ({label})."})
        gate = reports.gate_at(d)
        if not gate["passed"]:
            if allow_unvalidated_judge:
                unvalidated[key] = {"dir": d, **_override_record(gate, "input")}
            else:
                errors.append({"key": f"inputs.{key}", "code": "judge_gate", "message": f"[{tag}] {label} ({d}): {gate['reason']}"})
    return errors, unvalidated


def create(step_id: str, params: dict | None, languages: list[str] | None, seeds: list[int] | None,
           allow_unvalidated_judge: bool = False, allow_dirty: bool = False) -> dict:
    if step_id not in schema.STEPS_BY_ID:
        raise RunError([{"key": "step", "message": f"Paso desconocido: {step_id}"}])
    step = schema.STEPS_BY_ID[step_id]
    if step.kind != "train" or not step.runner:
        raise RunError([{"key": "step", "message": f"{step.label} no se corre como tarea desde la app."}])
    base = config_store.current_values(step_id)["values"]
    clean, errors = schema.validate(step_id, {**base, **(params or {})})
    if errors:
        raise RunError(errors)
    cfgs = clean.get("configs") or [clean.get("config")]
    langs = languages or config_store.languages()
    bad = [l for l in langs if l not in ("es", "fr", "en")]
    if bad:
        raise RunError([{"key": "languages", "message": f"Idioma no válido: {', '.join(map(str, bad))}"}])
    seed_list = seeds if seeds is not None else [0]
    if not seed_list or any((not isinstance(s, int)) or isinstance(s, bool) or s < 0 for s in seed_list):
        raise RunError([{"key": "seeds", "message": "Las semillas son enteros ≥ 0."}])

    batch_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    jobs: list[tuple[str, str, int, dict]] = []
    all_errors: list[dict] = []
    out_step = {"judge": "judges", "centroids": "judges"}.get(step.runner, step.runner)
    # Una misma carpeta de salida no se lanza dos veces mientras la anterior está en cola o corriendo
    active = {r.get("output_dir") for r in list_runs(step=step_id) if r.get("status") in ("queued", "running")}
    for cfg in cfgs:
        for lang in langs:
            for s in seed_list:
                errs, unvalidated = check_inputs(step, cfg, lang, s, allow_unvalidated_judge)
                if configs.output_dir(out_step, cfg, lang, s) in active:
                    errs.append({"key": "seeds", "message": f"{configs.output_dir(out_step, cfg, lang, s)} ya está en la cola."})
                all_errors += errs
                jobs.append((cfg, lang, s, unvalidated))
    if all_errors:
        # Sólo jueces sin validar: 409 (conflicto con el estado del juez), no un pedido inválido
        if all(e.get("code") == "judge_gate" for e in all_errors):
            raise JudgeGateRunError(all_errors)
        raise RunError(all_errors)

    run_ids = []
    created = now()
    for i, (cfg, lang, seed, unvalidated) in enumerate(jobs):
        rid = f"{batch_id}-{step_id}-{cfg}-{lang}-s{seed}"
        status = {
            "id": rid, "batch_id": batch_id, "step": step_id, "step_label": step.label, "kind": step.kind,
            "queue": step.queue, "model_type": step.model_type, "language": lang, "seed": seed,
            "params": {**clean, "config": cfg} if "configs" in clean else clean, "config": cfg,
            "inputs": configs.input_dirs(out_step, cfg, lang) if step.runner in ("eyes", "reader") else {},
            "output_dir": configs.output_dir(out_step, cfg, lang, seed),
            "status": "queued", "progress": 0.0, "message": "En cola", "error": None,
            "created": created, "order": i, "started": None, "finished": None, "outputs": {},
            "unvalidated_judges": unvalidated or None, "allow_dirty": bool(allow_dirty),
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
    for pkg in ("torch", "pytorch-lightning", "numpy", "librosa", "fastapi"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def config_hash(step: str, name: str) -> str | None:
    """Huella del archivo de configuración que se le pasa al lanzador."""
    from api.configs import CONFIGS, STEP_DIRS

    p = CONFIGS / STEP_DIRS.get(step, step) / f"{name}.json"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None
