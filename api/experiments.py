"""Corridas del experimento (corridas/<EXP-NNN|PRUEBA-NNN>/manifest.json) para la app.

Sólo lee los manifiestos que escribe scripts/run_experiment.py y lanza ese mismo script como
tarea de la cola (api/runs.py + api/worker.py): la app no corre etapas por su cuenta.

- ``listing()``: cada corrida con su estado, etapas, duración y si su paquete está publicado.
- ``log_tail(id, stage)``: las últimas líneas del log de una etapa.
- ``launch(...)``: crea una tarea «experiment» en la cola gpu. Antes comprueba lo mismo que exige el
  lanzador (árbol limpio; nunca dos corridas a la vez), para avisar en la app y no en un log.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import uuid
from datetime import datetime
from pathlib import Path

from api import runs
from api.paths import REPO

import workspace  # noqa: E402  (no carga torch)

STEP_ID = "experiment"
STEP_LABEL = {"experimento": "Experimento completo (EXP)", "prueba": "Corrida de prueba (PRUEBA, no citable)"}
_ID = re.compile(r"^(EXP|PRUEBA)-\d{3,}$")
# Lo mismo que utils/provenance.py: informes nuevos sin versionar de experiments/ y corridas/ no son
# cambios de código. Se repite acá porque importar utils carga torch.
OUTPUT_DIRS = ("experiments/", "corridas/")


def corridas_dir() -> Path:
    """corridas/ del repo; ``TINYSPEAK_CORRIDAS_DIR`` la cambia (tests)."""
    return Path(os.environ.get("TINYSPEAK_CORRIDAS_DIR") or workspace.CORRIDAS)


def _read(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def effective_status(m: dict) -> str:
    """«en_curso» sin proceso vivo es una corrida interrumpida (el lanzador la marca así al arrancar otra)."""
    st = m.get("status") or "desconocido"
    if st == "en_curso" and m.get("pid") is not None and not _alive(m.get("pid")):
        return "interrumpida"
    return st


def _summary(d: Path, m: dict) -> dict:
    pub = _read(d / "paquete" / "manifest.json") or {}
    stages = [{k: s.get(k) for k in ("id", "label", "status", "started", "finished", "seconds", "returncode", "log")}
              for s in m.get("stages", [])]
    g = m.get("git") or {}
    return {
        "id": m.get("id", d.name), "kind": m.get("kind"), "citable": bool(m.get("citable")),
        "status": effective_status(m), "status_raw": m.get("status"), "note": m.get("note") or "",
        "config": (m.get("config") or {}).get("name"), "started": m.get("started"), "finished": m.get("finished"),
        "seconds": m.get("seconds"), "failed_stage": m.get("failed_stage"), "warning": m.get("warning"),
        "git": {"commit": g.get("commit"), "branch": g.get("branch"), "dirty": g.get("dirty")},
        "host": {k: (m.get("host") or {}).get(k) for k in ("python", "gpu")},
        "stages": stages,
        "n_stages": len(stages), "n_done": sum(1 for s in stages if s.get("status") == "hecha"),
        "published": pub.get("published"), "manifest": f"corridas/{d.name}/manifest.json",
    }


def listing() -> dict:
    root = corridas_dir()
    rows = []
    if root.exists():
        for d in sorted(root.iterdir()):
            if not (d.is_dir() and _ID.match(d.name)):
                continue
            m = _read(d / "manifest.json")
            if m is not None:
                rows.append(_summary(d, m))
    rows.sort(key=lambda r: r.get("started") or "", reverse=True)
    active = [r for r in runs.list_runs(step=STEP_ID) if r.get("status") in ("queued", "running")]
    return {"root": "corridas/", "rows": rows, "app_runs": [{k: r.get(k) for k in ("id", "status", "progress", "message", "params")} for r in active],
            "configs": configs(),
            "note": "Cada corrida corre todas las etapas de configs/experiment/<nombre>.json en corridas/<ID>/. "
                    "Las PRUEBA tienen pocas épocas y no son citables."}


def manifest(exp_id: str) -> dict:
    if not _ID.match(exp_id or ""):
        raise KeyError(exp_id)
    m = _read(corridas_dir() / exp_id / "manifest.json")
    if m is None:
        raise KeyError(exp_id)
    return {**m, "status": effective_status(m), "status_raw": m.get("status")}


def log_tail(exp_id: str, stage: str, lines: int = 200) -> dict:
    m = manifest(exp_id)
    rec = next((s for s in m.get("stages", []) if s.get("id") == stage), None)
    if not rec:
        raise KeyError(stage)
    rel = rec.get("log") or ""
    p = (corridas_dir() / exp_id / rel).resolve()
    root = (corridas_dir() / exp_id).resolve()
    if not rel or root not in p.parents or not p.is_file():
        return {"id": exp_id, "stage": stage, "log": "", "path": None}
    text = p.read_text(encoding="utf8", errors="replace").splitlines()[-lines:]
    return {"id": exp_id, "stage": stage, "log": "\n".join(text), "path": f"corridas/{exp_id}/{rel}"}


# ---------------------------------------------------------------------------
# Lanzar
# ---------------------------------------------------------------------------


def configs() -> list[dict]:
    """configs/experiment/*.json: nombre y etapas (para --hasta)."""
    out = []
    for p in sorted((REPO / "configs" / "experiment").glob("*.json")):
        c = _read(p) or {}
        out.append({"name": p.stem, "stages": [{"id": s["id"], "label": s.get("label", s["id"])} for s in c.get("stages", [])]})
    return out


def git_dirty() -> list[str]:
    """Cambios que harían fallar al lanzador (git status, sin contar informes nuevos de experiments/ y corridas/)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ["no se pudo leer git status"]
    return [l for l in out.splitlines() if l.strip() and not (l.startswith("??") and l[3:].startswith(OUTPUT_DIRS))]


def argv_for(params: dict) -> list[str]:
    """Línea de comando del lanzador (relativa a la raíz del repo) para una tarea «experiment»."""
    argv = ["scripts/run_experiment.py", params.get("config") or "completo"]
    if params.get("prueba"):
        argv.append("--prueba")
        if params.get("hasta"):
            argv += ["--hasta", params["hasta"]]
    if params.get("nota"):
        argv += ["--nota", params["nota"]]
    return argv


def launch(prueba: bool, config: str = "completo", hasta: str | None = None, nota: str = "") -> dict:
    errors: list[dict] = []
    cfgs = {c["name"]: c for c in configs()}
    if config not in cfgs:
        errors.append({"key": "config", "message": f"No existe configs/experiment/{config}.json"})
    if hasta and not prueba:
        errors.append({"key": "hasta", "message": "«hasta» sólo vale en una corrida de prueba: el experimento corre completo."})
    if hasta and config in cfgs and hasta not in [s["id"] for s in cfgs[config]["stages"]]:
        errors.append({"key": "hasta", "message": f"{hasta} no es una etapa de {config}."})
    if errors:
        raise runs.RunError(errors)
    conflicts: list[dict] = []
    for r in runs.list_runs(step=STEP_ID):
        if r.get("status") in ("queued", "running"):
            conflicts.append({"key": "experiment", "message": f"Ya hay una corrida del experimento {'en cola' if r['status'] == 'queued' else 'corriendo'} ({r['id']})."})
    for row in listing()["rows"]:
        if row["status"] == "en_curso":
            conflicts.append({"key": "experiment", "message": f"{row['id']} está corriendo: esperar a que termine."})
    dirty = git_dirty()
    if dirty:
        conflicts.append({"key": "git", "message": "El árbol de git tiene cambios: commitear antes de correr el experimento ("
                          + ", ".join(dirty[:6]) + (" …" if len(dirty) > 6 else "") + ")."})
    if conflicts:
        raise ExperimentConflict(conflicts)

    params = {"config": config, "prueba": bool(prueba), "hasta": hasta or None, "nota": nota or ""}
    batch_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    rid = f"{batch_id}-{STEP_ID}-{'prueba' if prueba else 'exp'}"
    kind = "prueba" if prueba else "experimento"
    status = {
        "id": rid, "batch_id": batch_id, "step": STEP_ID, "step_label": STEP_LABEL[kind], "kind": "train", "queue": "gpu",
        "model_type": None, "language": None, "seed": None, "params": params, "config": config, "inputs": {},
        "output_dir": "corridas/", "status": "queued", "progress": 0.0, "message": "En cola", "error": None,
        "created": runs.now(), "order": 0, "started": None, "finished": None, "outputs": {},
        "unvalidated_judges": None, "allow_dirty": False, "command": " ".join(["python", *argv_for(params)]),
    }
    runs.write_json(runs.run_dir(rid) / "status.json", status)
    return {"batch_id": batch_id, "run_ids": [rid]}


class ExperimentConflict(runs.RunError):
    """Otra corrida en curso o árbol sucio: la API responde 409."""
