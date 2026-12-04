"""Valores vigentes de la app: qué configuración se propone por defecto en cada paso.

Viven en `runs/app_params.json` (estado local de la app, no versionado), con una
clave por paso. No es ciencia: los parámetros de entrenamiento están en las
configuraciones versionadas (configs/), que la app no escribe. `TINYSPEAK_RUNS_DIR`
cambia la carpeta (tests).
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from api import schema
from api.paths import runs_dir

LANGUAGES = ["es", "fr", "en"]


def _path() -> Path:
    return runs_dir() / "app_params.json"


def load() -> dict:
    p = _path()
    if not p.exists():
        return {}
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def save(cfg: dict) -> None:
    p = _path()
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, p)


def current_values(step_id: str, cfg: dict | None = None) -> dict:
    """Valores vigentes de un paso, con su origen y avisos (p. ej. una config que ya no existe)."""
    cfg = load() if cfg is None else cfg
    step = schema.STEPS_BY_ID[step_id]
    stored = cfg.get(step_id) if isinstance(cfg.get(step_id), dict) else {}
    values: dict[str, Any] = {}
    origin: dict[str, str] = {}
    for p in step.params:
        if p.type == "derived":
            continue
        if p.key in stored:
            values[p.key] = stored[p.key]
            origin[p.key] = "app"
        else:
            values[p.key] = p.default
            origin[p.key] = "default"
    _, errors = schema.validate(step_id, values)
    return {"step": step_id, "values": values, "origin": origin, "warnings": errors}


def put_values(step_id: str, values: dict) -> dict:
    clean, errors = schema.validate(step_id, values)
    if errors:
        raise ValueError(errors)
    cfg = load()
    cfg[step_id] = clean
    save(cfg)
    return current_values(step_id, cfg)


def languages(cfg: dict | None = None) -> list[str]:
    return list(LANGUAGES)
