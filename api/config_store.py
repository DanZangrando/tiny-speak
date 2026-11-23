"""Lectura y escritura de parámetros en data/master_dataset_config.json.

Es el mismo archivo que usa Streamlit: la app nueva y la vieja ven los mismos
valores vigentes mientras conviven.
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any

from api import schema
from api.paths import master_config_path


def load() -> dict:
    p = master_config_path()
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save(cfg: dict) -> None:
    p = master_config_path()
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=4, ensure_ascii=False)
    os.replace(tmp, p)


def _get(cfg: dict, path: str) -> Any:
    cur: Any = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _set(cfg: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    cur = cfg
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def current_values(step_id: str, cfg: dict | None = None) -> dict:
    """Valores vigentes de un paso, con su origen y avisos de rango.

    Un valor guardado fuera del rango del esquema no se corrige: se muestra
    con un aviso (ej. volumen 1.7 > 1.5, problema 5 de MIGRACION.md).
    """
    cfg = load() if cfg is None else cfg
    step = schema.STEPS_BY_ID[step_id]
    values: dict[str, Any] = {}
    origin: dict[str, str] = {}
    for p in step.params:
        if p.type == "derived" or p.config_path is None:
            continue
        if isinstance(p.config_path, list):
            raw = [_get(cfg, cp) for cp in p.config_path]
            v = raw if all(x is not None for x in raw) else None
        else:
            v = _get(cfg, p.config_path)
        if v is None:
            values[p.key] = p.default
            origin[p.key] = "default"
        else:
            values[p.key] = v
            origin[p.key] = "config"
    _, errors = schema.validate(step_id, values)
    return {"step": step_id, "values": values, "origin": origin, "warnings": errors}


def put_values(step_id: str, values: dict) -> dict:
    clean, errors = schema.validate(step_id, values)
    if errors:
        raise ValueError(errors)
    cfg = load()
    step = schema.STEPS_BY_ID[step_id]
    for p in step.params:
        if p.key not in clean or p.config_path is None:
            continue
        if isinstance(p.config_path, list):
            for cp, x in zip(p.config_path, clean[p.key]):
                _set(cfg, cp, x)
        else:
            _set(cfg, p.config_path, clean[p.key])
    save(cfg)
    return current_values(step_id, cfg)


def split_ratios(cfg: dict | None = None) -> dict:
    cfg = load() if cfg is None else cfg
    return _get(cfg, "experiment_config.split_ratios") or {}


def languages(cfg: dict | None = None) -> list[str]:
    cfg = load() if cfg is None else cfg
    return _get(cfg, "experiment_config.languages") or ["es", "en", "fr"]
