"""Configuraciones versionadas de los pasos 1–3 (configs/<paso>/<nombre>.json), como datos.

La app no las escribe: las lista, las muestra y las pasa por nombre a los lanzadores
(scripts/run_judge.py, scripts/run_step.py). De acá salen también las carpetas de las
corridas que una configuración usa como entrada (juez de fonemas, juez de palabras, TinyEyes).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from api.paths import REPO

CONFIGS = REPO / "configs"
# Paso del lanzador → carpeta de configs y de corridas (runs/<carpeta>/…)
STEP_DIRS = {"judges": "judges", "eyes": "eyes", "reader": "reader"}
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def _dir(step: str) -> Path:
    if step not in STEP_DIRS:
        raise KeyError(step)
    return CONFIGS / STEP_DIRS[step]


def names(step: str, judge: str | None = None) -> list[str]:
    """Nombres de configuraciones de un paso; para los jueces, filtrables por tipo (phonemes | words)."""
    d = _dir(step)
    if not d.exists():
        return []
    out = []
    for f in sorted(d.glob("*.json")):
        if judge:
            try:
                if json.loads(f.read_text(encoding="utf-8")).get("judge") != judge:
                    continue
            except ValueError:
                continue
        out.append(f.stem)
    return out


def load(step: str, name: str) -> dict:
    if not _NAME.match(name or ""):
        raise KeyError(name)
    f = _dir(step) / f"{name}.json"
    if not f.is_file():
        raise KeyError(name)
    return json.loads(f.read_text(encoding="utf-8"))


def describe(step: str, name: str) -> dict:
    """Una configuración para mostrar: su texto (_doc), sus valores y de qué corridas depende."""
    cfg = load(step, name)
    return {"step": step, "name": name, "path": f"configs/{STEP_DIRS[step]}/{name}.json", "doc": cfg.get("_doc", ""),
            "values": {k: v for k, v in cfg.items() if not k.startswith("_")},
            "inputs": {k: cfg[k] for k in INPUT_KEYS if k in cfg}}


def listing(step: str) -> list[dict]:
    out = []
    for n in names(step):
        try:
            out.append(describe(step, n))
        except (KeyError, ValueError):
            continue
    return out


# Claves de una configuración que apuntan a la carpeta de otra corrida ({lang} se completa)
INPUT_KEYS = ("phoneme_judge", "word_judge", "eyes")
INPUT_LABELS = {"phoneme_judge": "Juez de fonemas", "word_judge": "Juez de palabras", "eyes": "TinyEyes"}


def input_dirs(step: str, name: str, lang: str) -> dict[str, str]:
    """{clave: carpeta relativa al repo} de las corridas que usa la configuración para `lang`."""
    cfg = load(step, name)
    return {k: str(cfg[k]).format(lang=lang) for k in INPUT_KEYS if k in cfg}


def output_dir(step: str, name: str, lang: str, seed: int) -> str:
    """Carpeta que escribe el lanzador (relativa al repo): runs/<paso>/<config>/<lang>/s<seed>."""
    return f"runs/{STEP_DIRS[step]}/{name}/{lang}/s{seed}"
