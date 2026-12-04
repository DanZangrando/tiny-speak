"""Rutas del proyecto. Todo relativo a la raíz del repo; nada de rutas de esta PC."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
PIPELINE_YAML = REPO / "pipeline.yaml"
MIGRACION_MD = REPO / "MIGRACION.md"
WEB_OUT = REPO / "web" / "out"


def runs_dir() -> Path:
    """Carpeta de corridas. `TINYSPEAK_RUNS_DIR` la cambia (tests)."""
    p = Path(os.environ.get("TINYSPEAK_RUNS_DIR", REPO / "runs"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def fake_compute() -> bool:
    """Con `TINYSPEAK_FAKE_COMPUTE=1` las tareas usan un doble (tests, demo)."""
    return os.environ.get("TINYSPEAK_FAKE_COMPUTE", "") == "1"
