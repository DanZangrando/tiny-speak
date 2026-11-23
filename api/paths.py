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


def master_config_path() -> Path:
    """`data/master_dataset_config.json`; `TINYSPEAK_MASTER_CONFIG` la cambia (tests)."""
    return Path(os.environ.get("TINYSPEAK_MASTER_CONFIG", DATA / "master_dataset_config.json"))


def fake_compute() -> bool:
    """Con `TINYSPEAK_FAKE_COMPUTE=1` las tareas usan un doble (tests, demo)."""
    return os.environ.get("TINYSPEAK_FAKE_COMPUTE", "") == "1"
