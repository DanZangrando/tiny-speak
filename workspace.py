"""Dónde lee y escribe cada paso: el repo (exploración) o la carpeta de una corrida del experimento.

Dos formas de correr:
- **Exploración** (por defecto): cada lanzador escribe en runs/ (checkpoints, no versionado) y en
  experiments/ (copia citable). Sirve para reentrenar con otros parámetros y probar.
- **Experimento** (scripts/run_experiment.py): todo se corre de punta a punta en
  corridas/<EXP-NNN>/, que tiene la misma estructura (runs/, experiments/) más lo que en
  exploración es compartido y se regenera en cada corrida: las reglas por letra (lexicon/) y las
  imágenes de letras (letters/). Ningún paso lee nada de fuera de esa carpeta salvo las entradas
  fijas (vocabulario, alineaciones, audio, fuentes), cuya huella queda en el manifiesto.

La variable de entorno ``TINYSPEAK_WORKSPACE`` (la pone run_experiment.py) elige la carpeta.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORRIDAS = ROOT / "corridas"


def base() -> Path:
    w = os.environ.get("TINYSPEAK_WORKSPACE")
    if not w:
        return ROOT
    p = Path(w)
    return p if p.is_absolute() else ROOT / p


def in_experiment() -> bool:
    return base() != ROOT


def experiment_id() -> str | None:
    return base().name if in_experiment() else None


def runs_root() -> Path:
    return base() / "runs"


def records_root() -> Path:
    return base() / "experiments"


def resolve(path: str | Path) -> Path:
    """Una ruta relativa de una configuración (``runs/judges/...``) se lee desde la carpeta activa."""
    p = Path(path)
    return p if p.is_absolute() else base() / p


def rules_path(lang: str) -> Path:
    """Reglas por letra: en un experimento se regeneran dentro de la corrida."""
    if in_experiment():
        return base() / "lexicon" / lang / "letter_rules.json"
    return ROOT / "data" / "lexicon" / lang / "letter_rules.json"


def letters_dir() -> Path:
    """Imágenes de letras para TinyEyes: en un experimento se renderizan dentro de la corrida."""
    if in_experiment():
        return base() / "letters"
    return ROOT / "data" / "visual" / "letters"


def lexicon_input(lang: str) -> Path:
    """Entradas fijas del léxico (vocab.tsv, align.tsv, units.json): siempre las del repo."""
    return ROOT / "data" / "lexicon" / lang


# ---- modo prueba: el mismo experimento con pocas épocas, para comprobar que corre de punta a punta ----
SMOKE_EPOCHS = {"judges": 1, "eyes": 2, "reader": 3}


def smoke() -> bool:
    return os.environ.get("TINYSPEAK_SMOKE", "") == "1"


def apply_smoke(step: str, cfg: dict) -> dict:
    """En una corrida de prueba (no citable) baja las épocas; si no, devuelve la configuración igual."""
    if not smoke() or step not in SMOKE_EPOCHS:
        return cfg
    out = {**cfg, "epochs": SMOKE_EPOCHS[step], "_prueba": "épocas reducidas: corrida de prueba, no citable"}
    if step in ("eyes", "reader"):
        # Con 1 época los jueces no pasan su compuerta; la prueba sólo comprueba que la cadena corre,
        # así que sigue y lo deja registrado (allowed_unvalidated en judge_gates del informe).
        out["allow_unvalidated_judge"] = True
    return out
