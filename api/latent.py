"""Espacios latentes de los jueces y errores de TinyReader (análisis complementario, paper §7.6).

Sólo lee lo que escribe scripts/analyze_latent.py en experiments/latent/: el resumen con las
métricas y, por idioma, las coordenadas 2D de fonemas y palabras con sus rasgos.
"""
from __future__ import annotations

import json

from api.states import LANGUAGE_ORDER

from workspace import records_root  # noqa: E402

LATENT_DIR = records_root() / "latent"


def summary() -> dict:
    p = LATENT_DIR / "summary.json"
    if not p.exists():
        return {"available": False, "path": "experiments/latent/summary.json",
                "command": ".venv/bin/python scripts/analyze_latent.py"}
    s = json.loads(p.read_text(encoding="utf8"))
    s.pop("provenance", None)
    return {"available": True, "path": "experiments/latent/summary.json", **s}


def language(lang: str) -> dict:
    if lang not in LANGUAGE_ORDER:
        raise KeyError(lang)
    p = LATENT_DIR / f"{lang}.json"
    if not p.exists():
        raise FileNotFoundError(p)
    d = json.loads(p.read_text(encoding="utf8"))
    d["phonemes"].pop("linkage", None)
    return d
