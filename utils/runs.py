"""Carpetas y registro de corridas de los pasos 1–3 (jueces, TinyEyes, TinyReader).

Cada corrida vive en runs/<paso>/<config>/<lang>/<condición?>/s<seed>/ (no versionado, con
checkpoints) y deja una copia citable en experiments/<paso>/... (versionada). Se niega a pisar una
corrida terminada salvo ``overwrite`` y a correr con el árbol de git modificado salvo ``allow_dirty``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require_clean(allow_dirty: bool) -> None:
    from utils.provenance import git_info

    if git_info(ROOT)["dirty"] and not allow_dirty:
        raise SystemExit("el árbol de git tiene cambios: commitear antes de correr, o --allow-dirty")


def run_dirs(step: str, *parts: str, overwrite: bool = False, done_file: str = "test_report.json"):
    from workspace import records_root, runs_root

    out = runs_root() / step / Path(*parts)
    rec = records_root() / step / Path(*parts)
    if (out / done_file).exists() and not overwrite:
        raise SystemExit(f"ya existe {out}; usar --overwrite para repetirla")
    if out.exists():
        shutil.rmtree(out)  # sólo con overwrite (o corrida interrumpida): la carpeta es de esta corrida
    out.mkdir(parents=True)
    return out, rec


def publish(out: Path, rec: Path, files) -> None:
    rec.mkdir(parents=True, exist_ok=True)
    for f in files:
        if (out / f).exists():
            shutil.copy2(out / f, rec / f)


def load_config(step: str, name: str) -> dict:
    return json.loads((ROOT / "configs" / step / f"{name}.json").read_text())
