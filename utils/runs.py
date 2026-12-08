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


CODE_PATHS = ("training/", "models/", "utils/", "scripts/", "configs/", "workspace.py")


def require_clean(allow_dirty: bool) -> None:
    """Exploración: el árbol limpio (o --allow-dirty). Dentro de un experimento: el mismo commit con el
    que arrancó la corrida y el código y las configuraciones sin tocar (docs y app pueden cambiar)."""
    import os
    import subprocess

    from utils.provenance import git_info

    exp_commit = os.environ.get("TINYSPEAK_EXPERIMENT_COMMIT")
    if exp_commit:
        # El código y las configuraciones del árbol tienen que ser exactamente los del commit de inicio
        # (un commit de documentos o de la app durante la corrida no importa).
        diff = subprocess.run(["git", "diff", "--name-only", exp_commit, "--", *CODE_PATHS], cwd=ROOT,
                              capture_output=True, text=True)
        untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS], cwd=ROOT,
                                   capture_output=True, text=True).stdout.split()
        changed = diff.stdout.split() + untracked
        if diff.returncode != 0 or changed:
            raise SystemExit(f"el código o las configuraciones cambiaron respecto del commit de inicio {exp_commit[:7]} "
                             f"({changed[:5]}): la corrida no sería consistente")
        return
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
    from workspace import apply_smoke

    return apply_smoke(step, json.loads((ROOT / "configs" / step / f"{name}.json").read_text()))
