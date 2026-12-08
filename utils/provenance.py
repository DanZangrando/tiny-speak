"""Procedencia común a los scripts que generan datos: estado de git, huellas y versiones.

- ``git_info``: commit, rama y si el árbol está sucio según ``git status --porcelain`` (cuenta
  cambios sin preparar, preparados y archivos sin seguimiento), con la lista de archivos y el
  ``git diff --stat HEAD`` (lo preparado y lo no preparado contra HEAD).
- ``sha256_file``: huella de un archivo; con ``cache`` (un json) la guarda por
  (ruta, tamaño, mtime) para no releer los .onnx de cientos de MB en cada corrida.
- ``package_versions``: versiones instaladas de una lista de paquetes.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
SHA_CACHE = Path.home() / ".cache" / "tiny-speak" / "sha256_cache.json"  # fuera del repo


def _git(args, cwd) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL)


# Salidas que no son código: informes nuevos sin versionar (experiments/, corridas/) y los paquetes
# publicados (PUBLISHED_DIRS, nuevos o actualizados, p. ej. index.json). Una corrida no debe volver
# «sucio» el árbol de la siguiente; lo demás (código, configuraciones, documentos) sí cuenta.
OUTPUT_DIRS = ("experiments/", "corridas/")
PUBLISHED_DIRS = ("web/public/paquete/", "visor/paquete/")


def code_changes(status: list[str]) -> list[str]:
    """Las líneas de ``git status --porcelain`` que hacen sucio el árbol (sin las salidas de arriba)."""
    out = []
    for l in status:
        path = l[3:].strip('"')
        if path.startswith(PUBLISHED_DIRS) or (l.startswith("??") and path.startswith(OUTPUT_DIRS)):
            continue
        out.append(l)
    return out


def git_info(cwd: Path | str = ROOT) -> dict:
    """{commit, commit_short, branch, dirty, status, diff_stat}. Sin git: commit 'desconocido'."""
    try:
        commit = _git(["rev-parse", "HEAD"], cwd).strip()
        branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd).strip()
        status = [l for l in _git(["status", "--porcelain"], cwd).splitlines() if l.strip()]
        diff_stat = _git(["diff", "--stat", "HEAD"], cwd).strip() if status else ""
    except Exception:
        return {"commit": "desconocido", "commit_short": "desconocido", "branch": None, "dirty": None,
                "status": [], "diff_stat": ""}
    untracked = [l[3:] for l in status if l.startswith("??")]
    # Informes nuevos de corridas (experiments/ sin versionar todavía) no son cambios de código:
    # una corrida no debe volver "sucio" el árbol de la siguiente.
    code = code_changes(status)
    out = {"commit": commit, "commit_short": commit[:7], "branch": branch, "dirty": bool(code),
           "status": status, "untracked": untracked, "diff_stat": diff_stat}
    import os

    if os.environ.get("TINYSPEAK_EXPERIMENT_COMMIT"):
        # Dentro de un experimento: lo que importa es el código y las configuraciones (utils/runs.py
        # CODE_PATHS); cambios en documentos o en la app durante la corrida no la afectan.
        from utils.runs import CODE_PATHS

        exp_commit = os.environ["TINYSPEAK_EXPERIMENT_COMMIT"]
        out["dirty"] = bool(_git(["diff", "--name-only", exp_commit, "--", *CODE_PATHS], cwd).strip()) or any(
            l.startswith("??") and l[3:].startswith(CODE_PATHS) for l in code)
        out["experiment_commit"] = exp_commit
        out["dirty_scope"] = "código y configuraciones (corrida del experimento)"
        out["experiment"] = os.environ.get("TINYSPEAK_EXPERIMENT_ID")
    return out


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_file(path: Path | str, cache: Optional[Path | str] = None) -> str:
    """sha256 de ``path``; con ``cache`` reutiliza la huella si el tamaño y el mtime no cambiaron."""
    path = Path(path)
    if cache is None:
        return _sha(path)
    cache = Path(cache)
    st = path.stat()
    key = str(path.resolve())
    data = {}
    if cache.exists():
        try:
            data = json.loads(cache.read_text())
        except Exception:
            data = {}
    hit = data.get(key)
    if hit and hit.get("size") == st.st_size and hit.get("mtime_ns") == st.st_mtime_ns:
        return hit["sha256"]
    h = _sha(path)
    data[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": h}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, indent=1))
    return h


def package_versions(pkgs: Iterable[str]) -> dict:
    out = {}
    for pkg in pkgs:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def voice_files(voices_dir: Path | str, models: Iterable[str], cache: Optional[Path | str] = SHA_CACHE) -> dict:
    """Huellas del .onnx y del .onnx.json de cada modelo de Piper."""
    d = Path(voices_dir)
    out = {}
    for m in sorted(set(models)):
        onnx, cfg = d / f"{m}.onnx", d / f"{m}.onnx.json"
        out[m] = {"onnx_sha256": sha256_file(onnx, cache) if onnx.exists() else None,
                  "onnx_bytes": onnx.stat().st_size if onnx.exists() else None,
                  "config_sha256": sha256_file(cfg) if cfg.exists() else None}
    return out
