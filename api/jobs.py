"""Qué corre cada paso: los lanzadores versionados del repo, en un proceso aparte.

No agrega ciencia ni copia parámetros: arma la línea de comando del lanzador con la
configuración elegida, el idioma y la semilla, y sigue su progreso por la salida y por
history.jsonl. Cada ejecutor recibe un `Ctx` y devuelve un dict de salidas (`outputs`).
Con `TINYSPEAK_FAKE_COMPUTE=1` se usa `fake_executor`: el doble de los tests.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from api import configs, schema
from api.paths import REPO


@dataclass
class Ctx:
    run_id: str
    run_dir: Path
    status: dict
    progress: Callable[[float, str], None]

    @property
    def params(self) -> dict:
        return self.status["params"]


# ---------------------------------------------------------------------------
# Línea de comando de cada paso (función pura: se prueba sin correr nada)
# ---------------------------------------------------------------------------


def command_for(status: dict) -> tuple[list[str], str]:
    """(argv relativo a la raíz del repo, carpeta de salida relativa) de una corrida de la app."""
    if status["step"] == "experiment":
        from api.experiments import argv_for

        return argv_for(status.get("params") or {}), "corridas/"
    step = schema.STEPS_BY_ID[status["step"]]
    cfg, lang, seed = status["config"], status["language"], int(status["seed"])
    dirty = ["--allow-dirty"] if status.get("allow_dirty") else []
    if step.runner == "judge":
        return (["scripts/run_judge.py", cfg, "--langs", lang, "--seeds", str(seed)] + dirty,
                configs.output_dir("judges", cfg, lang, seed))
    if step.runner == "centroids":
        out = configs.output_dir("judges", cfg, lang, seed)
        return ["scripts/build_centroids.py", out], out
    if step.runner in ("eyes", "reader"):
        return (["scripts/run_step.py", step.runner, cfg, "--langs", lang, "--seeds", str(seed)] + dirty,
                configs.output_dir(step.runner, cfg, lang, seed))
    raise KeyError(f"{step.id} no tiene lanzador")


def _epochs(status: dict) -> int | None:
    step = schema.STEPS_BY_ID[status["step"]]
    folder = {"judge": "judges", "eyes": "eyes", "reader": "reader"}.get(step.runner or "")
    if not folder:
        return None
    try:
        return int(configs.load(folder, status["config"]).get("epochs") or 0) or None
    except (KeyError, ValueError):
        return None


_PROGRESS = re.compile(r"\[\w+ s\d+\]\s+([0-9.]+)\s+(.*)$")


def run_script(ctx: Ctx) -> dict:
    """Corre el lanzador; la salida va al log de la tarea (stdout de este proceso)."""
    argv, out_rel = command_for(ctx.status)
    out_dir = REPO / out_rel
    epochs = _epochs(ctx.status)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    print("$", " ".join(["python", *argv]), flush=True)
    proc = subprocess.Popen([sys.executable, *argv], cwd=REPO, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: deque[str] = deque(maxlen=30)
    last = {"msg": "Lanzado"}

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line.rstrip())
            m = _PROGRESS.search(line)
            if m:
                last["msg"] = m.group(2)[:200]
            elif line.strip():
                last["msg"] = line.strip()[:200]

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    while proc.poll() is None:
        if (ctx.run_dir / "cancel").exists():
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise InterruptedError("cancelada")
        frac = 0.0
        hist = out_dir / "history.jsonl"
        if epochs and hist.exists():
            try:
                frac = min(0.99, sum(1 for _ in hist.open(encoding="utf-8")) / epochs)
            except OSError:
                pass
        ctx.progress(frac, last["msg"])
        time.sleep(1.0)
    t.join(timeout=5)
    if proc.returncode != 0:
        raise RuntimeError(f"{argv[0]} terminó con código {proc.returncode}: {' | '.join(list(tail)[-3:])}")
    return outputs_of(out_rel)


def outputs_of(out_rel: str) -> dict:
    """Qué dejó el lanzador en la carpeta de salida (rutas relativas al repo)."""
    out = {"dir": out_rel}
    for name in ("test_report.json", "judge_gate.json", "centroids.json", "history.jsonl", "run.json", "imagined.pt",
                 "best_model.ckpt"):
        if (REPO / out_rel / name).exists():
            out[name.split(".")[0]] = f"{out_rel}/{name}"
    rec = out_rel.replace("runs/", "experiments/", 1)
    if (REPO / rec).exists():
        out["record"] = rec
    out["report_id"] = out_rel if (REPO / out_rel / "test_report.json").exists() else None
    return out


_EXP_LINE = re.compile(r"^((?:EXP|PRUEBA)-\d+): ")


def run_experiment(ctx: Ctx) -> dict:
    """scripts/run_experiment.py como tarea: el progreso son las etapas hechas de su manifiesto.

    El lanzador exige el árbol limpio y no corre dos a la vez (lo comprueba él mismo); acá sólo se
    sigue su salida. Cancelar termina el grupo de procesos (el worker): la corrida queda
    «en_curso» sin proceso, y el lanzador la marca «interrumpida» la próxima vez.
    """
    from api.experiments import corridas_dir

    argv, _ = command_for(ctx.status)
    env = {k: v for k, v in os.environ.items() if k not in ("TINYSPEAK_WORKSPACE", "TINYSPEAK_SMOKE")}
    env["PYTHONUNBUFFERED"] = "1"
    print("$", " ".join(["python", *argv]), flush=True)
    proc = subprocess.Popen([sys.executable, *argv], cwd=REPO, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: deque[str] = deque(maxlen=30)
    found = {"id": None}

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line.rstrip())
            m = _EXP_LINE.match(line)
            if m and not found["id"]:
                found["id"] = m.group(1)

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    while proc.poll() is None:
        if (ctx.run_dir / "cancel").exists():
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise InterruptedError("cancelada")
        frac, msg = 0.0, tail[-1] if tail else "Lanzado"
        if found["id"]:
            try:
                man = json.loads((corridas_dir() / found["id"] / "manifest.json").read_text(encoding="utf8"))
                stages = man.get("stages", [])
                done = sum(1 for s in stages if s.get("status") == "hecha")
                cur = next((s for s in stages if s.get("status") == "en_curso"), None)
                frac = min(0.99, done / max(1, len(stages)))
                msg = f"{found['id']}: etapa {done + 1}/{len(stages)}" + (f" · {cur.get('label')}" if cur else "")
            except (OSError, ValueError):
                pass
        ctx.progress(frac, msg[:200])
        time.sleep(2.0)
    t.join(timeout=5)
    if proc.returncode != 0:
        raise RuntimeError(f"run_experiment.py terminó con código {proc.returncode}: {' | '.join(list(tail)[-3:])}")
    return {"dir": f"corridas/{found['id']}" if found["id"] else "corridas/", "experiment_id": found["id"],
            "manifest": f"corridas/{found['id']}/manifest.json" if found["id"] else None}


EXECUTORS: dict[str, Callable[[Ctx], dict]] = {s.id: run_script for s in schema.STEPS if s.runner}
EXECUTORS["experiment"] = run_experiment


# ---------------------------------------------------------------------------
# Doble para tests y demostración: no corre los lanzadores ni toca la GPU
# ---------------------------------------------------------------------------


def fake_executor(ctx: Ctx) -> dict:
    epochs = int(os.environ.get("TINYSPEAK_FAKE_EPOCHS", "3"))
    delay = float(os.environ.get("TINYSPEAK_FAKE_DELAY", "0"))
    hist = ctx.run_dir / "history.jsonl"
    for e in range(epochs):
        if (ctx.run_dir / "cancel").exists():
            raise InterruptedError("cancelada")
        row = {"epoch": e, "train_loss": 1.0 / (e + 1), "val_loss": 1.2 / (e + 1), "fake": True}
        with hist.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        ctx.progress((e + 1) / epochs, f"Época {e + 1}/{epochs} (doble)")
        time.sleep(delay)
    argv, out_rel = command_for(ctx.status)
    return {"fake": True, "command": argv, "dir": out_rel}


def executor_for(step_id: str) -> Callable[[Ctx], dict]:
    from api.paths import fake_compute

    return fake_executor if fake_compute() else EXECUTORS[step_id]
