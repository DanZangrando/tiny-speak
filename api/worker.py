"""Worker de la cola: `python -m api.worker`.

Dos colas, `gpu` y `cpu`, de a una tarea cada una. Cada tarea corre en su
propio proceso (`python -m api.execute <id>`), así cancelar es terminar ese
proceso. Regla de datos: una generación (reescribe data/) no arranca mientras
corre un entrenamiento, y un entrenamiento no arranca mientras corre una
generación.
"""
from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import time

from api import runs
from api.paths import REPO, runs_dir

QUEUES = ("gpu", "cpu")


class Worker:
    def __init__(self) -> None:
        self.procs: dict[str, tuple[str, subprocess.Popen] | None] = {q: None for q in QUEUES}

    # -- arranque: lo que quedó "running" sin proceso se marca como interrumpido
    def recover(self) -> None:
        for st in runs.list_runs(status="running"):
            pid = st.get("pid")
            if pid:  # el proceso de la tarea pudo sobrevivir al worker: se termina
                try:
                    os.killpg(int(pid), signal.SIGTERM)
                except (ProcessLookupError, PermissionError, ValueError):
                    pass
            runs.update(st["id"], status="failed", finished=runs.now(),
                        error="Interrumpida: el worker se reinició mientras corría.", message="Interrumpida")

    def _running_kinds(self) -> set[str]:
        kinds = set()
        for slot in self.procs.values():
            if slot:
                st = runs.get(slot[0]) or {}
                kinds.add(st.get("kind"))
        return kinds

    def _next(self, queue: str) -> dict | None:
        queued = [s for s in runs.list_runs(status="queued") if s.get("queue") == queue]
        queued.sort(key=lambda s: (s.get("created", ""), s.get("order", 0)))
        kinds = self._running_kinds()
        for st in queued:
            if st["kind"] == "generate" and "train" in kinds:
                runs.update(st["id"], message="Esperando: hay un entrenamiento leyendo data/")
                continue
            if st["kind"] == "train" and "generate" in kinds:
                runs.update(st["id"], message="Esperando: se están regenerando los datos")
                continue
            return st
        return None

    def _launch(self, st: dict) -> subprocess.Popen:
        log = open(runs.run_dir(st["id"]) / "log.txt", "ab")
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "TINYSPEAK_RUNS_DIR": str(runs_dir())}
        proc = subprocess.Popen([sys.executable, "-m", "api.execute", st["id"]], cwd=REPO, stdout=log,
                                stderr=subprocess.STDOUT, env=env, start_new_session=True)
        runs.update(st["id"], pid=proc.pid, message="Lanzada")
        return proc

    def tick(self) -> None:
        for q in QUEUES:
            slot = self.procs[q]
            if slot:
                rid, proc = slot
                if (runs.run_dir(rid) / "cancel").exists() and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    runs.update(rid, status="cancelled", finished=runs.now(), message="Cancelada")
                if proc.poll() is not None:
                    st = runs.get(rid) or {}
                    if st.get("status") == "running":
                        runs.update(rid, status="failed", finished=runs.now(),
                                    error=f"El proceso terminó con código {proc.returncode}. Ver log.",
                                    message="Falló")
                    self.procs[q] = None
            if self.procs[q] is None:
                st = self._next(q)
                if st:
                    self.procs[q] = (st["id"], self._launch(st))

    def run_forever(self, interval: float = 1.0, parent: int | None = None) -> None:
        self.recover()
        while True:
            if parent and os.getppid() != parent:  # la API que lo lanzó ya no está
                print("La API se cerró: el worker termina (las tareas en curso siguen en su proceso).", flush=True)
                return
            self.tick()
            time.sleep(interval)


def _acquire_lock():
    fh = open(runs_dir() / ".worker.lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return None
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def worker_alive() -> bool:
    """¿Hay un worker con el candado tomado?"""
    try:
        fh = open(runs_dir() / ".worker.lock", "a")
    except OSError:
        return False
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return True
    fcntl.flock(fh, fcntl.LOCK_UN)
    fh.close()
    return False


def main() -> None:
    lock = _acquire_lock()
    if lock is None:
        print("Ya hay un worker corriendo sobre", runs_dir())
        return
    print("Worker TinySpeak: colas gpu y cpu sobre", runs_dir(), flush=True)
    try:
        parent = int(os.environ["TINYSPEAK_WORKER_PARENT"]) if os.environ.get("TINYSPEAK_WORKER_PARENT") else None
        Worker().run_forever(parent=parent)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
