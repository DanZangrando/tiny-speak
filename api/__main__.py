"""Un solo comando: `python -m api` levanta la API, el worker y la app compilada.

    python -m api               # http://127.0.0.1:8000, abre el navegador
    python -m api --no-browser  # sin abrir el navegador
    python -m api --no-worker   # sin worker (se levanta aparte con python -m api.worker)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import webbrowser

import uvicorn

from api.paths import REPO, WEB_OUT


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m api")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-worker", action="store_true")
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()

    worker = None
    if not args.no_worker:
        env = {**os.environ, "TINYSPEAK_WORKER_PARENT": str(os.getpid())}
        worker = subprocess.Popen([sys.executable, "-m", "api.worker"], cwd=REPO, env=env)
    url = f"http://{args.host}:{args.port}/"
    if not WEB_OUT.exists():
        print("Aviso: web/out no existe. Compilá el front end (cd web && npm run build) "
              "o usá `npm run dev` en http://localhost:3000.")
    if not args.no_browser and WEB_OUT.exists():
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run("api.main:app", host=args.host, port=args.port, reload=args.reload)
    finally:
        if worker:
            worker.terminate()


if __name__ == "__main__":
    main()
