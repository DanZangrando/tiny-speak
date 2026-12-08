"""Recorre el visor estático (modo resultados) con Chrome sin ventana y anota cada pedido al servidor.

Lo usa tests/test_visor.py (y se puede correr a mano para sacar capturas):

  python tests/visor_check.py visor/                       # todas las páginas, falla si alguna pide /api
  python tests/visor_check.py visor/ --capturas /tmp/caps  # además, capturas a 1366 y 390 px

Sólo biblioteca estándar + un Chrome/Chromium instalado. El servidor es el de ver_resultados.py.
"""
from __future__ import annotations

import argparse
import functools
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ver_resultados import Handler  # noqa: E402

PAGES = ["/", "/tesis/", "/metodo/", "/metodo/pipeline/", "/datos/", "/datos/letras/", "/datos/reglas/", "/datos/audio/",
         "/datos/diccionario/", "/datos/fonemas/", "/datos/vocabulario/", "/entrenamiento/", "/entrenamiento/juez-fonemas/",
         "/entrenamiento/juez-palabras/", "/entrenamiento/compuerta/", "/entrenamiento/centroides/", "/entrenamiento/ojo/",
         "/entrenamiento/lector/", "/entrenamiento/corridas/", "/resultados/", "/resultados/modelos/", "/resultados/espacios/",
         "/resultados/experimento/", "/plan/"]
WIDTHS = (1366, 390)


def chrome() -> str | None:
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if shutil.which(name):
            return shutil.which(name)
    return None


class Recorder(Handler):
    seen: list[tuple[str, int]] = []

    def log_message(self, fmt, *args):
        pass

    def log_request(self, code="-", size="-"):
        Recorder.seen.append((self.path, int(code) if str(code).isdigit() else 0))


def serve(folder: Path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Recorder, directory=str(folder)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def visit(binary: str, url: str, width: int = 1366, shot: Path | None = None, budget_ms: int = 6000) -> str:
    with tempfile.TemporaryDirectory() as profile:
        args = [binary, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-first-run", "--hide-scrollbars",
                f"--user-data-dir={profile}", f"--window-size={width},{1100 if width > 500 else 1400}",
                f"--virtual-time-budget={budget_ms}"]
        args += [f"--screenshot={shot}"] if shot else ["--dump-dom"]
        r = subprocess.run(args + [url], capture_output=True, text=True, timeout=90)
        return r.stdout


def check(folder: Path, shots: Path | None = None, pages=PAGES) -> dict:
    binary = chrome()
    if not binary:
        raise RuntimeError("no hay Chrome/Chromium")
    srv, base = serve(folder)
    out = {"pages": {}, "api_calls": [], "errors": []}
    try:
        for page in pages:
            Recorder.seen = []
            dom = visit(binary, base + page)
            api = [p for p, _ in Recorder.seen if p.startswith("/api")]
            out["api_calls"] += [(page, p) for p in api]
            crashed = "--next-error-bg" in dom or "Application error" in dom or not dom.strip()
            if crashed:
                out["errors"].append(page)
            out["pages"][page] = {"requests": len(Recorder.seen), "dom": dom, "crashed": crashed,
                                  "missing": [p for p, c in Recorder.seen if c == 404 and p.startswith("/paquete/")
                                              and not p.endswith("index-pruebas.json")]}
            if shots:
                shots.mkdir(parents=True, exist_ok=True)
                for w in WIDTHS:
                    name = (page.strip("/").replace("/", "_") or "inicio") + f"_{w}.png"
                    visit(binary, base + page, w, shots / name)
    finally:
        srv.shutdown()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--capturas", type=Path)
    ap.add_argument("--paginas", nargs="*")
    a = ap.parse_args()
    res = check(a.folder, a.capturas, a.paginas or PAGES)
    for page, info in res["pages"].items():
        flag = "ERROR DE LA PÁGINA" if info["crashed"] else "barra" if "Modo resultados" in info["dom"] else "SIN BARRA"
        print(f"{page:32} {info['requests']:4} pedidos · {len(info['missing'])} sin datos · {flag}")
    if res["api_calls"] or res["errors"]:
        print("PEDIDOS A /api:", res["api_calls"], "· páginas con error:", res["errors"])
        sys.exit(1)
    print("Ningún pedido a /api.")


if __name__ == "__main__":
    main()
