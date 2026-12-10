#!/usr/bin/env python3
"""Mirar los resultados de TinySpeak en cualquier computadora: sólo Python 3, sin Node, sin torch, sin GPU.

Sirve la carpeta visor/ (el export estático de la web en modo «resultados», con los paquetes
publicados de cada corrida) en http://127.0.0.1:<puerto libre>/ y abre el navegador.
No usa nada fuera de la biblioteca estándar y no escucha en la red: sólo en esta computadora.

Uso (desde la raíz del repo):
  python3 ver_resultados.py                # puerto libre, abre el navegador
  python3 ver_resultados.py --puerto 8765  # un puerto fijo
  python3 ver_resultados.py --sin-navegador

Ctrl+C para cerrar.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import sys
import threading
import webbrowser
from pathlib import Path

VISOR = Path(__file__).resolve().parent / "visor"
# Las muestras de datos (audios, letras, diccionario: scripts/publish_samples.py) se versionan una sola
# vez, en web/public/muestras; si el visor trae su propia copia (un zip para otra computadora), se usa ésa.
MUESTRAS = Path(__file__).resolve().parent / "web" / "public" / "muestras"

# Tipos que Windows o un Python viejo pueden no conocer
EXTRA_TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json",
               ".svg": "image/svg+xml", ".woff2": "font/woff2", ".woff": "font/woff", ".txt": "text/plain; charset=utf-8",
               ".webp": "image/webp", ".png": "image/png", ".pdf": "application/pdf", ".html": "text/html; charset=utf-8"}


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, **EXTRA_TYPES, ".wav": "audio/wav"}
    muestras: Path | None = None

    def translate_path(self, path):
        # /muestras/… → web/public/muestras/… cuando el visor no trae su copia
        if self.muestras and path.split("?", 1)[0].startswith("/muestras/"):
            rel = super().translate_path(path)[len(self.directory):].lstrip("/\\")
            return str(self.muestras.parent / rel)
        return super().translate_path(path)

    def end_headers(self):
        # Los paquetes cambian al publicar una corrida nueva: que el navegador no muestre uno viejo
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        # Sólo los errores, no cada archivo. Un 404 dentro de /paquete/ es una consulta que no se
        # publicó: la página ya lo dice, no hace falta repetirlo acá.
        if len(args) > 1 and str(args[1]).startswith(("4", "5")) and not self.path.startswith("/paquete/"):
            sys.stderr.write(f"  {args[1]} {self.path}\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puerto", type=int, default=0, help="puerto (por defecto, uno libre)")
    ap.add_argument("--sin-navegador", action="store_true", help="no abrir el navegador")
    ap.add_argument("--carpeta", type=Path, default=VISOR, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    root = args.carpeta.resolve()
    if not (root / "index.html").is_file():
        raise SystemExit(f"No está el visor en {root}. Se genera con: cd web && npm ci && npm run build:resultados")
    if not (root / "paquete" / "index.json").is_file() and not (root / "paquete" / "index-pruebas.json").is_file():
        print("Aviso: el visor no tiene corridas publicadas (paquete/index.json). Se publican con scripts/publish_results.py.")
    # Puerto 0: el sistema elige uno libre
    if not (root / "muestras").is_dir() and MUESTRAS.is_dir():
        Handler.muestras = MUESTRAS
    elif not (root / "muestras").is_dir():
        print("Aviso: no están las muestras de datos (audios y letras). Se generan con scripts/publish_samples.py.")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.puerto), functools.partial(Handler, directory=str(root)))
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    # se abre en el Recorrido: el trabajo resumido para presentarlo (el resto, desde la barra)
    abrir = url + ("recorrido/" if (root / "recorrido").is_dir() else "")
    print(f"TinySpeak · resultados en {abrir}  (Ctrl+C para cerrar)", flush=True)
    if not args.sin_navegador:
        threading.Timer(0.5, lambda: webbrowser.open(abrir)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrado.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
