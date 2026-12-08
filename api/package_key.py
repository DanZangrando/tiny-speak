"""Clave de una consulta GET dentro del paquete de resultados (modo «resultados» de la web).

El paquete guarda cada respuesta de la API en ``paquete/api/<archivo>``. La clave sale de la ruta
y de los parámetros ordenados, y la arman igual esta función y ``web/components/packageKey.ts``:
los dos lados se prueban con los mismos vectores (tests/fixtures/package_keys.json).

- ``package_key("/api/reports/reader/detail?id=runs/reader/x/es/s0")``
  → ``reports/reader/detail?id=runs%2Freader%2Fx%2Fes%2Fs0``
- ``package_file(clave)`` → el nombre del archivo: la clave codificada entera (sin «/» ni «?») + ``.json``.

Reglas (idénticas en TypeScript):
- la ruta tiene que empezar con ``/api/``; se le saca ese prefijo y la «/» final;
- cada segmento se decodifica y se vuelve a codificar (RFC 3986 estricto: sólo quedan sin codificar
  letras ASCII, dígitos y ``-_.~``), así ``%C3%B1`` y ``ñ`` dan la misma clave;
- los parámetros se decodifican (``+`` es espacio), se descartan los vacíos, se ordenan por
  (nombre, valor) y se vuelven a codificar igual;
- el nombre del archivo codifica también la «/», el «?», el «=» y el «&»: sirve en Windows, macOS y Linux.

Sólo biblioteca estándar.
"""
from __future__ import annotations

from urllib.parse import parse_qsl, quote, unquote


def _enc(s: str) -> str:
    return quote(s, safe="")


def package_key(path: str) -> str:
    """Clave canónica de una consulta GET a la API (sin el prefijo /api/)."""
    route, _, query = path.split("#", 1)[0].partition("?")
    if not route.startswith("/api/"):
        raise ValueError(f"no es una ruta de la API: {path}")
    route = route[len("/api/"):].rstrip("/")
    segs = [_enc(unquote(s)) for s in route.split("/")]
    pairs = sorted((k, v) for k, v in parse_qsl(query, keep_blank_values=True) if v != "")
    q = "&".join(f"{_enc(k)}={_enc(v)}" for k, v in pairs)
    return "/".join(segs) + (f"?{q}" if q else "")


def package_file(key: str) -> str:
    """Nombre del archivo de una clave dentro de paquete/api/."""
    return _enc(key) + ".json"
