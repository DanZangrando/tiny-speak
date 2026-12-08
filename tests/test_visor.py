"""El visor estático (modo resultados) en un navegador real: ninguna página pide /api ni se cae.

Copia visor/ (versionado; se regenera con `cd web && npm run build:resultados`) a tmp_path, le publica
una corrida falsa y recorre todas las páginas con Chrome sin ventana, anotando cada pedido al
servidor (el de ver_resultados.py). Se salta si no hay visor o no hay Chrome/Chromium.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tests.test_publish import make_ws, publish
from tests.visor_check import PAGES, check, chrome

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "visor" / "index.html").is_file(), reason="falta visor/: cd web && npm run build:resultados")
@pytest.mark.skipif(chrome() is None, reason="sin Chrome/Chromium")
def test_visor_sin_api_en_ninguna_pagina(tmp_path):
    visor = tmp_path / "visor"
    shutil.copytree(ROOT / "visor", visor, ignore=shutil.ignore_patterns("paquete"))
    corridas = tmp_path / "corridas"
    ws = make_ws(corridas, "EXP-001")
    r = publish(ws, tmp_path)  # publish() escribe en tmp_path/visor/paquete
    assert r.returncode == 0, r.stderr
    assert json.loads((visor / "paquete" / "index.json").read_text(encoding="utf8"))["default"] == "EXP-001"

    res = check(visor)
    assert res["api_calls"] == [], res["api_calls"]
    assert res["errors"] == [], f"páginas con error: {res['errors']}"
    for page in PAGES:
        dom = res["pages"][page]["dom"]
        assert "Modo resultados" in dom and "EXP-001" in dom, page
    # lo que no se publicó se dice en la página, no queda «Cargando…»
    assert "no está en el paquete" in res["pages"]["/resultados/espacios/"]["dom"]
    # nada de lanzar en modo resultados
    assert "Lanzar experimento" not in res["pages"]["/resultados/experimento/"]["dom"]
    assert "sólo en modo procesamiento" in res["pages"]["/entrenamiento/corridas/"]["dom"]
