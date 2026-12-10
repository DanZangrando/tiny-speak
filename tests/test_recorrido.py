"""Los datos del Recorrido (web/public/recorrido/, los arma scripts/publish_recorrido.py) están completos:
los tres idiomas, una imagen por letra y fuente, los esquemas del paper y audios que existen."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "web" / "public" / "recorrido"


@pytest.mark.skipif(not (BASE / "datos.json").exists(), reason="sin datos del recorrido")
def test_recorrido_completo():
    d = json.loads((BASE / "datos.json").read_text(encoding="utf8"))
    assert set(d["idiomas"]) == {"es", "fr", "en"}
    assert (BASE / "modelo.svg").exists() and (BASE / "via_auditiva.svg").exists()
    seg = ROOT / "web" / "public" / "muestras" / "segmentacion"
    for lang, x in d["idiomas"].items():
        assert x["reglas"], lang
        for r in x["reglas"]:
            for f in d["fuentes"]:
                assert (BASE / "letras" / f["fuente"] / f"{r['cp']}.png").exists(), (lang, r["letra"], f["fuente"])
            assert 0 < r["p"] <= 1
        acc = x["tinyreader"]["exactitud"]
        assert abs((acc["lectura"]["media"] - acc["oraculo"]["media"]) - x["tinyreader"]["efecto"]["valor"]) < 0.02
        for w in x["audio"]:
            for m in w["muestras"]:
                assert (seg / m["archivo"]).exists(), m["archivo"]
