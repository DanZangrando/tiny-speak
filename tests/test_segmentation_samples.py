"""Las muestras de segmentación del repositorio (web/public/muestras/segmentacion/, las arma
scripts/publish_segmentation_samples.py y las usa Datos › Segmentación en fonemas) son coherentes:
cada audio existe y es WAV de 16 kHz, y cada muestra tiene un segmento por fonema, en orden y dentro
de la duración del audio."""
import json
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "web" / "public" / "muestras" / "segmentacion"


@pytest.mark.skipif(not (BASE / "indice.json").exists(), reason="sin muestras de segmentación")
def test_muestras_de_segmentacion_coherentes():
    idx = json.loads((BASE / "indice.json").read_text(encoding="utf8"))
    assert set(idx["idiomas"]) == {"es", "fr", "en"}
    for lang, d in idx["idiomas"].items():
        assert len(d["palabras"]) >= 10
        for w in d["palabras"]:
            fuentes = [m["fuente"] for m in w["muestras"]]
            assert fuentes.count("Piper") == 4 and fuentes.count("MSWC") == 2, (lang, w["palabra"])
            assert "".join(a["letra"] for a in w["alineacion"]) == w["palabra"]
            assert [p for a in w["alineacion"] for p in a["fonemas"]] == w["fonemas"]
            for m in w["muestras"]:
                f = BASE / m["archivo"]
                with wave.open(str(f)) as wf:
                    assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
                    dur = wf.getnframes() / 16000 * 1000
                assert abs(dur - m["duracion_ms"]) < 1
                segs = m["segmentos"]
                assert [s["fonema"] for s in segs] == w["fonemas"], (m["archivo"], segs)
                for a, b in zip(segs, segs[1:]):
                    assert a["inicio_ms"] < a["fin_ms"] <= b["inicio_ms"] + 1e-6
                assert segs[0]["inicio_ms"] >= 0 and segs[-1]["fin_ms"] <= dur + 1
