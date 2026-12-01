"""Recorte y roles por hablante de scripts/fetch_mswc.py, sin red."""
from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("fetch_mswc", Path(__file__).resolve().parents[1] / "scripts" / "fetch_mswc.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def test_recorta_el_relleno_digital_con_margen():
    sr = 16000
    a = np.zeros(sr, dtype=np.float32)
    a[4000:8000] = 0.1
    t = F.trim(a, sr)
    assert len(t) == 4000 + 2 * int(0.02 * sr)
    assert len(F.trim(np.zeros(100, dtype=np.float32), sr)) == 0


def test_rol_fijo_por_hablante_y_proporciones():
    roles = [F.speaker_role(f"spk{i}", 0, 0.15, 0.10) for i in range(4000)]
    assert roles == [F.speaker_role(f"spk{i}", 0, 0.15, 0.10) for i in range(4000)]
    c = Counter(roles)
    assert abs(c["test"] / 4000 - 0.15) < 0.03 and abs(c["val"] / 4000 - 0.10) < 0.03
    assert roles != [F.speaker_role(f"spk{i}", 1, 0.15, 0.10) for i in range(4000)]


def test_nombres_unicode_normalizados():
    assert F.nfc("  Niño ") == F.nfc("niño")
