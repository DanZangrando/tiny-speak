"""Rasgos fonéticos de los fonemas de es, fr y en (análisis complementario de espacios latentes).

Sirven para preguntar cómo organiza el juez de fonemas su espacio: si los fonemas que comparten
modo, lugar, sonoridad, altura o anterioridad quedan cerca. No entran en ningún entrenamiento.

Tabla escrita a mano a partir del cuadro de la AFI, con las simplificaciones declaradas:
- una sola categoría de lugar para /d t n l s z r ɾ ɹ/ (alveolar), aunque en español sean dentales;
- /w/ como aproximante velar (es labiovelar);
- /a/ como baja central; /ʌ/ como media-baja posterior; /ɪ ʊ/ como altas;
- los diptongos toman la altura, la anterioridad y el redondeo de su primer elemento;
- /ɚ ɝ/ como medias centrales.
``sil`` es el silencio y queda fuera de los análisis por rasgo.
"""
from __future__ import annotations

from typing import Dict

NA = "-"
FEATURES = ("clase", "modo", "lugar", "sonoridad", "altura", "anterioridad", "redondeada", "nasal")


def _c(modo, lugar, sonoridad):
    return {"clase": "consonante", "modo": modo, "lugar": lugar, "sonoridad": sonoridad,
            "altura": NA, "anterioridad": NA, "redondeada": NA, "nasal": "sí" if modo == "nasal" else "no"}


def _v(altura, anterioridad, redondeada, nasal="no", clase="vocal"):
    return {"clase": clase, "modo": NA, "lugar": NA, "sonoridad": "sonora",
            "altura": altura, "anterioridad": anterioridad, "redondeada": redondeada, "nasal": nasal}


PHONES: Dict[str, dict] = {
    # oclusivas
    "p": _c("oclusiva", "bilabial", "sorda"), "b": _c("oclusiva", "bilabial", "sonora"),
    "t": _c("oclusiva", "alveolar", "sorda"), "d": _c("oclusiva", "alveolar", "sonora"),
    "k": _c("oclusiva", "velar", "sorda"), "ɡ": _c("oclusiva", "velar", "sonora"),
    # fricativas
    "f": _c("fricativa", "labiodental", "sorda"), "v": _c("fricativa", "labiodental", "sonora"),
    "θ": _c("fricativa", "dental", "sorda"), "ð": _c("fricativa", "dental", "sonora"),
    "s": _c("fricativa", "alveolar", "sorda"), "z": _c("fricativa", "alveolar", "sonora"),
    "ʃ": _c("fricativa", "postalveolar", "sorda"), "ʒ": _c("fricativa", "postalveolar", "sonora"),
    "ʝ": _c("fricativa", "palatal", "sonora"), "x": _c("fricativa", "velar", "sorda"),
    "ʁ": _c("fricativa", "uvular", "sonora"), "h": _c("fricativa", "glotal", "sorda"),
    # africadas
    "tʃ": _c("africada", "postalveolar", "sorda"), "dʒ": _c("africada", "postalveolar", "sonora"),
    # nasales
    "m": _c("nasal", "bilabial", "sonora"), "n": _c("nasal", "alveolar", "sonora"),
    "ɲ": _c("nasal", "palatal", "sonora"), "ŋ": _c("nasal", "velar", "sonora"),
    # líquidas y aproximantes
    "l": _c("lateral", "alveolar", "sonora"), "r": _c("vibrante", "alveolar", "sonora"),
    "ɾ": _c("vibrante", "alveolar", "sonora"), "ɹ": _c("aproximante", "alveolar", "sonora"),
    "j": _c("aproximante", "palatal", "sonora"), "w": _c("aproximante", "velar", "sonora"),
    # vocales orales
    "i": _v("alta", "anterior", "no"), "y": _v("alta", "anterior", "sí"), "ɪ": _v("alta", "anterior", "no"),
    "u": _v("alta", "posterior", "sí"), "ʊ": _v("alta", "posterior", "sí"),
    "e": _v("media-alta", "anterior", "no"), "ø": _v("media-alta", "anterior", "sí"),
    "o": _v("media-alta", "posterior", "sí"),
    "ə": _v("media", "central", "no"), "ɚ": _v("media", "central", "no"), "ɝ": _v("media", "central", "no"),
    "ɛ": _v("media-baja", "anterior", "no"), "œ": _v("media-baja", "anterior", "sí"),
    "ɔ": _v("media-baja", "posterior", "sí"), "ʌ": _v("media-baja", "posterior", "no"),
    "æ": _v("baja", "anterior", "no"), "a": _v("baja", "central", "no"), "ɑ": _v("baja", "posterior", "no"),
    # vocales nasales (francés)
    "ɛ̃": _v("media-baja", "anterior", "no", "sí"), "œ̃": _v("media-baja", "anterior", "sí", "sí"),
    "ɑ̃": _v("baja", "posterior", "no", "sí"), "ɔ̃": _v("media-baja", "posterior", "sí", "sí"),
    # diptongos (inglés): rasgos del primer elemento
    "aɪ": _v("baja", "central", "no", clase="diptongo"), "aʊ": _v("baja", "central", "no", clase="diptongo"),
    "eɪ": _v("media-alta", "anterior", "no", clase="diptongo"), "oʊ": _v("media-alta", "posterior", "sí", clase="diptongo"),
    "ɔɪ": _v("media-baja", "posterior", "sí", clase="diptongo"),
}


def features(ph: str) -> dict:
    if ph not in PHONES:
        raise KeyError(f"fonema sin rasgos: {ph!r}")
    return PHONES[ph]


def feature_distance(a: str, b: str) -> int:
    """Cantidad de rasgos distintos (un rasgo que no aplica cuenta como distinto de uno que sí)."""
    fa, fb = features(a), features(b)
    return sum(fa[k] != fb[k] for k in FEATURES)


def broad_class(ph: str) -> str:
    """Clase amplia para colorear: el modo en las consonantes, la altura en las vocales."""
    f = features(ph)
    if f["clase"] == "consonante":
        return f["modo"]
    return f"vocal {f['altura']}" if f["clase"] == "vocal" else "diptongo"
