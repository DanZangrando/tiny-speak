"""Transcripción IPA con espeak-ng y normalización fonémica versionada (fase F1b).

Uso típico:
    from utils.ipa import transcribe
    r = transcribe("calle", "es")      # r.phonemes == ["k", "a", "ʝ", "e"]
    r.discard                          # None, o el motivo del descarte

Se habla con ``libespeak-ng.so.1`` por ctypes (no hace falta el comando ``espeak-ng``).
La salida cruda de espeak lleva un separador ``_`` entre fonemas; encima se aplica la tabla
``NORMALIZATION`` de este archivo, que es explícita y lleva versión (``NORMALIZATION_VERSION``):
cualquier cambio de la tabla cambia la opacidad medida, así que sube la versión.

Voces por defecto: es-419 (decisión del usuario pendiente: es-419 o es), fr, en-us.
"""
from __future__ import annotations

import ctypes as C
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

NORMALIZATION_VERSION = "1.0.0"

LANGS = ("es", "fr", "en")
DEFAULT_VOICES = {"es": "es-419", "fr": "fr", "en": "en-us"}
SEPARATOR = "_"

# Letras admitidas por idioma (minúsculas, con diacríticos del idioma).
ALPHABETS = {
    "es": set("abcdefghijklmnopqrstuvwxyzñáéíóúü"),
    "fr": set("abcdefghijklmnopqrstuvwxyzàâæçéèêëîïôœùûüÿ"),
    "en": set("abcdefghijklmnopqrstuvwxyz"),
}
VOWEL_LETTERS = set("aeiouyáéíóúüàâæéèêëîïôœùûÿ")

# Vocales IPA (primer carácter de la unidad) para las reglas de contexto.
IPA_VOWELS = set("aeiouyɛɔəɪʊʌæɑɒøœɐɚɜɝɘɨɯɤ")

# ---------------------------------------------------------------------------
# Tabla de normalización (versión NORMALIZATION_VERSION)
# ---------------------------------------------------------------------------
# Cada entrada es (tipo, de, a, nota). Tipos:
#   "strip"   quita el carácter de todas las unidades
#   "unit"    reemplaza una unidad completa (después de partir por el separador)
#   "seq"     reemplaza una secuencia de unidades (tuplas), con condición opcional
#   "rule"    regla con código propio (ver _apply_rules)
NORMALIZATION = {
    "common": [
        ("strip", "ˈ", "", "acento primario: no es fonema segmental"),
        ("strip", "ˌ", "", "acento secundario"),
        ("strip", "-", "", "marca de enlace de espeak (fr 'les' → l e-)"),
        ("strip", "͡", "", "ligadura de africada"),
        ("unit", "g", "ɡ", "g ASCII → ɡ IPA (U+0261), una sola forma"),
        ("rule", "lang_switch", "descartar", "marcas (en)/(fr)/(es): préstamo leído con otra voz → se descarta la palabra"),
    ],
    "es": [
        ("strip", "ː", "", "pː de espeak en grupos cultos (septiembre, concepto): no hay largo en español"),
        ("unit", "β", "b", "alófono aproximante de /b/"),
        ("unit", "ð", "d", "alófono aproximante de /d/"),
        ("unit", "ɣ", "ɡ", "alófono aproximante de /g/"),
        ("unit", "ŋ", "n", "nasal velar asimilada (tengo)"),
        ("unit", "ɛ", "e", "alófono abierto de /e/ (México, tengo)"),
        ("unit", "ɔ", "o", "alófono abierto de /o/"),
        ("unit", "aɪ", "a i", "diptongo decreciente → vocal + i (hay); WikiPron usa i"),
        ("unit", "eɪ", "e i", "diptongo decreciente (rey)"),
        ("unit", "oɪ", "o i", "diptongo decreciente (hoy)"),
        ("unit", "aʊ", "a u", "diptongo decreciente (auto)"),
        ("unit", "eʊ", "e u", "diptongo decreciente (euro)"),
        ("unit", "oʊ", "o u", "diptongo decreciente"),
        ("seq", ("j", "j"), ("ʝ",), "ll/y entre vocales sale j j (calle) → ʝ; si no, sube H del español de forma espuria"),
        ("rule", "final_j", "i", "j a final de palabra (muy → m u j) → i, igual que hay/rey/hoy"),
    ],
    "fr": [
        ("strip", "ː", "", "largo vocálico: no contrastivo en francés estándar"),
        ("seq", ("n", "j"), ("ɲ",), "sólo si la grafía tiene 'gn' (agneau → a n j o → a ɲ o); panier sigue n j"),
    ],
    "en": [
        ("strip", "ː", "", "largo: en en-us la calidad ya distingue (iː/ɪ, uː/ʊ); WikiPron-US lo omite"),
        ("unit", "ɜ", "ɝ", "ɜː de espeak en-us es la vocal rótica (bird)"),
        ("unit", "ᵻ", "ɪ", "vocal reducida de espeak (before, united) → ɪ"),
        ("unit", "ɐ", "ə", "vocal reducida (about, than) → ə"),
        ("unit", "iə", "i ə", "secuencia i+ə fundida (really, idea)"),
        ("unit", "aɪə", "aɪ ə", "secuencia aɪ+ə fundida (society, science)"),
        ("unit", "n̩", "ə n", "n silábica (button) en dos fonemas"),
        ("unit", "ʔ", "ɾ", "oclusión glotal ante n silábica (button, certain) → se resuelve como flap: t/d según la letra"),
        ("rule", "split_r", "X ɹ", "vocal + ɹ fundidas por espeak (ɑːɹ, ɔːɹ, ɛɹ, ɪɹ, ʊɹ, aɪɚ) → vocal, ɹ/ɚ aparte"),
        ("unit", "əl", "ə l", "l silábica (little) en dos fonemas, como WikiPron l̩"),
        ("unit", "ən", "ə n", "n silábica"),
        ("unit", "əm", "ə m", "m silábica"),
        ("rule", "flap", "t|d", "ɾ (flap) → t o d según la letra: la t/d (no 'th') de la grafía más cercana en posición relativa; si no hay ninguna, t"),
    ],
}

# Inventarios admitidos (después de normalizar). Una palabra con un símbolo fuera se descarta.
# es: fonemas del español latinoamericano (seseo, yeísmo [ʝ]); j y w son las semivocales de
# diptongos crecientes. ʃ, dʒ, ts, z... aparecen sólo en préstamos y se descartan.
INVENTORIES = {
    "es": ["a", "e", "i", "o", "u", "p", "b", "t", "d", "k", "ɡ", "f", "s", "x", "tʃ", "ʝ",
           "m", "n", "ɲ", "l", "ɾ", "r", "j", "w"],
    "fr": ["a", "ɑ", "e", "ɛ", "i", "o", "ɔ", "u", "y", "ø", "œ", "ə", "ɑ̃", "ɛ̃", "ɔ̃", "œ̃",
           "p", "b", "t", "d", "k", "ɡ", "f", "v", "s", "z", "ʃ", "ʒ", "m", "n", "ɲ", "ŋ",
           "l", "ʁ", "j", "w", "ɥ"],
    "en": ["i", "ɪ", "eɪ", "ɛ", "æ", "ɑ", "ɔ", "oʊ", "ʊ", "u", "ʌ", "ə", "ɚ", "ɝ", "aɪ", "aʊ",
           "ɔɪ", "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
           "tʃ", "dʒ", "m", "n", "ŋ", "l", "ɹ", "j", "w"],
}

LANG_SWITCH_RE = re.compile(r"\([a-z]{2,3}(?:-[a-z0-9]+)?\)")


# ---------------------------------------------------------------------------
# espeak-ng por ctypes
# ---------------------------------------------------------------------------
_lib = None


def _espeak():
    global _lib
    if _lib is None:
        lib = C.CDLL("libespeak-ng.so.1")
        # AUDIO_OUTPUT_RETRIEVAL=2, buflength 0, path None, options 0
        if lib.espeak_Initialize(2, 0, None, 0) < 0:
            raise RuntimeError("no se pudo inicializar espeak-ng")
        lib.espeak_TextToPhonemes.restype = C.c_char_p
        lib.espeak_Info.restype = C.c_char_p
        _lib = lib
    return _lib


def espeak_version() -> str:
    return _espeak().espeak_Info(None).decode()


_current_voice = None


def espeak_raw(word: str, voice: str) -> str:
    """Salida cruda de espeak en IPA con ``_`` entre fonemas (con acentos y marcas)."""
    global _current_voice
    lib = _espeak()
    if voice != _current_voice:
        if lib.espeak_SetVoiceByName(voice.encode()) != 0:
            raise ValueError(f"voz de espeak no encontrada: {voice}")
        _current_voice = voice
    p = C.c_char_p(word.encode("utf8"))
    # phonememode: bit 1 = IPA; bits 8-23 = carácter separador
    out = lib.espeak_TextToPhonemes(C.byref(p), 1, 2 | (ord(SEPARATOR) << 8))
    return (out or b"").decode("utf8")


# ---------------------------------------------------------------------------
# Normalización
# ---------------------------------------------------------------------------
@dataclass
class Transcription:
    word: str
    lang: str
    raw: str
    phonemes: list[str] = field(default_factory=list)
    discard: str | None = None  # motivo del descarte (None = válida)

    @property
    def ok(self) -> bool:
        return self.discard is None

    @property
    def ipa(self) -> str:
        return " ".join(self.phonemes)


def split_raw(raw: str) -> list[str]:
    """Parte la salida de espeak en unidades (espacios entre palabras también separan)."""
    raw = unicodedata.normalize("NFC", raw.strip())
    return [u for u in re.split(r"[_\s]+", raw) if u]


def _replace_seq(units: list[str], src: tuple, dst: tuple, cond=None) -> list[str]:
    out, i = [], 0
    while i < len(units):
        if tuple(units[i:i + len(src)]) == src and (cond is None or cond(units, i)):
            out.extend(dst)
            i += len(src)
        else:
            out.append(units[i])
            i += 1
    return out


def _flap_targets(word: str) -> list[tuple[float, str]]:
    """Posiciones relativas de t/d en la grafía que pueden ser un flap (no 'th')."""
    out = []
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        if ch in "td":
            if ch == "t" and i + 1 < n and word[i + 1] == "h":
                i += 2
                continue
            # tt/dd cuenta como una sola posición (la del centro)
            j = i
            while j + 1 < n and word[j + 1] == ch:
                j += 1
            out.append((((i + j) / 2 + 0.5) / n, ch))
            i = j + 1
            continue
        i += 1
    return out


def resolve_flaps(units: list[str], word: str) -> list[str]:
    """en: cada ɾ pasa a t o d según la t/d de la grafía con posición relativa más cercana."""
    targets = _flap_targets(word)
    n = len(units)
    out = []
    for k, u in enumerate(units):
        if u != "ɾ":
            out.append(u)
            continue
        if not targets:
            out.append("t")
            continue
        pos = (k + 0.5) / n
        out.append(min(targets, key=lambda t: abs(t[0] - pos))[1])
    return out


def normalize(raw_units: Iterable[str], lang: str, word: str = "") -> tuple[list[str], str | None]:
    """Aplica la tabla NORMALIZATION. Devuelve (fonemas, motivo_de_descarte|None)."""
    units = list(raw_units)
    if any(LANG_SWITCH_RE.fullmatch(u) for u in units):
        return [], "cambio_de_idioma"
    table = NORMALIZATION["common"] + NORMALIZATION.get(lang, [])
    strips = [src for kind, src, _, _ in table if kind == "strip"]
    for s in strips:
        units = [u.replace(s, "") for u in units]
    units = [u for u in units if u]

    def map_units(units, table):
        unit_map = {src: dst for kind, src, dst, _ in table if kind == "unit"}
        out = []
        for u in units:
            out.extend(unit_map.get(u, u).split(" "))
        return out

    if lang == "en":
        # partir vocal+ɹ fundidas antes del mapeo de unidades
        tmp = []
        for u in units:
            if len(u) > 1 and u.endswith("ɹ"):
                tmp.extend([u[:-1], "ɹ"])
            elif len(u) > 1 and u.endswith("ɚ") and u != "ɚ":
                tmp.extend([u[:-1], "ɚ"])
            else:
                tmp.append(u)
        units = tmp
    units = map_units(units, table)

    if lang == "es":
        def between_vowels(us, i):
            prev_v = i > 0 and us[i - 1][0] in IPA_VOWELS
            nxt_v = i + 2 < len(us) and us[i + 2][0] in IPA_VOWELS
            return prev_v and nxt_v
        units = _replace_seq(units, ("j", "j"), ("ʝ",), between_vowels)
        if units and units[-1] == "j" and len(units) > 1 and units[-2][0] in IPA_VOWELS:
            units[-1] = "i"
    elif lang == "fr":
        n_gn = word.count("gn")
        if n_gn:
            count = [0]

            def cond(us, i):
                count[0] += 1
                return count[0] <= n_gn
            units = _replace_seq(units, ("n", "j"), ("ɲ",), cond)
    elif lang == "en":
        units = resolve_flaps(units, word)
        units = map_units(units, [("unit", "ɜ", "ɝ", "")])  # ɜ que sobrevivió tras quitar ː

    if not units:
        return [], "vacia"
    inv = set(INVENTORIES[lang])
    bad = sorted({u for u in units if u not in inv})
    if bad:
        return units, "fuera_de_inventario:" + ",".join(bad)
    return units, None


@dataclass
class Stress:
    """Acento de espeak llevado a las unidades normalizadas.

    ``index``: índice de la vocal acentuada en los fonemas normalizados (None si espeak no marca
    acento o si no se pudo ubicar). ``mark``: "ˈ" (primario) o "ˌ" (sólo secundario, p. ej.
    en *had* → h ˌæ d). ``kind``: "primary" | "secondary" | "none" (espeak deja la palabra sin
    acento: monosílabos átonos como *of*, *de*) | "mismatch" (la transcripción no coincide con
    las unidades pedidas o el acento no cae en una posición recuperable).
    """
    index: int | None
    mark: str | None
    kind: str


def stress_from_raw(raw: str, lang: str, word: str = "", phonemes: list[str] | None = None) -> Stress:
    """Ubica el acento de la salida cruda de espeak en los fonemas normalizados.

    espeak pone ˈ/ˌ pegado a la unidad vocálica (``ɹ_ᵻ_m_ˈɛ_m_b_ɚ``). La normalización cambia
    el número de unidades (ɑːɹ → ɑ ɹ, aɪ → a i en es, n̩ → ə n), así que contar núcleos sobre la
    cadena cruda falla (ᵻ, iə, aɪɚ, hiatos ea). Acá se normalizan por separado el prefijo
    (antes de la unidad acentuada) y el resto: si sus largos suman el de la palabra entera, el
    acento cae en la primera vocal desde ``len(prefijo)``; si no (una regla de secuencia cruzó
    el corte), se ubica el resto como sufijo de la palabra entera, o el prefijo como prefijo.
    Si se da ``phonemes``, la
    normalización completa tiene que coincidir con ella (si no, ``mismatch``).
    """
    units = split_raw(raw)
    full, _ = normalize(units, lang, word)
    if phonemes is not None and list(phonemes) != full:
        return Stress(None, None, "mismatch")
    k, mark = next(((i, "ˈ") for i, u in enumerate(units) if "ˈ" in u), (None, None))
    if k is None:
        k, mark = next(((i, "ˌ") for i, u in enumerate(units) if "ˌ" in u), (None, None))
    if k is None:
        return Stress(None, None, "none")
    pre, _ = normalize(units[:k], lang, word) if k else ([], None)
    post, _ = normalize(units[k:], lang, word)
    if len(pre) + len(post) == len(full):
        start = len(pre)
    elif post and full[-len(post):] == post:
        start = len(full) - len(post)  # una regla cruzó el corte (ll → j j → ʝ en millones)
    elif full[:len(pre)] == pre:
        start = len(pre)
    else:
        return Stress(None, None, "mismatch")
    idx = next((i for i in range(start, len(full)) if full[i][0] in IPA_VOWELS), None)
    if idx is None:
        return Stress(None, None, "mismatch")
    return Stress(idx, mark, "primary" if mark == "ˈ" else "secondary")


def espeak_stress(spelling: str, lang: str, phonemes: list[str], voice: str | None = None) -> Stress:
    """Acento de espeak para una grafía cuya transcripción normalizada debe ser ``phonemes``."""
    voice = voice or DEFAULT_VOICES[lang]
    return stress_from_raw(espeak_raw(spelling, voice), lang, spelling, phonemes)


def transcribe(word: str, lang: str, voice: str | None = None) -> Transcription:
    """Transcribe una palabra (minúsculas) y la normaliza."""
    voice = voice or DEFAULT_VOICES[lang]
    raw = espeak_raw(word, voice)
    phonemes, discard = normalize(split_raw(raw), lang, word)
    return Transcription(word=word, lang=lang, raw=raw, phonemes=phonemes, discard=discard)


def transcribe_many(words: Iterable[str], lang: str, voice: str | None = None) -> list[Transcription]:
    return [transcribe(w, lang, voice) for w in words]


def is_valid_spelling(word: str, lang: str, min_letters: int = 2) -> bool:
    """Una sola palabra, letras del idioma (con tildes), sin dígitos/apóstrofos/guiones."""
    return (len(word) >= min_letters and word == word.lower() and all(ch in ALPHABETS[lang] for ch in word)
            and any(ch in VOWEL_LETTERS for ch in word))


def write_inventory(path: str | Path, counts_by_lang: dict[str, dict[str, int]], voices: dict[str, str]) -> dict:
    """Escribe data/fonemas/phonemes_ipa.json con el inventario observado por idioma."""
    data = {
        "normalization_version": NORMALIZATION_VERSION,
        "espeak_version": espeak_version(),
        "voices": voices,
        "langs": {
            lang: {
                "phonemes": sorted(c, key=lambda p: (-c[p], p)),
                "counts": dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))),
                "admitted": INVENTORIES[lang],
            }
            for lang, c in counts_by_lang.items()
        },
        "normalization": {k: [list(map(lambda x: " ".join(x) if isinstance(x, tuple) else x, e)) for e in v]
                          for k, v in NORMALIZATION.items()},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    return data
