"""utils/piper_synth.py — Síntesis con Piper desde fonemas IPA, cortes de fonema y filtro de voces.

Fase F2 de PLAN_IPA.md (ver PLAN_DATOS.md §2 y §6). Piezas:

- Registro de voces por idioma: `data/voices/registry.json` (versionado; los .onnx no).
- Síntesis desde la transcripción normalizada de F1b, pasada a Piper como `[[...]]`.
  Piper parte el bloque por punto de código y devuelve muestras por símbolo
  (`include_alignments=True`, resolución de 256 muestras ≈ 11,6 ms a 22,05 kHz).
- Acento: por defecto se pasa el IPA **con** acento primario (ˈ delante de la vocal que
  acentúa espeak; regla por idioma en pseudopalabras). Decisión tomada con la prueba de
  5 palabras × 2 voces × 3 idiomas contra wav2vec2 (ver `experiments/voices/stress_test.json`
  y el docstring de `STRESS_MODES`).
- Variación por voz: `noise_scale`, `noise_w_scale` (relativos al valor por defecto de la voz)
  y `length_scale` (absoluto), muestreados con una semilla derivada de
  (semilla, idioma, voz, unidad): reproducible e independiente del orden de generación.
  Ojo: el ruido interno de VITS lo sortea onnxruntime sin semilla, así que el audio no es
  idéntico bit a bit entre corridas; lo reproducible son los parámetros.
- Agrupación de la alineación de Piper en los fonemas del vocabulario (el acento suma al
  fonema que le sigue, que en espeak es su vocal).
- Cortes de fonema: la oclusiva incluye cierre y explosión (es el segmento de Piper entero,
  que empieza en el cierre; no se corre a la explosión), margen de contexto ±`margin_ms`,
  duración mínima con relleno, y clase silencio desde el silencio inicial y final.
- Filtro de calidad por voz: relación señal/ruido estimada, duración por fonema y silencio
  inicial; umbrales en `QUALITY_THRESHOLDS`.

Las funciones de agrupación, cortes, variaciones y métricas son puras (numpy) y se prueban
sin modelos. `PiperSynth` es la única parte que carga Piper.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VOICES_DIR = ROOT / "data" / "voices"
REGISTRY_PATH = VOICES_DIR / "registry.json"

STRESS_MARKS = "ˈˌ"
# Símbolos de Piper que no son fonema: inicio, fin, pausa y espacio.
BOS, EOS = "^", "$"
FILLER_SYMBOLS = {" ", "_"}

# ---------------------------------------------------------------------------
# Clases de fonema (sólo para cortes y reportes; el inventario lo define F1b)
# ---------------------------------------------------------------------------

VOWEL_CHARS = set("aeiouɛɔəɪʊʌæɑɒøœyɐɚɜɘɨɯɤɵʉ")
STOPS = set("pbtdkgɡcɟqʔ")
AFFRICATES = {"tʃ", "dʒ", "ts", "dz", "t͡ʃ", "d͡ʒ"}
FRICATIVES = set("fvszʃʒθðxɣχʁhçʝβɸ")
NASALS = set("mnɲŋɱ")
LIQUIDS = set("lrɾɹʎɫɻ")
GLIDES = set("jwɥ")
SILENCE = "sil"


def strip_stress(ph: str) -> str:
    return "".join(c for c in ph if c not in STRESS_MARKS)


def phone_class(ph: str) -> str:
    """Clase gruesa de un fonema IPA: vocal, oclusiva, africada, fricativa, nasal, liquida,
    semivocal, silencio u otra."""
    if ph == SILENCE:
        return "silencio"
    base = strip_stress(ph).replace("ː", "")
    if not base:
        return "otra"
    if base in AFFRICATES:
        return "africada"
    c = base[0]
    if c in VOWEL_CHARS:
        return "vocal"
    if c in STOPS:
        return "oclusiva"
    if c in FRICATIVES:
        return "fricativa"
    if c in NASALS:
        return "nasal"
    if c in LIQUIDS:
        return "liquida"
    if c in GLIDES:
        return "semivocal"
    return "otra"


def is_stop(ph: str) -> bool:
    """Oclusivas y africadas: empiezan con un cierre."""
    return phone_class(ph) in ("oclusiva", "africada")


# ---------------------------------------------------------------------------
# Registro de voces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VoiceEntry:
    voice_id: str  # único en el registro, p. ej. "en_US-libritts_r-medium#123"
    lang: str  # es | fr | en
    model: str  # nombre del .onnx sin extensión
    speaker_id: Optional[int] = None
    speaker_name: Optional[str] = None
    gender: Optional[str] = None  # F | M | None (desconocido)
    gender_source: Optional[str] = None
    role: str = "train"  # train | test
    enabled: bool = True
    notes: str = ""

    @property
    def slug(self) -> str:
        """Nombre ASCII para archivos."""
        s = self.model if self.speaker_id is None else f"{self.model}_s{self.speaker_id}"
        return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def load_registry(path: Path | str | None = None) -> dict:
    """Lee el registro completo (dict con `voices`, `faltan`, etc.)."""
    return json.loads(Path(path or REGISTRY_PATH).read_text(encoding="utf8"))


def voices_for(
    lang: str,
    role: Optional[str] = None,
    registry: Optional[dict] = None,
    enabled_only: bool = True,
) -> list[VoiceEntry]:
    """Voces de un idioma, opcionalmente filtradas por rol (train | test)."""
    reg = registry if registry is not None else load_registry()
    fields = VoiceEntry.__dataclass_fields__
    out = []
    for v in reg["voices"]:
        if v["lang"] != lang:
            continue
        if enabled_only and not v.get("enabled", True):
            continue
        if role is not None and v.get("role") != role:
            continue
        out.append(VoiceEntry(**{k: v[k] for k in v if k in fields}))
    return out


# ---------------------------------------------------------------------------
# Variaciones con semilla
# ---------------------------------------------------------------------------

# noise_scale y noise_w_scale: factor sobre el valor por defecto de la voz (libritts usa
# 0,333 y las demás 0,667/0,8, así que un rango absoluto las trataría distinto).
# length_scale: absoluto (1 = velocidad de la voz).
DEFAULT_RANGES = {
    "noise_scale": (0.75, 1.25),
    "noise_w_scale": (0.75, 1.25),
    "length_scale": (0.85, 1.15),
}


@dataclass(frozen=True)
class Variation:
    k: int
    noise_scale: float
    noise_w_scale: float
    length_scale: float

    def as_dict(self) -> dict:
        return asdict(self)


def stable_seed(*parts) -> int:
    """Entero de 64 bits derivado de las partes (no depende de PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode("utf8")).digest()
    return int.from_bytes(h[:8], "little")


def sample_variations(
    n: int,
    seed: int,
    key: str,
    voice_defaults: dict,
    ranges: Optional[dict] = None,
) -> list[Variation]:
    """`n` variaciones uniformes en los rangos, reproducibles para (seed, key).

    `voice_defaults` = {"noise_scale": .., "noise_w_scale": ..} de la voz.
    """
    r = {**DEFAULT_RANGES, **(ranges or {})}
    rng = np.random.default_rng(stable_seed(seed, key))
    out = []
    for k in range(n):
        ns = voice_defaults["noise_scale"] * rng.uniform(*r["noise_scale"])
        nw = voice_defaults["noise_w_scale"] * rng.uniform(*r["noise_w_scale"])
        ls = rng.uniform(*r["length_scale"])
        out.append(Variation(k, round(float(ns), 4), round(float(nw), 4), round(float(ls), 4)))
    return out


# ---------------------------------------------------------------------------
# Acento
# ---------------------------------------------------------------------------

STRESS_MODES = ("espeak", "regla", "none")
"""Cómo se marca el acento en el `[[...]]` que recibe Piper.

- `espeak` (por defecto): se corre espeak-ng (el de F1, `utils.ipa`, con la voz de F1 del
  idioma) sobre la grafía y se ubica su acento en las unidades normalizadas con
  `utils.ipa.stress_from_raw` (normaliza por separado lo de antes y lo de después de la
  unidad acentuada, así ᵻ, iə, aɪɚ, ɑːɹ o los diptongos partidos en es no descuadran). Si
  espeak no marca acento (monosílabos átonos: *of*, *de*), la palabra va sin acento, como la
  leería Piper desde texto; si sólo marca secundario (*had*), se pasa ˌ. Si la transcripción
  de la grafía no coincide con las unidades, se usa la regla. Las pseudopalabras usan lo
  mismo sobre su grafía derivada: si espeak la lee exactamente como los fonemas pedidos, su
  acento; si no, la regla. Cada muestra registra `stress_source` (espeak | regla | none).
- `regla`: regla por idioma para todo (ver `default_stress_index`).
- `none`: sin acento.

Decisión (2026-11-23, experiments/voices/stress_test.json, 5 palabras × 2 voces × 3
idiomas × 3 repeticiones contra wav2vec2): con acento el error absoluto mediano de los
límites es menor que sin acento y mejora en 5 de 6 voces (cifras en el json). El modelo se
entrenó con los acentos de espeak: sin ellos la entrada queda fuera de distribución. El
acento suma sus muestras a su vocal."""


@dataclass(frozen=True)
class StressPlan:
    index: Optional[int]  # vocal acentuada en las unidades (None = sin acento)
    mark: str  # ˈ | ˌ
    source: str  # espeak | regla | none
    detail: str = ""  # primary | secondary | sin_acento | mismatch | ...


def plan_stress(units: Sequence[str], lang: str, mode: str = "espeak", spelling: Optional[str] = None,
                espeak_voice: Optional[str] = None) -> StressPlan:
    """Acento para una unidad (palabra o pseudopalabra). Ver `STRESS_MODES`."""
    if mode not in STRESS_MODES:
        raise ValueError(f"stress inválido: {mode}")
    if mode == "none":
        return StressPlan(None, "ˈ", "none", "modo_none")
    detail = "modo_regla"
    if mode == "espeak":
        if spelling:
            from utils import ipa

            st = ipa.espeak_stress(spelling, lang, [strip_stress(u) for u in units], espeak_voice)
            if st.kind in ("primary", "secondary"):
                return StressPlan(st.index, st.mark, "espeak", st.kind)
            if st.kind == "none":
                return StressPlan(None, "ˈ", "espeak", "sin_acento")
            detail = st.kind
        else:
            detail = "sin_grafia"
    return StressPlan(default_stress_index(units, lang), "ˈ", "regla", detail)


def default_stress_index(units: Sequence[str], lang: str) -> Optional[int]:
    """Regla simple por idioma (para pseudopalabras):

    - es: llana si termina en vocal, n o s; si no, aguda.
    - fr: última vocal que no sea ə.
    - en: primera vocal.
    """
    vow = _nuclei(units)
    if not vow:
        return None
    if lang == "es":
        last = strip_stress(units[-1])
        if len(vow) >= 2 and (phone_class(last) == "vocal" or last in ("n", "s")):
            return vow[-2]
        return vow[-1]
    if lang == "fr":
        full = [i for i in vow if strip_stress(units[i]) != "ə"]
        return (full or vow)[-1]
    return vow[0]


def _nuclei(units: Sequence[str]) -> list[int]:
    """Índices de las unidades vocálicas."""
    return [i for i, u in enumerate(units) if phone_class(u) == "vocal"]


def stress_index_from_espeak(espeak_ipa: str, units: Sequence[str]) -> Optional[int]:
    """(Heredada; la síntesis usa `plan_stress`.) Índice (en `units`) de la vocal con el acento
    primario según espeak, contando núcleos en la cadena sin separadores.

    Cuenta núcleos vocálicos (corridas de caracteres vocálicos) en la salida de espeak hasta
    el primer ˈ. Devuelve None si no hay acento o si la cantidad de núcleos no coincide.
    """
    s = espeak_ipa.replace("ˌ", "")
    if "ˈ" not in s:
        return None
    nuclei_es, stressed, in_v, pending = 0, None, False, False
    for c in s:
        if c == "ˈ":
            pending, in_v = True, False
            continue
        if c in VOWEL_CHARS:
            if not in_v:
                if pending and stressed is None:
                    stressed = nuclei_es
                nuclei_es += 1
                pending = False
            in_v = True
        elif c in "ːˑ̃":
            continue
        else:
            in_v = False
    vow = _nuclei(units)
    if stressed is None or nuclei_es != len(vow):
        return None
    return vow[stressed]


# Reescrituras al alfabeto de Piper cuando la voz no tiene el símbolo de F1b. Se registran en
# el `piper_text` de cada muestra. ɝ: espeak en-us (con el que se entrenó libritts) escribe ɜː.
PIPER_FALLBACK = {"g": "ɡ", "ɡ": "g", "ɝ": "ɜː"}


def piper_units(units: Sequence[str], id_map: dict) -> list[str]:
    """Unidades reescritas al alfabeto del id map de Piper (g → ɡ, ɝ → ɜː si hace falta).

    Lanza ValueError si queda algún punto de código sin id.
    """
    out = []
    for u in units:
        v = "".join(c if c in id_map or c not in PIPER_FALLBACK else PIPER_FALLBACK[c] for c in u)
        missing = [c for c in v if c not in id_map]
        if missing:
            raise ValueError(f"símbolos sin id en la voz: {missing} (fonema {u!r})")
        out.append(v)
    return out


def to_piper_text(units: Sequence[str], stress_index: Optional[int] = None, mark: str = "ˈ") -> str:
    """`[[...]]` con las unidades pegadas y, si corresponde, ˈ (o ˌ) delante de la vocal acentuada."""
    if mark not in STRESS_MARKS:
        raise ValueError(f"marca de acento inválida: {mark!r}")
    s = "".join((mark + u) if i == stress_index else u for i, u in enumerate(units))
    return f"[[{s}]]"


# ---------------------------------------------------------------------------
# Agrupación de la alineación
# ---------------------------------------------------------------------------


class AlignmentMismatch(ValueError):
    pass


@dataclass
class Grouped:
    """Alineación agrupada, en muestras del audio."""

    lead_end: int  # fin del silencio inicial (^)
    segments: list  # [(unidad, inicio, fin)]
    trail_start: int  # inicio del silencio final ($)
    n_samples: int


def group_alignment(symbols: Sequence[tuple[str, int]], units: Sequence[str]) -> Grouped:
    """Agrupa la alineación por punto de código de Piper en las unidades del vocabulario.

    `symbols`: [(símbolo, n_muestras)] tal como lo da Piper, con ^ al principio y $ al final.
    `units`: los fonemas en el alfabeto de Piper (ver `piper_units`).
    El acento (ˈ ˌ) y los rellenos (espacio, _) suman sus muestras a la unidad siguiente,
    así los segmentos quedan contiguos. Lanza AlignmentMismatch si las cadenas no coinciden.
    """
    syms = list(symbols)
    n_total = int(sum(n for _, n in syms))
    pos, t = 0, 0
    lead_end = 0
    while pos < len(syms) and syms[pos][0] in {BOS} | FILLER_SYMBOLS:
        t += int(syms[pos][1])
        pos += 1
    lead_end = t
    segs = []
    for u in units:
        acc, start = "", t
        while acc != u:
            if pos >= len(syms):
                raise AlignmentMismatch(f"se acabaron los símbolos buscando {u!r}")
            sym, n = syms[pos]
            pos += 1
            t += int(n)
            if sym in STRESS_MARKS or sym in FILLER_SYMBOLS:
                continue
            acc += sym
            if not u.startswith(acc):
                raise AlignmentMismatch(f"esperaba {u!r}, vino {acc!r}")
        segs.append((u, start, t))
    trail_start = t
    rest = [s for s, _ in syms[pos:] if s not in {EOS} | FILLER_SYMBOLS]
    if rest:
        raise AlignmentMismatch(f"sobran símbolos: {rest}")
    return Grouped(lead_end, segs, trail_start, n_total)


# ---------------------------------------------------------------------------
# Cortes
# ---------------------------------------------------------------------------


@dataclass
class Cut:
    label: str  # fonema (o "sil")
    cls: str
    index: int  # posición en la palabra; -1 silencio inicial, -2 silencio final
    start: int  # en muestras del audio de la palabra, con margen
    end: int
    core_start: int  # segmento de Piper sin margen
    core_end: int
    pad_left: int = 0  # ceros agregados para llegar a la duración mínima
    pad_right: int = 0

    @property
    def length(self) -> int:
        return self.end - self.start + self.pad_left + self.pad_right


def plan_cuts(
    grouped: Grouped,
    sr: int,
    labels: Optional[Sequence[str]] = None,
    margin_ms: float = 20.0,
    min_dur_ms: float = 60.0,
    pad_mode: str = "ceros",
    include_silence: bool = True,
    silence_max_ms: float = 200.0,
) -> list[Cut]:
    """Ventanas de corte para cada fonema y, si hay lugar, para el silencio.

    - Fonema i: [inicio − margen, fin + margen] recortado al audio. La oclusiva usa su
      segmento de Piper entero (cierre + explosión).
    - Si la ventana es más corta que `min_dur_ms`: `pad_mode="ceros"` agrega ceros mitad y
      mitad; `pad_mode="contexto"` agranda la ventana con audio vecino y, si toca un borde,
      completa con ceros.
    - Silencio: del inicio del audio hasta (primer fonema − margen), y de (último fonema +
      margen) al final, tomando como mucho `silence_max_ms` lejos del habla. Si el tramo es
      más corto que `min_dur_ms` no se corta (no se rellena silencio con ceros).
    """
    if pad_mode not in ("ceros", "contexto"):
        raise ValueError(f"pad_mode inválido: {pad_mode}")
    n = grouped.n_samples
    m = int(round(margin_ms * sr / 1000))
    min_len = int(round(min_dur_ms * sr / 1000))
    labels = list(labels) if labels is not None else [u for u, _, _ in grouped.segments]
    cuts = []
    for i, ((_, s, e), lab) in enumerate(zip(grouped.segments, labels)):
        a, b = max(0, s - m), min(n, e + m)
        pl = pr = 0
        need = min_len - (b - a)
        if need > 0:
            if pad_mode == "contexto":
                left = min(need // 2, a)
                right = min(need - left, n - b)
                left = min(need - right, a)  # si a la derecha no alcanzó, más a la izquierda
                a, b = a - left, b + right
                need = min_len - (b - a)
            if need > 0:
                pl, pr = need // 2, need - need // 2
        cuts.append(Cut(lab, phone_class(lab), i, a, b, s, e, pl, pr))
    if include_silence and grouped.segments:
        smax = int(round(silence_max_ms * sr / 1000))
        first, last = grouped.segments[0][1], grouped.segments[-1][2]
        lead_end = first - m
        if lead_end >= min_len:
            cuts.append(Cut(SILENCE, "silencio", -1, 0, min(lead_end, smax), 0, lead_end))
        trail_start = last + m
        if n - trail_start >= min_len:
            cuts.append(Cut(SILENCE, "silencio", -2, max(trail_start, n - smax), n, trail_start, n))
    return cuts


def is_quiet(segment: np.ndarray, word_audio: np.ndarray, max_rel_db: float = -25.0) -> bool:
    """¿El segmento (silencio) está al menos `-max_rel_db` dB por debajo de la palabra?

    Referencia: potencia media de la palabra entera. Descarta "silencios" que traen
    respiración o el arranque del habla (en la prueba, algunos llegaban a −20 dB absolutos).
    """
    p_seg = float(np.mean(np.asarray(segment, np.float64) ** 2)) + 1e-12
    p_word = float(np.mean(np.asarray(word_audio, np.float64) ** 2)) + 1e-12
    return 10 * np.log10(p_seg / p_word) <= max_rel_db


def extract_cut(audio: np.ndarray, cut: Cut) -> np.ndarray:
    seg = audio[cut.start:cut.end]
    if cut.pad_left or cut.pad_right:
        seg = np.pad(seg, (cut.pad_left, cut.pad_right))
    return seg.astype(np.float32)


# ---------------------------------------------------------------------------
# Métricas de calidad
# ---------------------------------------------------------------------------

QUALITY_THRESHOLDS = {
    # SNR estimada = potencia media del 50 % de cuadros más fuertes / la del 10 % más débil
    # (cuadros de 20 ms sobre todas las palabras de prueba). Sólo detecta ruido estacionario
    # fuerte: en las voces bajadas va de 30 a 62 dB y NO separa a fr_FR-mls (34–42 dB), cuyo
    # ruido se oye pero no queda en el piso. Umbral holgado para atrapar un piso de ruido a
    # −25 dB del habla. Ver experiments/voices/quality.json.
    "snr_db_min": 25.0,
    # Duración por fonema (punto de código agrupado, sin ^ $), con los parámetros por defecto
    # de la voz. Buenas: mediana 70–105 ms, p95 115–235 ms. fr_FR-mls: mediana 185–325 ms,
    # p95 490–725 ms. Éste es el criterio que la descarta.
    "phone_median_ms_max": 160.0,
    "phone_p95_ms_max": 320.0,
    # Silencio inicial (^) mayor a 300 ms en más del 20 % de las palabras (jessica: 0,4 s).
    "lead_silence_ms": 300.0,
    "lead_silence_frac_max": 0.20,
    # Palabras cuya alineación falló o no cuadró.
    "align_fail_frac_max": 0.05,
}


def frame_rms_db(audio: np.ndarray, sr: int, frame_ms: float = 20.0) -> np.ndarray:
    hop = max(1, int(sr * frame_ms / 1000))
    n = len(audio) // hop
    if n == 0:
        return np.array([])
    fr = audio[: n * hop].reshape(n, hop).astype(np.float64)
    return 10 * np.log10((fr ** 2).mean(axis=1) + 1e-12)


def estimate_snr_db(audios: Iterable[np.ndarray], sr: int, frame_ms: float = 20.0, cap: float = 80.0) -> float:
    """SNR estimada sin referencia: cuadros fuertes contra el piso de ruido.

    Potencia media (en lineal) del 50 % de cuadros más fuertes sobre la del 10 % más débil.
    Una voz limpia de Piper tiene un piso casi digital (SNR alta, se topea en `cap`); una
    con ruido de fondo, como fr_FR-mls, tiene el ruido en los silencios.
    """
    db = np.concatenate([frame_rms_db(a, sr, frame_ms) for a in audios])
    if db.size < 10:
        return float("nan")
    p = np.sort(10 ** (db / 10))
    k = max(1, int(0.1 * len(p)))
    noise = p[:k].mean()
    speech = p[len(p) // 2:].mean()
    return float(min(cap, 10 * np.log10(speech / max(noise, 1e-12))))


def merge_codepoint_durations(symbols: Sequence[tuple[str, int]]) -> list[tuple[str, int]]:
    """Duración por fonema aproximada desde la alineación cruda (modo texto, sin las
    unidades de F1): acento y rellenos suman al símbolo siguiente; ː y diacríticos
    combinantes suman al anterior. Excluye ^ y $."""
    out: list[list] = []
    pending = 0
    for sym, n in symbols:
        if sym in (BOS, EOS):
            continue
        if sym in STRESS_MARKS or sym in FILLER_SYMBOLS:
            pending += int(n)
            continue
        if out and (sym in "ːˑ" or "̀" <= sym <= "ͯ"):
            out[-1][0] += sym
            out[-1][1] += int(n)
            continue
        out.append([sym, int(n) + pending])
        pending = 0
    return [(s, n) for s, n in out]


def estimate_f0(audios: Iterable[np.ndarray], sr: int) -> float:
    """F0 mediana (Hz) de los cuadros sonoros, con pYIN de librosa."""
    import librosa

    f0s = []
    for a in audios:
        f0, voiced, _ = librosa.pyin(a.astype(np.float32), fmin=60, fmax=400, sr=sr, frame_length=1024)
        f0s.append(f0[voiced & np.isfinite(f0)])
    f = np.concatenate(f0s) if f0s else np.array([])
    return float(np.median(f)) if f.size else float("nan")


# Género estimado por F0 mediana (no es una etiqueta del dataset): ≥ 170 Hz → F, ≤ 150 Hz → M,
# en el medio queda sin asignar. Hay que confirmarlo escuchando o con la metadata del corpus.
GENDER_F0_F_MIN = 170.0
GENDER_F0_M_MAX = 150.0


def gender_from_f0(f0: float) -> Optional[str]:
    if not np.isfinite(f0):
        return None
    if f0 >= GENDER_F0_F_MIN:
        return "F"
    if f0 <= GENDER_F0_M_MAX:
        return "M"
    return None


def quality_metrics(probes: Sequence[dict], sr: int) -> dict:
    """Métricas de una voz sobre sus palabras de prueba.

    `probes`: [{"audio": ndarray, "symbols": [(sym, n)] | None}].
    """
    durs, leads, fails = [], [], 0
    for p in probes:
        if not p.get("symbols"):
            fails += 1
            continue
        syms = p["symbols"]
        leads.append(syms[0][1] / sr * 1000 if syms[0][0] == BOS else 0.0)
        durs += [n / sr * 1000 for _, n in merge_codepoint_durations(syms)]
    d = np.array(durs) if durs else np.array([np.nan])
    return {
        "n_words": len(probes),
        "snr_db": round(estimate_snr_db([p["audio"] for p in probes], sr), 1),
        "phone_median_ms": round(float(np.nanmedian(d)), 1),
        "phone_p95_ms": round(float(np.nanpercentile(d, 95)), 1),
        "phone_max_ms": round(float(np.nanmax(d)), 1),
        "lead_silence_median_ms": round(float(np.median(leads)), 1) if leads else None,
        "lead_silence_frac": round(float(np.mean(np.array(leads) > QUALITY_THRESHOLDS["lead_silence_ms"])), 3)
        if leads else None,
        "align_fail_frac": round(fails / max(1, len(probes)), 3),
        "word_median_ms": round(float(np.median([len(p["audio"]) / sr * 1000 for p in probes])), 1),
    }


def quality_verdict(metrics: dict, thresholds: Optional[dict] = None) -> tuple[bool, list[str]]:
    """(pasa, motivos de rechazo)."""
    t = {**QUALITY_THRESHOLDS, **(thresholds or {})}
    why = []
    if not (metrics["snr_db"] >= t["snr_db_min"]):
        why.append(f"SNR {metrics['snr_db']} dB < {t['snr_db_min']}")
    if not (metrics["phone_median_ms"] <= t["phone_median_ms_max"]):
        why.append(f"fonema mediano {metrics['phone_median_ms']} ms > {t['phone_median_ms_max']}")
    if not (metrics["phone_p95_ms"] <= t["phone_p95_ms_max"]):
        why.append(f"fonema p95 {metrics['phone_p95_ms']} ms > {t['phone_p95_ms_max']}")
    if metrics["lead_silence_frac"] is not None and metrics["lead_silence_frac"] > t["lead_silence_frac_max"]:
        why.append(f"silencio inicial largo en {metrics['lead_silence_frac']:.0%} de las palabras")
    if metrics["align_fail_frac"] > t["align_fail_frac_max"]:
        why.append(f"alineación fallida en {metrics['align_fail_frac']:.0%}")
    return (not why), why


# ---------------------------------------------------------------------------
# Piper
# ---------------------------------------------------------------------------


@dataclass
class SynthResult:
    audio: np.ndarray
    sr: int
    symbols: list  # [(sym, n)] crudo de Piper
    grouped: Optional[Grouped]
    piper_text: str
    params: dict = field(default_factory=dict)


class PiperSynth:
    """Carga voces de Piper (con alineaciones) bajo demanda y sintetiza."""

    def __init__(self, voices_dir: Path | str | None = None):
        self.voices_dir = Path(voices_dir or VOICES_DIR)
        self._loaded: dict = {}

    def voice(self, model: str):
        if model not in self._loaded:
            from piper import PiperVoice

            path = self.voices_dir / f"{model}.onnx"
            if not path.exists():
                raise FileNotFoundError(f"falta la voz {path} (no se bajó)")
            self._loaded[model] = PiperVoice.load(path, include_alignments=True)
        return self._loaded[model]

    def defaults(self, model: str) -> dict:
        c = self.voice(model).config
        return {"noise_scale": float(c.noise_scale), "noise_w_scale": float(c.noise_w_scale),
                "length_scale": float(c.length_scale)}

    def espeak_phonemes(self, model: str, text: str) -> str:
        """Salida de espeak (la de la voz) para un texto, con acentos."""
        return "".join("".join(s) for s in self.voice(model).phonemize(text))

    def stress_for(self, model: str, units: Sequence[str], lang: str, mode: str = "espeak",
                   spelling: Optional[str] = None, espeak_voice: Optional[str] = None) -> tuple[Optional[int], str]:
        """(índice de la vocal acentuada, fuente: espeak | regla | none). Ver `plan_stress`;
        `model` no se usa (el acento sale del espeak de F1, no del de la voz)."""
        p = plan_stress(units, lang, mode, spelling, espeak_voice)
        return p.index, p.source

    def _run(self, entry: VoiceEntry, text: str, var: Optional[Variation]):
        from piper import SynthesisConfig

        kw = {"speaker_id": entry.speaker_id}
        if var is not None:
            kw.update(noise_scale=var.noise_scale, noise_w_scale=var.noise_w_scale, length_scale=var.length_scale)
        chunks = list(self.voice(entry.model).synthesize(text, SynthesisConfig(**kw), include_alignments=True))
        audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
        if any(c.phoneme_alignments is None for c in chunks):
            symbols = None
        else:
            symbols = [(a.phoneme, int(a.num_samples)) for c in chunks for a in c.phoneme_alignments]
        return audio, self.voice(entry.model).config.sample_rate, symbols

    def synth_units(
        self,
        entry: VoiceEntry,
        units: Sequence[str],
        var: Optional[Variation] = None,
        stress_index: Optional[int] = None,
        stress_mark: str = "ˈ",
    ) -> SynthResult:
        """Sintetiza la transcripción normalizada y agrupa la alineación en sus unidades."""
        pu = piper_units(units, self.voice(entry.model).config.phoneme_id_map)
        text = to_piper_text(pu, stress_index, stress_mark)
        audio, sr, symbols = self._run(entry, text, var)
        grouped = None
        if symbols is not None:
            try:
                grouped = group_alignment(symbols, pu)
            except AlignmentMismatch:
                grouped = None
        return SynthResult(audio, sr, symbols or [], grouped, text, var.as_dict() if var else {})

    def synth_text(self, entry: VoiceEntry, text: str, var: Optional[Variation] = None) -> SynthResult:
        """Síntesis desde texto (fonemiza la voz): para las palabras de prueba de calidad."""
        audio, sr, symbols = self._run(entry, text, var)
        return SynthResult(audio, sr, symbols or [], None, text, var.as_dict() if var else {})


# Palabras de prueba para el filtro de calidad: las del piloto (PLAN_DATOS.md §6).
PROBE_WORDS = {
    "es": ["perro", "pero", "chancho", "queso", "gente", "guerra", "pingüino", "calle", "lluvia", "cielo",
           "zapato", "jamón", "hijo", "taxi", "fresa", "mano", "niño", "rosa", "agua", "dedo"],
    "fr": ["oiseau", "chapeau", "fromage", "grenouille", "chien", "femme", "temps", "fils", "ville", "fille",
           "soleil", "maison", "jaune", "gâteau", "pain", "vache", "seize", "zéro", "tasse", "monde"],
    "en": ["through", "cat", "knight", "water", "one", "great", "thought", "ship", "measure", "judge",
           "chair", "laugh", "island", "fish", "zoo", "moon", "sing", "bread", "colonel", "yacht"],
}


def evaluate_voice(synth: PiperSynth, entry: VoiceEntry, words: Optional[Sequence[str]] = None,
                   with_f0: bool = True) -> dict:
    """Sintetiza las palabras de prueba con los valores por defecto y mide calidad (y F0)."""
    words = list(words or PROBE_WORDS[entry.lang])
    probes = []
    for w in words:
        r = synth.synth_text(entry, w)
        probes.append({"audio": r.audio, "symbols": r.symbols or None})
    sr = synth.voice(entry.model).config.sample_rate
    m = quality_metrics(probes, sr)
    if with_f0:
        m["f0_median_hz"] = round(estimate_f0([p["audio"] for p in probes], sr), 1)
    ok, why = quality_verdict(m)
    return {"voice_id": entry.voice_id, "lang": entry.lang, "model": entry.model,
            "speaker_id": entry.speaker_id, "metrics": m, "pass": ok, "reasons": why}
