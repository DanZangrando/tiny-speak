"""Datos de los jueces (TinyEars) desde el audio de Piper de F2.

Lee los índices de ``data/audios/<lang>/<kind>/index.tsv`` (utils/audio_store) y arma las
particiones de cada juez, sin mezclar idiomas:

- **Juez 1 (fonemas):** cortes de ``phonemes/`` (palabras de train del vocabulario) más los de
  ``phonemes_pool/`` (palabras del pool que completan las clases chicas, FONEMAS.md §5). Clases:
  los fonemas que aparecen, más ``sil`` (silencio inicial y final) si está.
- **Juez 2 (palabras):** muestras de ``words/``. Clases: las 1200 palabras del vocabulario, todas
  (el niño ya conoce la palabra hablada, PLAN_IPA §0b).

Particiones, iguales para los dos jueces:

- ``test``: las voces con ``voice_role = test`` del registro. El juez nunca las escucha al
  entrenar; la compuerta del juez se mide acá (training/judge_gate.py).
- ``val``: la variación ``val_variation`` (por defecto la última, v04) de las voces de train. Sólo
  para elegir el checkpoint; comparte palabras y voces con train, así que no dice nada de
  generalización.
- ``train``: el resto de las variaciones de las voces de train.

La partición es determinista (no depende de la semilla): la semilla sólo cambia el
entrenamiento, así que dos réplicas comparan el mismo problema.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from utils.audio import AUDIO_SR

ROOT = Path(__file__).resolve().parents[1]
AUDIO_ROOT = ROOT / "data" / "audios"
LEXICON_ROOT = ROOT / "data" / "lexicon"
JUDGE_KINDS = {"phonemes": ("phonemes", "phonemes_pool", "mswc_phonemes"), "words": ("words", "mswc_words")}
# Fuentes opcionales: se usan si se piden y el índice existe
OPTIONAL_KINDS = {"phonemes_pool", "mswc_words", "mswc_phonemes"}
MSWC_KINDS = {"mswc_words", "mswc_phonemes"}
# Índices cuyas filas no tienen wav propio: apuntan al clip y se recortan al cargar
# (scripts/align_mswc_phonemes.py), con el mismo margen y largo mínimo que los cortes de Piper.
SLICE_KINDS = {"mswc_phonemes"}
CUT_MARGIN_MS = 20.0
CUT_MIN_MS = 60.0
MSWC_PREFIX = "mswc:"


def voice_group(voice_id: str) -> str:
    """Las voces de MSWC (miles de hablantes con pocos clips cada uno) se agrupan en «mswc» para
    la normalización y para el informe; las de Piper van cada una por su lado."""
    return "mswc" if voice_id.startswith(MSWC_PREFIX) else voice_id
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Item:
    path: str
    label: str
    voice_id: str
    voice_role: str
    variation: int
    unit_id: str
    source: str  # palabra de la que sale (cortes) o la palabra misma
    dur_ms: float = 0.0
    start_ms: Optional[float] = None  # sólo SLICE_KINDS: tramo del clip de ``path``
    end_ms: Optional[float] = None


def _read_index(path: Path) -> List[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _variation(row: dict) -> int:
    try:
        return int(json.loads(row.get("params") or "{}").get("k", 0))
    except ValueError:
        return 0


def judge_items(lang: str, judge: str, root: Path | str = AUDIO_ROOT, *, include_pool: bool = True,
                include_mswc: bool = False) -> List[Item]:
    """Todas las muestras de un juez en un idioma, con su voz, su rol y su variación. ``include_mswc``
    suma el habla real de MSWC: clips al juez de palabras (scripts/fetch_mswc.py) y fonemas por
    alineación forzada al de fonemas (scripts/align_mswc_phonemes.py)."""
    if judge not in JUDGE_KINDS:
        raise ValueError(f"juez desconocido: {judge} (phonemes | words)")
    items: List[Item] = []
    for kind in JUDGE_KINDS[judge]:
        if (kind == "phonemes_pool" and not include_pool) or (kind in MSWC_KINDS and not include_mswc):
            continue
        idx = Path(root) / lang / kind / "index.tsv"
        if not idx.exists():
            if kind == "mswc_words":
                raise FileNotFoundError(f"falta {idx}: correr scripts/fetch_mswc.py --lang {lang}")
            if kind == "mswc_phonemes":
                raise FileNotFoundError(f"falta {idx}: correr scripts/align_mswc_phonemes.py --lang {lang}")
            if kind in OPTIONAL_KINDS:
                continue
            raise FileNotFoundError(f"falta {idx}: correr scripts/generate_audio_piper.py --lang {lang}")
        for r in _read_index(idx):
            sl = {}
            if kind in SLICE_KINDS:
                s, e = float(r["start_ms"]), float(r["end_ms"])
                sl = {"start_ms": s, "end_ms": e, "dur_ms": max(CUT_MIN_MS, e - s + 2 * CUT_MARGIN_MS)}
            items.append(Item(path=os.path.normpath(idx.parent / r["file"]),
                              label=r["label"] if judge == "phonemes" else r["unit_id"],
                              voice_id=r["voice_id"], voice_role=r["voice_role"], variation=_variation(r),
                              unit_id=r["unit_id"], source=(r.get("source_sample") or r["sample_id"]).split("/", 1)[0],
                              **{"dur_ms": float(r.get("dur_ms") or 0), **sl}))
    return items


def split_items(items: Sequence[Item], val_variation: int = 4) -> Dict[str, List[Item]]:
    """test = voces de test; val = la variación ``val_variation`` de las voces de train (Piper) o los
    hablantes con rol val (MSWC); train = el resto."""
    out: Dict[str, List[Item]] = {s: [] for s in SPLITS}
    for it in items:
        if it.voice_role in ("test", "val"):
            out[it.voice_role].append(it)
        elif it.variation == val_variation:
            out["val"].append(it)
        else:
            out["train"].append(it)
    return out


def _mswc_train(items: Sequence[Item]) -> List[Item]:
    return [it for it in items if it.voice_id.startswith(MSWC_PREFIX) and it.voice_role == "train"]


def mswc_train_speakers(lang: str, n: Optional[int] = None, root: Path | str = AUDIO_ROOT, seed: int = 0) -> List[str]:
    """Hablantes de MSWC de train del idioma; con ``n``, una muestra al azar (con semilla) de ``n``."""
    spk = sorted({it.voice_id for it in _mswc_train(judge_items(lang, "words", root, include_mswc=True))})
    if n is None or n >= len(spk):
        return spk
    return sorted(np.random.default_rng(seed).choice(spk, size=n, replace=False).tolist())


def mswc_train_counts(lang: str, root: Path | str = AUDIO_ROOT, lexicon_root: Path | str = LEXICON_ROOT,
                      speakers: Optional[Sequence[str]] = None) -> List[int]:
    """Clips de MSWC de train por palabra del vocabulario (0 si no tiene), de mayor a menor; con
    ``speakers``, sólo los de esos hablantes."""
    keep = set(speakers) if speakers is not None else None
    c = Counter(it.unit_id for it in _mswc_train(judge_items(lang, "words", root, include_mswc=True))
                if keep is None or it.voice_id in keep)
    return sorted((c.get(w, 0) for w in word_labels(lang, lexicon_root)), reverse=True)


def equate_mswc(langs: Sequence[str], root: Path | str = AUDIO_ROOT, lexicon_root: Path | str = LEXICON_ROOT,
                seed: int = 0) -> Dict[str, dict]:
    """Iguala el MSWC de train entre idiomas en dos pasos:

    1. **hablantes:** cada idioma se queda con una muestra al azar de tantos hablantes de train como
       tenga el idioma con menos;
    2. **clips por palabra:** con esos hablantes, en cada rango (la palabra con más clips, la
       segunda, ...) el mínimo entre idiomas. Todos quedan con la misma distribución de clips por
       palabra, incluida la cantidad de palabras sin ningún clip.

    Devuelve {idioma: {"speakers": [...], "profile": [...]}} para ``cap_mswc_train``."""
    n = min(len(mswc_train_speakers(l, None, root)) for l in langs)
    spk = {l: mswc_train_speakers(l, n, root, seed) for l in langs}
    counts = [mswc_train_counts(l, root, lexicon_root, spk[l]) for l in langs]
    if len({len(c) for c in counts}) != 1:
        raise ValueError(f"los vocabularios no tienen el mismo tamaño: {[len(c) for c in counts]}")
    profile = [min(col) for col in zip(*counts)]
    return {l: {"speakers": spk[l], "profile": profile} for l in langs}


def cap_mswc_train(items: Sequence[Item], profile: Sequence[int], seed: int = 0,
                   speakers: Optional[Sequence[str]] = None) -> List[Item]:
    """Recorta los clips de MSWC de train al ``profile`` (de mayor a menor). Las palabras se ordenan
    por cuántos clips tienen, con empates al azar, y la del rango k se queda con ``profile[k]``.
    Dentro de cada palabra se toma primero un clip por hablante, así se conservan la mayor cantidad
    de hablantes. Con ``speakers``, antes descarta los clips de train de otros hablantes. No toca
    Piper ni val/test."""
    rng = np.random.default_rng(seed)
    keep = set(speakers) if speakers is not None else None
    by_word: Dict[str, List[Item]] = {}
    rest = []
    for it in items:
        if it.voice_id.startswith(MSWC_PREFIX) and it.voice_role == "train":
            if keep is None or it.voice_id in keep:
                by_word.setdefault(it.unit_id, []).append(it)
        else:
            rest.append(it)
    words = sorted({it.unit_id for it in items} | set(by_word))
    tie = rng.permutation(len(words))
    ranked = sorted(range(len(words)), key=lambda i: (-len(by_word.get(words[i], [])), tie[i]))
    kept = []
    for rank, i in enumerate(ranked):
        its = by_word.get(words[i], [])
        cap = profile[rank] if rank < len(profile) else 0
        if not its or cap <= 0:
            continue
        order = rng.permutation(len(its))
        seen, first, later = set(), [], []
        for j in order:
            (later if its[j].voice_id in seen else first).append(its[j])
            seen.add(its[j].voice_id)
        kept.extend((first + later)[:cap])
    return rest + kept


def equate_mswc_phonemes(items: Sequence[Item], lang: str, mswc_equated: dict,
                         root: Path | str = AUDIO_ROOT) -> List[Item]:
    """Juez de fonemas igualado: de MSWC de train quedan sólo los cortes de los clips que el juez
    de palabras igualado usa (``cap_mswc_train`` con los mismos hablantes y perfil). Los idiomas
    parten así de los mismos hablantes y clips por palabra; lo que cambia es cuántos fonemas
    tiene cada palabra y cuántos clips pasan el filtro de la alineación."""
    words = judge_items(lang, "words", root, include_mswc=True)
    kept = {it.path for it in cap_mswc_train(words, mswc_equated["profile"], seed=0, speakers=mswc_equated["speakers"])
            if it.voice_id.startswith(MSWC_PREFIX) and it.voice_role == "train"}
    return [it for it in items
            if not (it.voice_id.startswith(MSWC_PREFIX) and it.voice_role == "train") or it.path in kept]


def word_labels(lang: str, lexicon_root: Path | str = LEXICON_ROOT) -> Dict[str, str]:
    """word_id → grafía, del vocabulario (para mostrar las clases del juez 2)."""
    with (Path(lexicon_root) / lang / "vocab.tsv").open(encoding="utf-8", newline="") as fh:
        return {r["word_id"]: r["word"] for r in csv.DictReader(fh, delimiter="\t")}


def slice_cut(audio: np.ndarray, sr: int, start_ms: float, end_ms: float) -> np.ndarray:
    """Tramo [inicio − margen, fin + margen] del clip, como los cortes de Piper: si queda más corto
    que ``CUT_MIN_MS`` se completa con ceros mitad y mitad."""
    m = CUT_MARGIN_MS / 1000 * sr
    a, b = max(0, int(round(start_ms / 1000 * sr - m))), min(len(audio), int(round(end_ms / 1000 * sr + m)))
    seg = audio[a:b]
    short = int(round(CUT_MIN_MS / 1000 * sr)) - len(seg)
    if short > 0:
        seg = np.pad(seg, (short // 2, short - short // 2))
    return seg


class JudgeAudioDataset(Dataset):
    """Carga cada wav del disco al pedirlo y lo pasa a ``target_sr`` (mono, float32)."""

    def __init__(self, items: Sequence[Item], class_names: Sequence[str], target_sr: int = AUDIO_SR,
                 speed_perturb: Optional[Tuple[float, float]] = None) -> None:
        """``speed_perturb`` = (mín, máx): cada vez que se lee, el audio se acelera o se frena por un
        factor al azar en ese rango, como si se grabara más rápido o más lento: cambia a la vez la
        duración, el tono y los formantes (Ko et al. 2015). Sólo para train."""
        self.items = list(items)
        self.class_names = list(class_names)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.target_sr = target_sr
        self.speed_perturb = speed_perturb

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        it = self.items[i]
        import soundfile as sf
        import torchaudio.functional as AF

        audio, sr = sf.read(it.path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if it.start_ms is not None:
            audio = slice_cut(audio, sr, it.start_ms, it.end_ms)
        wav = torch.from_numpy(np.ascontiguousarray(audio))
        src = sr
        if self.speed_perturb:
            lo, hi = self.speed_perturb
            factor = lo + (hi - lo) * float(torch.rand(()))
            src = int(round(sr * factor / 50)) * 50  # tasa redonda: el remuestreo racional queda chico
        if src != self.target_sr:
            wav = AF.resample(wav, src, self.target_sr)
        return {"waveform": wav, "label": self.class_to_idx[it.label], "word": it.label,
                "metadata": {"voice_id": it.voice_id, "voice_role": it.voice_role, "unit_id": it.unit_id,
                             "source": it.source, "variation": it.variation}}


class LengthBatchSampler(Sampler[List[int]]):
    """Lotes de duración parecida, para que haya poco relleno: TinyEars normaliza con GroupNorm
    sobre todo el eje temporal, así que el relleno cambia la salida aunque el promedio final lo
    enmascare. En train: se baraja, se ordena por duración dentro de bloques de 50 lotes y se
    barajan los lotes. En val/test: orden por duración, sin azar."""

    def __init__(self, durations: Sequence[float], batch_size: int, shuffle: bool, seed: int = 0, block: int = 50) -> None:
        self.durations = np.asarray(durations, dtype=float)
        self.batch_size, self.shuffle, self.block = batch_size, shuffle, block
        self.seed, self.epoch = seed, 0

    def __iter__(self):
        n = len(self.durations)
        if not self.shuffle:
            order = np.argsort(self.durations, kind="stable")
            yield from (order[i:i + self.batch_size].tolist() for i in range(0, n, self.batch_size))
            return
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        perm = rng.permutation(n)
        chunk = self.batch_size * self.block
        batches = []
        for i in range(0, n, chunk):
            part = perm[i:i + chunk]
            part = part[np.argsort(self.durations[part], kind="stable")]
            batches += [part[j:j + self.batch_size].tolist() for j in range(0, len(part), self.batch_size)]
        for k in rng.permutation(len(batches)):
            yield batches[k]

    def __len__(self) -> int:
        return (len(self.durations) + self.batch_size - 1) // self.batch_size


def judge_collate(batch: List[dict]) -> dict:
    return {"waveforms": [b["waveform"] for b in batch],
            "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
            "words": [b["word"] for b in batch], "metadata": [b["metadata"] for b in batch]}


def index_fingerprint(lang: str, judge: str, root: Path | str = AUDIO_ROOT) -> Dict[str, Optional[str]]:
    """sha256 de cada index.tsv usado, para la procedencia."""
    out = {}
    for kind in JUDGE_KINDS[judge]:
        p = Path(root) / lang / kind / "index.tsv"
        out[kind] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return out


def build_judge_data(lang: str, judge: str, *, batch_size: int = 32, num_workers: int = 4, val_variation: int = 4,
                     include_pool: bool = True, include_mswc: bool = False, seed: int = 0,
                     speed_perturb: Optional[Tuple[float, float]] = None, root: Path | str = AUDIO_ROOT,
                     lexicon_root: Path | str = LEXICON_ROOT,
                     mswc_equated: Optional[dict] = None) -> Tuple[List[str], Dict[str, DataLoader], dict]:
    """Clases, DataLoaders (train/val/test) y un resumen de la partición para la procedencia.
    ``mswc_equated`` ({"speakers", "profile"} de ``equate_mswc``) recorta el MSWC de train para
    igualar idiomas."""
    items = judge_items(lang, judge, root, include_pool=include_pool, include_mswc=include_mswc)
    if mswc_equated is not None:  # semilla fija: misma partición en cada réplica
        if judge == "words":
            items = cap_mswc_train(items, mswc_equated["profile"], seed=0, speakers=mswc_equated["speakers"])
        else:
            items = equate_mswc_phonemes(items, lang, mswc_equated, root)
    splits = split_items(items, val_variation)
    shared = {it.voice_id for it in splits["train"]} & {it.voice_id for it in splits["test"]}
    if shared:
        raise ValueError(f"voces en train y en test a la vez: {sorted(shared)[:5]}")
    if judge == "words":
        # todas las palabras del vocabulario son clases, aunque alguna no tuviera audio
        classes = list(word_labels(lang, lexicon_root))
    else:
        classes = sorted({it.label for it in items})
    missing = sorted({it.label for it in items} - set(classes))
    if missing:
        raise ValueError(f"muestras con etiquetas fuera de las clases: {missing[:10]}")
    for s in SPLITS:
        if not splits[s]:
            raise ValueError(f"la partición '{s}' quedó vacía para {lang}/{judge}")
    loaders = {s: DataLoader(JudgeAudioDataset(splits[s], classes, speed_perturb=speed_perturb if s == "train" else None),
                             batch_sampler=LengthBatchSampler([it.dur_ms for it in splits[s]], batch_size,
                                                              shuffle=(s == "train"), seed=seed),
                             num_workers=num_workers, collate_fn=judge_collate, pin_memory=torch.cuda.is_available(),
                             persistent_workers=num_workers > 0)
               for s in SPLITS}
    # Piper: cada voz; MSWC: cuántos hablantes (son miles). train y test no comparten ninguno (chequeado arriba).
    voices = {}
    for sp in SPLITS:
        vs = {it.voice_id for it in splits[sp]}
        n_mswc = sum(v.startswith(MSWC_PREFIX) for v in vs)
        voices[sp] = sorted(v for v in vs if not v.startswith(MSWC_PREFIX)) + ([f"mswc {sp} ({n_mswc} hablantes)"] if n_mswc else [])
    train_counts = Counter(it.label for it in splits["train"])
    summary = {"lang": lang, "judge": judge, "n_classes": len(classes), "n": {s: len(splits[s]) for s in SPLITS},
               "voices": voices, "val_variation": val_variation, "include_pool": include_pool, "include_mswc": include_mswc,
               "n_mswc": {sp: sum(it.voice_id.startswith(MSWC_PREFIX) for it in splits[sp]) for sp in SPLITS},
               "mswc_equated": mswc_equated is not None,
               "speed_perturb": list(speed_perturb) if speed_perturb else None,
               "n_pool": sum(1 for it in items if "phonemes_pool" in it.path),
               "n_mswc_clips_train": len({it.path for it in splits["train"] if it.voice_id.startswith(MSWC_PREFIX)}),
               "smallest_classes_train": dict(sorted(((c, train_counts.get(c, 0)) for c in classes), key=lambda x: x[1])[:10]),
               "indexes_sha256": index_fingerprint(lang, judge, root)}
    return classes, loaders, summary


def voice_norm_stats(lang: str, n_words: int = 200, root: Path | str = AUDIO_ROOT, seed: int = 0,
                     include_mswc: bool = False) -> Dict[str, list]:
    """{voz: [media, desvío]} del log-mel de ``n_words`` palabras enteras de cada voz (variación v00),
    elegidas al azar con semilla. Usa sólo audio, sin etiquetas: es la normalización por hablante que
    también se puede hacer con una voz nueva. Las voces de test usan sus propias palabras. MSWC va como
    un solo grupo («mswc», ver ``voice_group``), con clips de hablantes de train: normaliza el canal
    (micrófonos de Common Voice), no cada hablante."""
    from models.tiny_ears import TinyEars, voice_log_mel_stats

    items = [it for it in judge_items(lang, "words", root, include_mswc=include_mswc)
             if it.variation == 0 and (not it.voice_id.startswith(MSWC_PREFIX) or it.voice_role == "train")]
    by_voice: Dict[str, List[Item]] = {}
    for it in items:
        by_voice.setdefault(voice_group(it.voice_id), []).append(it)
    mel = TinyEars(1)  # sólo para el mismo MelSpectrogram que usa el juez
    rng = np.random.default_rng(seed)
    out = {}
    for v, its in sorted(by_voice.items()):
        pick = [its[i] for i in rng.choice(len(its), size=min(n_words, len(its)), replace=False)]
        ds = JudgeAudioDataset(pick, sorted({it.label for it in pick}))
        out[v] = list(voice_log_mel_stats(mel, [ds[i]["waveform"] for i in range(len(ds))]))
    return out
