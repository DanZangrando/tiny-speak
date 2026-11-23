"""Pool de palabras, vocabulario equiparado, partición y pseudopalabras (fases F1a y F1d).

- ``build_pool``: ~3000 palabras frecuentes por idioma (wordfreq), una sola palabra, minúsculas,
  letras del idioma con tildes, sin dígitos/apóstrofos/guiones, ≥ 2 letras; transcripción con
  espeak-ng normalizada (``utils.ipa``); descarte de homógrafos heterófonos (lista explícita),
  de préstamos (marca de cambio de idioma o fonemas fuera del inventario) y de palabras mucho
  más frecuentes en otro idioma; alineación por EM (``utils.g2p_align``).
- ``select_vocab``: N palabras por idioma (300) con muestreo estratificado
  n_letras × n_fonemas × banda Zipf sobre las celdas que tienen los tres idiomas, y después
  intercambios dentro de cada celda hasta SMD < smd_max entre todos los pares de idiomas.
- ``split_words``: partición POR PALABRAS 200/50/50 con semilla, en bloques ordenados por
  (n_letras, Zipf) para que las tres particiones tengan la misma distribución.
- ``make_pseudowords``: pseudopalabras EN FONEMAS por recombinación onset–rima del léxico de
  train, ausentes del pool y de wordfreq; su grafía sale de la correspondencia fonema→grafema
  más frecuente en train y queda marcada como derivada.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from utils import ipa
from utils.g2p_align import EPS, align, alignment_str, chunk_str, letter_targets

# Homógrafos heterófonos frecuentes (una grafía, dos pronunciaciones según la palabra).
# espeak da una sola pronunciación, así que la opacidad no los vería: se descartan.
HETEROPHONIC_HOMOGRAPHS = {
    "es": set(),  # no se conocen casos frecuentes en el español escrito con tildes
    "fr": {"fils", "est", "plus", "os", "tous", "as", "couvent", "président", "négligent", "violent",
           "content", "parent", "parents", "résident", "convient", "affluent", "différent", "expédient",
           "sens", "fait", "but", "six", "dix", "huit", "vis", "lis", "fier", "portions", "relations",
           "émergent", "résidents", "pressent"},
    "en": {"read", "lead", "live", "lives", "wind", "winds", "close", "closes", "tear", "tears", "bow",
           "row", "wound", "minute", "object", "present", "record", "use", "uses", "used", "does",
           "bass", "desert", "content", "produce", "refuse", "project", "permit", "contract", "conduct",
           "invalid", "excuse", "separate", "estimate", "moderate", "deliberate", "alternate",
           "graduate", "polish", "sow", "sewer", "digest", "address", "conflict", "convict",
           "increase", "decrease", "export", "import", "subject", "rebel", "perfect", "entrance",
           "console", "august", "house", "abuse", "advocate", "approximate", "associate", "attribute",
           "combat", "compound", "contest", "contrast", "converse", "discount", "dove", "insert",
           "insult", "intimate", "progress", "protest", "refund", "reject", "resume", "segment",
           "suspect", "survey", "transfer", "transport", "upset", "buffet", "axes", "bases", "number",
           "learned", "blessed", "aged", "crooked", "putting", "tower", "wicked"},
}

# Bandas Zipf para estratificar
ZIPF_BANDS = (0.0, 4.0, 5.0, 6.0, 99.0)


@dataclass
class Entry:
    word: str
    lang: str
    zipf: float
    raw: str = ""
    phonemes: list = field(default_factory=list)
    status: str = "ok"
    alignment: list | None = None

    @property
    def n_letters(self):
        return len(self.word)

    @property
    def n_phonemes(self):
        return len(self.phonemes)

    @property
    def ipa(self):
        return " ".join(self.phonemes)


def zipf_band(z: float) -> int:
    for k in range(len(ZIPF_BANDS) - 1):
        if ZIPF_BANDS[k] <= z < ZIPF_BANDS[k + 1]:
            return k
    return len(ZIPF_BANDS) - 2


def build_pool(lang: str, n_pool: int = 3000, voice: str | None = None, max_candidates: int = 20000,
               other_lang_margin: float = 1.0, langs=ipa.LANGS, align_params: dict | None = None):
    """Devuelve (entradas_examinadas, resultado_alineación). Las válidas tienen status 'ok'."""
    from wordfreq import top_n_list, zipf_frequency

    entries, n_ok = [], 0
    others = [o for o in langs if o != lang]
    for w in top_n_list(lang, max_candidates):
        if n_ok >= n_pool:
            break
        if not ipa.is_valid_spelling(w, lang):
            continue
        z = zipf_frequency(w, lang)
        e = Entry(word=w, lang=lang, zipf=z)
        entries.append(e)
        if w in HETEROPHONIC_HOMOGRAPHS.get(lang, ()):
            e.status = "homografo_heterofono"
            continue
        z_other = max(zipf_frequency(w, o) for o in others)
        if z_other - z > other_lang_margin:
            e.status = "otro_idioma"
            continue
        t = ipa.transcribe(w, lang, voice)
        e.raw, e.phonemes = t.raw, t.phonemes
        if t.discard:
            e.status = t.discard
            continue
        if e.n_phonemes > 2 * e.n_letters:
            e.status = "sin_alineacion_posible"  # abreviaturas leídas por extenso (etc, iii)
            continue
        n_ok += 1
    ok = [e for e in entries if e.status == "ok"]
    res = align([e.word for e in ok], [e.phonemes for e in ok], **(align_params or {}))
    for e, a in zip(ok, res.alignments):
        e.alignment = a
        if a is None:
            e.status = "sin_alineacion"
    return entries, res


# ---------------------------------------------------------------------------
# Selección equiparada
# ---------------------------------------------------------------------------
def smd(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return 0.0 if s == 0 else float((a.mean() - b.mean()) / s)


def _features(entries):
    return {
        "n_letters": [e.n_letters for e in entries],
        "n_phonemes": [e.n_phonemes for e in entries],
        "zipf": [e.zipf for e in entries],
    }


def smd_table(selected: dict) -> dict:
    langs = list(selected)
    out = {}
    for i, a in enumerate(langs):
        for b in langs[i + 1:]:
            fa, fb = _features(selected[a]), _features(selected[b])
            out[f"{a}-{b}"] = {k: smd(fa[k], fb[k]) for k in fa}
    return out


def _max_abs_smd(selected):
    return max(abs(v) for d in smd_table(selected).values() for v in d.values())


def _cell(e, letter_bins, phon_bins):
    lb = int(np.digitize(e.n_letters, letter_bins))
    pb = int(np.digitize(e.n_phonemes, phon_bins))
    return (lb, pb, zipf_band(e.zipf))


def select_vocab(pools: dict, n: int = 300, seed: int = 0, smd_max: float = 0.1,
                 letter_bins=(4, 5, 6, 7, 8, 9), phon_bins=(4, 5, 6, 7, 8, 9),
                 min_letters: int = 2, max_letters: int = 12, max_swaps: int = 20000):
    """Elige n palabras por idioma equiparadas en n_letras, n_fonemas y Zipf.

    ``pools[lang]``: entradas válidas (alineadas). Devuelve (seleccionadas por idioma, informe).
    """
    rng = np.random.default_rng(seed)
    langs = list(pools)
    by_cell = {lang: defaultdict(list) for lang in langs}
    for lang in langs:
        for e in pools[lang]:
            if min_letters <= e.n_letters <= max_letters:
                by_cell[lang][_cell(e, letter_bins, phon_bins)].append(e)
    cells = sorted(set.intersection(*[set(by_cell[l]) for l in langs]))
    cap = {c: min(len(by_cell[l][c]) for l in langs) for c in cells}
    total = sum(cap.values())
    if total < n:
        raise ValueError(f"sólo hay {total} palabras en celdas comunes a los tres idiomas (pedidas {n})")
    # asignación proporcional a la capacidad común (restos mayores)
    raw = {c: n * cap[c] / total for c in cells}
    alloc = {c: min(cap[c], int(np.floor(raw[c]))) for c in cells}
    rest = n - sum(alloc.values())
    for c in sorted(cells, key=lambda c: -(raw[c] - np.floor(raw[c]))):
        if rest == 0:
            break
        if alloc[c] < cap[c]:
            alloc[c] += 1
            rest -= 1
    selected, unselected = {}, {}
    for lang in langs:
        sel, uns = [], {}
        for c in cells:
            items = list(by_cell[lang][c])
            idx = rng.permutation(len(items))
            sel.extend(items[i] for i in idx[:alloc[c]])
            uns[c] = [items[i] for i in idx[alloc[c]:]]
        selected[lang], unselected[lang] = sel, uns
    # intercambios dentro de la celda hasta que todos los |SMD| < smd_max
    swaps = 0
    cur = _max_abs_smd(selected)
    while cur >= smd_max and swaps < max_swaps:
        improved = False
        for lang in langs:
            for _ in range(200):
                k = int(rng.integers(len(selected[lang])))
                e = selected[lang][k]
                c = _cell(e, letter_bins, phon_bins)
                if not unselected[lang][c]:
                    continue
                j = int(rng.integers(len(unselected[lang][c])))
                cand = unselected[lang][c][j]
                selected[lang][k] = cand
                new = _max_abs_smd(selected)
                swaps += 1
                if new < cur:
                    unselected[lang][c][j] = e
                    cur = new
                    improved = True
                else:
                    selected[lang][k] = e
                if cur < smd_max:
                    break
            if cur < smd_max:
                break
        if not improved:
            break
    report = {
        "n": n, "seed": seed, "smd_max": smd_max, "n_cells_common": len(cells),
        "capacity_common": total, "swaps_tried": swaps, "max_abs_smd": cur,
        "smd": smd_table(selected), "smd_ok": cur < smd_max,
        "letter_bins": list(letter_bins), "phon_bins": list(phon_bins), "zipf_bands": list(ZIPF_BANDS),
        "means": {lang: {k: float(np.mean(v)) for k, v in _features(selected[lang]).items()} for lang in langs},
    }
    for lang in langs:
        selected[lang] = sorted(selected[lang], key=lambda e: (-e.zipf, e.word))
    return selected, report


def split_words(entries, sizes=(200, 50, 50), seed: int = 0, block: int = 6) -> dict:
    """Partición por palabras. Ordena por (n_letras, Zipf), parte en bloques y reparte al azar
    dentro de cada bloque en proporción train:val:test. Devuelve {palabra: split}."""
    n_tr, n_va, n_te = sizes
    assert n_tr + n_va + n_te == len(entries), "los tamaños tienen que sumar el número de palabras"
    rng = np.random.default_rng(seed)
    order = sorted(entries, key=lambda e: (e.n_letters, e.zipf, e.word))
    labels_block = []
    # bloques de tamaño `block` con la proporción exacta cuando divide; el resto al azar
    g = np.gcd.reduce([n_tr, n_va, n_te])
    unit = [n_tr // g, n_va // g, n_te // g]
    bsize = sum(unit)
    for start in range(0, len(order), bsize):
        lab = ["train"] * unit[0] + ["val"] * unit[1] + ["test"] * unit[2]
        lab = lab[:len(order) - start]
        labels_block.extend(rng.permutation(lab).tolist())
    out = {e.word: s for e, s in zip(order, labels_block)}
    counts = Counter(out.values())
    assert counts == Counter({"train": n_tr, "val": n_va, "test": n_te}), counts
    return out


# ---------------------------------------------------------------------------
# Pseudopalabras
# ---------------------------------------------------------------------------
GLIDES = {"j", "w", "ɥ"}


def onset_rime(phonemes):
    """Onset = consonantes antes del núcleo; rima = el resto. Las semivocales (j, w, ɥ) van con
    la rima (diptongo: pueblo = p + w e b l o), para no crear onsets raros como x w."""
    for i, p in enumerate(phonemes):
        if p[0] in ipa.IPA_VOWELS or p in GLIDES:
            return tuple(phonemes[:i]), tuple(phonemes[i:])
    return None


def _is_vowel_chunk(p) -> bool:
    return any(x[0] in ipa.IPA_VOWELS for x in p)


def grapheme_units(alignment):
    """Agrupa las letras mudas (ε) con una letra vecina para formar grafemas (th, er, on, ll...).

    Regla: una letra muda se une al vecino no mudo (anterior o siguiente) cuyo fonema es de su
    misma clase (letra vocal → fonema vocálico, letra consonante → fonema consonántico); si los
    dos o ninguno coinciden, al anterior; al comienzo de palabra, al siguiente. Así t:θ h:ε → th,
    e:ε r:ɚ → er, o:ɔ̃ n:ε → on, k:ε n:n → kn. Devuelve [(grafema, trozo_fonemas)].
    """
    n = len(alignment)
    core = [i for i, (_, p) in enumerate(alignment) if p]
    if not core:
        return []
    attach = {}
    for i, (g, p) in enumerate(alignment):
        if p:
            continue
        prev = max((k for k in core if k < i), default=None)
        nxt = min((k for k in core if k > i), default=None)
        is_v = g in ipa.VOWEL_LETTERS
        match_prev = prev is not None and _is_vowel_chunk(alignment[prev][1]) == is_v
        match_next = nxt is not None and _is_vowel_chunk(alignment[nxt][1]) == is_v
        if prev is None:
            attach[i] = nxt
        elif nxt is None or match_prev or not match_next:
            attach[i] = prev
        else:
            attach[i] = nxt
    units = []
    for k in core:
        letters = "".join(alignment[i][0] for i in range(n) if i == k or attach.get(i) == k)
        units.append((letters, alignment[k][1]))
    return units


def p2g_table(alignments) -> dict:
    """Trozo de fonemas → Counter(grafema), desde las alineaciones de train."""
    t = defaultdict(Counter)
    for al in alignments:
        for g, p in grapheme_units(al):
            t[p][g] += 1
    return t


def spell_from_phonemes(phonemes, p2g) -> str | None:
    """Grafía por la correspondencia más frecuente; prefiere un fonema por trozo."""
    out, i = [], 0
    while i < len(phonemes):
        one = (phonemes[i],)
        two = tuple(phonemes[i:i + 2]) if i + 1 < len(phonemes) else None
        if one in p2g:
            out.append(p2g[one].most_common(1)[0][0])
            i += 1
        elif two and two in p2g:
            out.append(p2g[two].most_common(1)[0][0])
            i += 2
        else:
            return None
    return "".join(out)


def context_rules(alignments) -> dict:
    """Trozo más frecuente por letra con ±1 letra de contexto (y sin contexto como respaldo)."""
    from utils.opacity import build_table
    t1 = {k: c.most_common(1)[0][0] for k, c in build_table(alignments, context=1).items()}
    t0 = {k: c.most_common(1)[0][0] for k, c in build_table(alignments, context=0).items()}
    return {"ctx1": t1, "ctx0": t0}


def read_with_context(spelling: str, rules: dict) -> list:
    """Lee una grafía con las reglas de ``context_rules`` (lo que haría un speller S1 ideal)."""
    padded = "#" + spelling + "#"
    out = []
    for i, g in enumerate(spelling):
        key = f"{padded[i]}_{g}_{padded[i + 2]}"
        ch = rules["ctx1"].get(key, rules["ctx0"].get(g, "?"))
        if ch != EPS:
            out.extend(ch.split("+"))
    return out


def make_pseudowords(train, pool_entries, lang: str, n: int = 50, seed: int = 0, max_rime_uses: int = 2,
                     target_lengths=None):
    """Genera n pseudopalabras en fonemas a partir de las palabras de train.

    ``pool_entries``: todas las entradas del pool (para excluir formas existentes, fonológicas y
    ortográficas). ``target_lengths``: lista de n_fonemas a imitar (por defecto, la de train).
    """
    from wordfreq import zipf_frequency

    rng = np.random.default_rng(seed)
    existing_ph = {tuple(e.phonemes) for e in pool_entries if e.phonemes}
    existing_sp = {e.word for e in pool_entries}
    p2g = p2g_table([e.alignment for e in train])
    ctx_table = context_rules([e.alignment for e in train])
    parts = [onset_rime(e.phonemes) for e in train]
    onsets = sorted({p[0] for p in parts if p})
    rimes = sorted({p[1] for p in parts if p})
    target_lengths = list(target_lengths or [e.n_phonemes for e in train])
    quota = Counter(int(x) for x in rng.choice(target_lengths, size=n, replace=True))
    out, used_rime, seen = [], Counter(), set()
    tries = 0
    lo, hi = min(target_lengths), max(target_lengths)
    relaxed = False
    while sum(quota.values()) > 0 and tries < 400000:
        tries += 1
        if not relaxed and tries > 100000:
            # largos imposibles de cubrir (casi toda cadena de 2-3 letras está en wordfreq): se
            # completa con un largo a ≤ 2 fonemas del pedido; el informe compara las distribuciones
            relaxed = True
        o = onsets[int(rng.integers(len(onsets)))]
        r = rimes[int(rng.integers(len(rimes)))]
        ph = o + r
        L = len(ph)
        if relaxed and quota.get(L, 0) <= 0 and lo <= L <= hi:
            pend = [k for k, v in quota.items() if v > 0]
            L = min(pend, key=lambda k: abs(k - len(ph)))
            if abs(L - len(ph)) > 2:
                continue
        if quota.get(L, 0) <= 0 or ph in existing_ph or ph in seen or used_rime[r] >= max_rime_uses:
            continue
        sp = spell_from_phonemes(list(ph), p2g)
        if not sp or sp in existing_sp or zipf_frequency(sp, lang) > 0 or not ipa.is_valid_spelling(sp, lang):
            continue
        seen.add(ph)
        used_rime[r] += 1
        quota[L] -= 1
        out.append({"spelling": sp, "phonemes": list(ph), "onset": list(o), "rime": list(r),
                    "spelling_source": "derivada_correspondencia_mas_frecuente",
                    "rule_consistent": read_with_context(sp, ctx_table) == list(ph)})
    if len(out) < n:
        raise RuntimeError(f"{lang}: sólo se generaron {len(out)} pseudopalabras de {n}; faltan por largo {dict(+quota)}")
    rng.shuffle(out)
    return out


def phoneme_counts(entries) -> Counter:
    c = Counter()
    for e in entries:
        c.update(e.phonemes)
    return c


def align_row(e) -> dict:
    return {"word": e.word, "phonemes": e.ipa, "letter_targets": " ".join(letter_targets(e.alignment)),
            "alignment": alignment_str(e.alignment)}


__all__ = ["Entry", "build_pool", "select_vocab", "split_words", "make_pseudowords", "smd", "smd_table",
           "onset_rime", "p2g_table", "spell_from_phonemes", "grapheme_units", "HETEROPHONIC_HOMOGRAPHS",
           "EPS", "chunk_str", "phoneme_counts", "align_row"]
