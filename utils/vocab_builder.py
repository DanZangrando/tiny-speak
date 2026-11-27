"""Pool de palabras, vocabulario equiparado, partición y pseudopalabras (fases F1a y F1d).

- ``build_pool``: ~3000 palabras frecuentes por idioma (wordfreq), una sola palabra, minúsculas,
  letras del idioma con tildes, sin dígitos/apóstrofos/guiones, ≥ 2 letras; transcripción con
  espeak-ng normalizada (``utils.ipa``); descarte de homógrafos heterófonos (lista explícita),
  de préstamos (marca de cambio de idioma o fonemas fuera del inventario), de palabras mucho
  más frecuentes en otro idioma, y de formas que no son palabras léxicas distintas
  (``FormFilter``, ver ``FORM_FILTER_CRITERIA``): nombres propios, siglas y abreviaturas,
  números romanos, fragmentos de clíticos, variantes que difieren sólo en tildes y
  homófonos (misma IPA normalizada; se queda la más frecuente). Así ninguna forma —escrita
  ni hablada— se repite dentro del idioma, y en particular entre train y test (PLAN_IPA §5).
  Alineación por EM (``utils.g2p_align``).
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

# ---------------------------------------------------------------------------
# Formas que no son palabras léxicas distintas (FormFilter)
# ---------------------------------------------------------------------------
FORM_FILTER_CRITERIA = {
    "nombre_propio": "Nombres de persona y topónimos frecuentes (lista explícita PROPER_NAMES). Candidatos: "
                     "palabras del pool que /usr/share/dict/american-english sólo trae con mayúscula; se "
                     "quedaron a mano los nombres de persona, lugar y marca, y se sacaron los que en el idioma "
                     "también son nombre común, adjetivo o verbo (es rosa, luz, lima, leo; fr pierre, claire, "
                     "mai, lu) y, en inglés, meses, días, gentilicios y lenguas (se escriben con mayúscula pero "
                     "son léxico común y sus equivalentes en es/fr quedan).",
    "sigla": "Siglas, abreviaturas, fragmentos de clíticos y risas escritas (lista SIGLAS) o palabras que "
             "espeak lee letra por letra (la transcripción es la concatenación de las lecturas de sus letras, "
             "con al menos una leída por su nombre: uk, dna, id).",
    "numero_romano": "Números romanos de i, v y x de ≥ 2 letras (ii, iii, iv, xx), salvo los que son palabra del "
                     "idioma (ROMAN_WORDS: es 'vi'). Los que usan l, c, d, m chocan con palabras (mil, di, dix, "
                     "ci, mix) y no se filtran por regla.",
    "variante_tilde": "Misma grafía sin diacríticos que una palabra más frecuente ya aceptada (asi/así, ca/ça, "
                      "dia/día, llamo/llamó): se queda la más frecuente.",
    "homofono": "Misma IPA normalizada que una palabra más frecuente ya aceptada (hay/ahí, vos/voz, si/ci, "
                "un/uns, llamó/llamo, dos/ii): se queda la más frecuente. Las palabras se examinan en orden "
                "de frecuencia de wordfreq, así la primera es la más frecuente.",
}

PROPER_NAMES = {
    "es": {"argentina", "madrid", "juan", "venezuela", "colombia", "europa", "carlos", "luis", "aires",
           "francisco", "pedro", "barcelona", "york", "antonio", "pablo", "cuba", "santiago", "manuel",
           "miguel", "david", "ecuador", "fernando", "jorge", "uruguay", "valencia", "india", "diego",
           "bolivia", "alberto", "felipe", "michael", "daniel", "castro", "ana", "caracas", "enrique",
           "guatemala", "james", "paul", "rafael", "israel", "washington", "bogotá", "george", "eduardo",
           "australia", "california", "ricardo", "cristina", "alejandro", "lucas", "paraguay", "portugal",
           "rivera", "facebook", "mario", "asia", "san", "méxico", "españa", "chile", "perú", "maría",
           "josé", "jesús", "google", "twitter", "youtube", "instagram", "whatsapp"},
    "fr": {"france", "paris", "jean", "europe", "canada", "louis", "marie", "paul", "michel", "lyon",
           "david", "philippe", "charles", "jacques", "nicolas", "rome", "robert", "claude", "bordeaux",
           "marc", "thomas", "laurent", "michael", "bernard", "toulouse", "seine", "henri", "vincent", "anne",
           "daniel", "denis", "richard", "nantes", "lille", "george", "patrick", "manuel", "san", "olivier",
           "antoine", "christ", "emmanuel", "joseph", "georges", "loire", "berlin", "christian", "simon",
           "strasbourg", "eric", "franco", "madrid", "catherine", "marseille", "londres", "québec", "afrique",
           "allemagne", "espagne", "italie", "chine", "facebook", "google", "twitter", "youtube"},
    "en": {"york", "london", "america", "david", "england", "james", "michael", "washington", "australia",
           "europe", "george", "india", "paul", "california", "jesus", "canada", "san", "africa", "facebook",
           "germany", "texas", "obama", "robert", "thomas", "chicago", "louis", "paris", "chris", "richard",
           "joe", "mary", "charles", "israel", "florida", "mexico", "henry", "angeles", "jones", "johnson",
           "scott", "steve", "ben", "scotland", "boston", "williams", "ireland", "italy", "asia", "korea",
           "taylor", "sam", "alex", "daniel", "iran", "jim", "virginia", "ohio", "kim", "ryan", "spain",
           "brazil", "jackson", "adam", "andrew", "clinton", "kevin", "pakistan", "michigan", "francisco",
           "hong", "manchester", "sydney", "wilson", "carolina", "edward", "hollywood", "joseph", "dan", "jan",
           "jordan", "tim", "stephen", "zealand", "davis", "eric", "kong", "santa", "toronto", "howard",
           "lewis", "sarah", "simon", "brian", "elizabeth", "william", "britain", "russia", "china", "japan",
           "france", "trump", "google", "twitter", "youtube", "john", "peter", "martin", "smith", "tom", "bob",
           "mike", "anna", "maria", "manuel", "christ", "tony", "matt"},
}
# Siglas, abreviaturas, fragmentos de clíticos y risas escritas que wordfreq trae como tokens.
SIGLAS = {
    "es": {"ok", "usa", "eeuu", "ee", "uu", "co", "ed", "tv", "pc", "dj", "ue", "etc", "jaja", "jajaja", "lol",
           "sr", "sra", "srta", "ud", "uds", "dr", "pp", "vs"},
    "fr": {"ok", "usa", "co", "mme", "mlle", "ue", "lol", "etc", "tv", "pc", "dj", "qu", "jusqu", "lorsqu",
           "puisqu", "quelqu", "presqu", "aujourd", "mdr", "ps", "vs"},
    "en": {"ok", "usa", "uk", "dna", "id", "co", "inc", "pre", "ed", "im", "ve", "re", "ll", "ca", "thats",
           "lol", "haha", "tv", "pc", "dj", "etc", "mr", "mrs", "ms", "dr", "st", "vs", "didn", "doesn",
           "isn", "wasn", "couldn", "wouldn", "shouldn", "aren", "weren", "hasn", "haven", "hadn", "ain",
           "dont", "cant", "wont", "youre", "ive", "omg", "ceo", "fbi", "cia", "nba", "nfl", "gps"},
}
ROMAN_WORDS = {"es": {"vi"}, "fr": set(), "en": set()}
_ROMAN_RE = None


def is_roman_ivx(word: str) -> bool:
    """Número romano válido de ≥ 2 letras hecho sólo de i, v, x (1–39)."""
    import re
    global _ROMAN_RE
    if _ROMAN_RE is None:
        _ROMAN_RE = re.compile(r"^x{0,3}(ix|iv|v?i{0,3})$")
    return len(word) >= 2 and set(word) <= set("ivx") and bool(_ROMAN_RE.match(word))


def strip_diacritics(word: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


class FormFilter:
    """Filtro de formas, en orden de frecuencia (la primera aceptada gana).

    ``check(word, phonemes)`` devuelve el motivo de descarte (``nombre_propio``, ``sigla``,
    ``numero_romano``, ``variante_tilde:<palabra>``, ``homofono:<palabra>``) o None; ``accept``
    registra una palabra aceptada. ``letter_reading``: función letra → fonemas (para detectar
    siglas leídas letra por letra); None la desactiva.
    """

    def __init__(self, lang: str, letter_reading=None):
        self.lang = lang
        self.letter_reading = letter_reading
        self.by_ipa: dict = {}
        self.by_bare: dict = {}

    def pre_check(self, word: str) -> str | None:
        """Lo que no necesita transcripción."""
        if word in PROPER_NAMES.get(self.lang, ()):
            return "nombre_propio"
        if word in SIGLAS.get(self.lang, ()):
            return "sigla"
        if is_roman_ivx(word) and word not in ROMAN_WORDS.get(self.lang, ()):
            return "numero_romano"
        return None

    def check(self, word: str, phonemes) -> str | None:
        why = self.pre_check(word)
        if why:
            return why
        if self.letter_reading is not None and len(word) >= 2:
            readings = [self.letter_reading(ch) for ch in word]
            spelled = [p for r in readings for p in r]
            # al menos una letra leída por su nombre (≥ 2 fonemas: k → k a, u → j u); si no, "ay"
            # (a + y → a i) contaría como sigla
            if spelled and list(phonemes) == spelled and any(len(r) >= 2 for r in readings):
                return "sigla"
        bare = strip_diacritics(word)
        if bare in self.by_bare and self.by_bare[bare] != word:
            return f"variante_tilde:{self.by_bare[bare]}"
        key = tuple(phonemes)
        if key in self.by_ipa:
            return f"homofono:{self.by_ipa[key]}"
        return None

    def accept(self, word: str, phonemes) -> None:
        self.by_bare.setdefault(strip_diacritics(word), word)
        self.by_ipa.setdefault(tuple(phonemes), word)


def shared_forms(entries_a, entries_b) -> dict:
    """Formas compartidas entre dos conjuntos de entradas: misma grafía, misma grafía sin
    tildes o misma IPA. Para comprobar que train y test no comparten ninguna."""
    def keys(es):
        return ({e.word for e in es}, {strip_diacritics(e.word) for e in es}, {tuple(e.phonemes) for e in es})
    a, b = keys(entries_a), keys(entries_b)
    return {"spelling": sorted(a[0] & b[0]), "bare_spelling": sorted(a[1] & b[1]),
            "ipa": sorted(" ".join(x) for x in a[2] & b[2])}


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
    letter_cache = {}

    def letter_reading(ch):
        if ch not in letter_cache:
            letter_cache[ch] = ipa.transcribe(ch, lang, voice).phonemes
        return letter_cache[ch]

    forms = FormFilter(lang, letter_reading)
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
        why = forms.pre_check(w)
        if why:
            e.status = why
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
        why = forms.check(w, e.phonemes)
        if why:
            e.status = why
            continue
        forms.accept(w, e.phonemes)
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


MATCH_FEATURES = ("n_letters", "n_phonemes", "zipf")


def _max_abs_smd(selected, match_on=MATCH_FEATURES):
    return max(abs(v) for d in smd_table(selected).values() for k, v in d.items() if k in match_on)


def _cell(e, letter_bins, phon_bins, match_on=MATCH_FEATURES):
    lb = int(np.digitize(e.n_letters, letter_bins)) if "n_letters" in match_on else 0
    pb = int(np.digitize(e.n_phonemes, phon_bins)) if "n_phonemes" in match_on else 0
    return (lb, pb, zipf_band(e.zipf) if "zipf" in match_on else 0)


def select_vocab(pools: dict, n: int = 300, seed: int = 0, smd_max: float = 0.1,
                 letter_bins=(4, 5, 6, 7, 8, 9), phon_bins=(4, 5, 6, 7, 8, 9),
                 min_letters: int = 2, max_letters: int = 12, max_swaps: int = 20000,
                 match_on=MATCH_FEATURES):
    """Elige n palabras por idioma equiparadas en las variables de ``match_on`` (de n_letters,
    n_phonemes, zipf). Las demás no se igualan: el informe las da como covariables.

    Igualar a la vez letras y fonemas iguala también la diferencia letras − fonemas, que es parte
    de la opacidad (dígrafos, letras mudas): deja afuera los dígrafos del francés y del inglés y
    sobrerrepresenta los del español (FONEMAS.md §4). Por eso build_lexicon iguala sólo
    n_phonemes y zipf.

    ``pools[lang]``: entradas válidas (alineadas). Devuelve (seleccionadas por idioma, informe).
    """
    match_on = tuple(match_on)
    assert set(match_on) <= set(MATCH_FEATURES), match_on
    rng = np.random.default_rng(seed)
    langs = list(pools)
    by_cell = {lang: defaultdict(list) for lang in langs}
    for lang in langs:
        for e in pools[lang]:
            if min_letters <= e.n_letters <= max_letters:
                by_cell[lang][_cell(e, letter_bins, phon_bins, match_on)].append(e)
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
    cur = _max_abs_smd(selected, match_on)
    while cur >= smd_max and swaps < max_swaps:
        improved = False
        for lang in langs:
            for _ in range(200):
                k = int(rng.integers(len(selected[lang])))
                e = selected[lang][k]
                c = _cell(e, letter_bins, phon_bins, match_on)
                if not unselected[lang][c]:
                    continue
                j = int(rng.integers(len(unselected[lang][c])))
                cand = unselected[lang][c][j]
                selected[lang][k] = cand
                new = _max_abs_smd(selected, match_on)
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
        "n": n, "seed": seed, "smd_max": smd_max, "match_on": list(match_on),
        "covariates": [k for k in MATCH_FEATURES if k not in match_on], "n_cells_common": len(cells),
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


def lexicon_phoneme_forms(lang: str, voice: str | None = None, n_max: int = 10 ** 7) -> set:
    """Formas fonológicas (IPA normalizada) de TODO el léxico de wordfreq del idioma (~300 mil
    entradas, ~10 s con espeak por ctypes). Se transcriben todas las grafías válidas, aunque la
    palabra se descarte después (préstamo, otro idioma): una pseudopalabra no puede sonar como
    ninguna. Límite: las palabras que no están en wordfreq (raras o flexiones ausentes) no se ven."""
    from wordfreq import top_n_list

    out = set()
    for w in top_n_list(lang, n_max):
        if ipa.is_valid_spelling(w, lang):
            ph = ipa.transcribe(w, lang, voice).phonemes
            if ph:
                out.add(tuple(ph))
    return out


def make_pseudowords(train, pool_entries, lang: str, n: int = 50, seed: int = 0, max_rime_uses: int = 2,
                     target_lengths=None, lexicon_phonemes=None):
    """Genera n pseudopalabras en fonemas a partir de las palabras de train.

    ``pool_entries``: todas las entradas del pool (para excluir formas existentes, fonológicas y
    ortográficas). ``lexicon_phonemes``: formas fonológicas de todo el léxico de wordfreq
    (``lexicon_phoneme_forms``), también excluidas. ``target_lengths``: lista de n_fonemas a
    imitar (por defecto, la de train). La grafía se excluye si está en wordfreq.
    """
    from wordfreq import zipf_frequency

    rng = np.random.default_rng(seed)
    existing_ph = {tuple(e.phonemes) for e in pool_entries if e.phonemes} | set(lexicon_phonemes or ())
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
            # ±2 fonemas; si a los 250 mil intentos sigue faltando (p. ej. largo 1: con el léxico
            # entero de wordfreq excluido, todo fonema suelto es palabra), ±4
            if abs(L - len(ph)) > (2 if tries <= 250000 else 4):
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
           "FormFilter", "FORM_FILTER_CRITERIA", "PROPER_NAMES", "SIGLAS", "shared_forms", "strip_diacritics",
           "lexicon_phoneme_forms", "is_roman_ivx",
           "onset_rime", "p2g_table", "spell_from_phonemes", "grapheme_units", "HETEROPHONIC_HOMOGRAPHS",
           "EPS", "chunk_str", "phoneme_counts", "align_row"]


# ---------------------------------------------------------------------------
# Refuerzo de clases chicas para el juez de fonemas
# ---------------------------------------------------------------------------


def select_pool_extra(vocab_rows, pool_rows, min_tokens: int = 20) -> dict:
    """Palabras del pool (fuera del vocabulario) para que cada fonema del vocabulario llegue a
    ``min_tokens`` apariciones en palabras de entrenamiento. Sólo para el juez de fonemas: el
    lector no las ve, así que la partición del vocabulario no cambia.

    ``vocab_rows``: filas de vocab.tsv (word, phonemes, split). ``pool_rows``: filas de pool.tsv
    (word, phonemes, zipf, status, in_vocab). Greedy por frecuencia (Zipf descendente): se toma una
    palabra si tiene algún fonema que todavía no llega. Devuelve {words: [(fila, fonemas_objetivo)],
    before, added, after, short (los que no llegan ni con todo el pool)}.
    """
    train = Counter(p for r in vocab_rows if r["split"] == "train" for p in r["phonemes"].split())
    in_vocab = {p for r in vocab_rows for p in r["phonemes"].split()}
    need = {p: min_tokens - train.get(p, 0) for p in in_vocab if train.get(p, 0) < min_tokens}
    before = {p: train.get(p, 0) for p in need}
    taken_forms = {r["word"] for r in vocab_rows} | {r["phonemes"] for r in vocab_rows}
    cands = [r for r in pool_rows if r.get("status") == "ok" and str(r.get("in_vocab", "0")) in ("0", "")
             and r["word"] not in taken_forms and r["phonemes"] not in taken_forms]
    cands.sort(key=lambda r: (-float(r["zipf"]), r["word"]))
    added: Counter = Counter()
    words = []
    for r in cands:
        if all(v <= 0 for v in need.values()):
            break
        units = r["phonemes"].split()
        targets = sorted({p for p in units if need.get(p, 0) > 0})
        if not targets:
            continue
        for p in units:
            if p in need:
                need[p] -= 1
                added[p] += 1
        words.append((r, targets))
    return {"words": words, "before": before, "added": dict(added),
            "after": {p: before[p] + added.get(p, 0) for p in before},
            "short": sorted(p for p, v in need.items() if v > 0)}
