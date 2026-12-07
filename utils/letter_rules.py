"""Reglas por letra: el sonido que TinyEyes aprende a imaginar para cada letra suelta (paso 2).

La regla de una letra sale de las alineaciones letra → trozo de fonemas de las palabras de train:
- si la letra no suena (trozo ε) en más de ``eps_threshold`` de sus apariciones, su regla es el
  silencio (lista vacía);
- si no, su regla es el trozo no vacío más frecuente (``x`` → ``k s`` da dos imágenes seguidas).
  Empates: el trozo de menor orden lexicográfico, para que sea determinista.
- Una letra del inventario que no aparece en train toma la regla de la misma letra sin diacrítico
  (``ú`` → ``u``); si tampoco existe, la de las palabras del pool que no son del vocabulario
  (``fallback_alignments``); si tampoco, queda sin regla (``source = "sin_regla"``) y se informa.

Con las reglas se calcula, por palabra:
- la lectura por regla (lo que TinyReader recibe en la condición de lectura);
- la distancia de reparación: distancia de edición fonémica entre lectura por regla y pronunciación
  real (predictor por palabra de la hipótesis, paper §6.1);
- las colisiones: palabras del vocabulario con la misma lectura por regla. Ninguna red puede
  distinguirlas; la fracción de palabras sin colisión es el techo de recuperabilidad.

Decisiones del 2026-12-04 (paper/paper.html §3.2): umbral de muda 0,5, letras sin datos → letra base.
"""
from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict

from utils.g2p_align import EPS, chunk_str

SILENCE: tuple = ()


def base_letter(ch: str) -> str:
    """Letra sin diacrítico (``ú`` → ``u``, ``ç`` → ``c``); ``œ`` queda igual."""
    d = unicodedata.normalize("NFD", ch)
    b = "".join(c for c in d if unicodedata.category(c) != "Mn")
    return b if len(b) == 1 else ch


def letter_counts(alignments) -> dict[str, Counter]:
    """{letra: Counter(trozo como cadena)} sobre alineaciones de nivel letra."""
    table: dict[str, Counter] = defaultdict(Counter)
    for al in alignments:
        for g, p in al:
            if len(g) != 1:
                raise ValueError(f"se esperaban alineaciones de una letra por trozo, llegó {g!r}")
            table[g][chunk_str(p)] += 1
    return dict(table)


def fit_rules(train_alignments, letters, eps_threshold: float = 0.5, fallback_alignments=None) -> dict:
    """{letra: {"phonemes": [...], "p": prob. de la regla, "p_silence", "n", "counts", "source"}}."""
    if not 0 < eps_threshold < 1:
        raise ValueError("eps_threshold debe estar entre 0 y 1")
    rules = {g: _rule(c, eps_threshold, "train") for g, c in letter_counts(train_alignments).items()}
    fallback = letter_counts(fallback_alignments) if fallback_alignments else {}
    for g in letters:
        if g in rules:
            continue
        b = base_letter(g)
        if b in rules and rules[b]["source"] == "train":
            rules[g] = {**{k: rules[b][k] for k in ("phonemes", "p", "p_silence")}, "n": 0, "counts": {},
                        "source": f"letra_base:{b}"}
        elif g in fallback:
            rules[g] = _rule(fallback[g], eps_threshold, "pool")
        else:
            rules[g] = {"phonemes": None, "p": None, "p_silence": None, "n": 0, "counts": {}, "source": "sin_regla"}
    return rules


def _rule(c: Counter, eps_threshold: float, source: str) -> dict:
    n = sum(c.values())
    p_eps = c.get(EPS, 0) / n
    if p_eps > eps_threshold:
        chunk, p = EPS, p_eps
    else:
        sounding = sorted(((k, v) for k, v in c.items() if k != EPS), key=lambda kv: (-kv[1], kv[0]))
        chunk, p = sounding[0][0], sounding[0][1] / n
    return {"phonemes": [] if chunk == EPS else chunk.split("+"), "p": round(p, 4),
            "p_silence": round(p_eps, 4), "n": n, "counts": dict(c.most_common()), "source": source}


def read_by_rule(word: str, rules: dict) -> list[list[str]]:
    """Por letra, la lista de fonemas de su regla ([] = silencio). Falla si una letra no tiene regla."""
    out = []
    for ch in word:
        r = rules.get(ch)
        if r is None or r["phonemes"] is None:
            raise KeyError(f"la letra {ch!r} de {word!r} no tiene regla")
        out.append(list(r["phonemes"]))
    return out


def flatten(per_letter) -> list[str]:
    return [p for chunk in per_letter for p in chunk]


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


def word_table(entries, rules) -> list[dict]:
    """entries: [(word_id, word, phonemes(list), split)] → filas con lectura por regla, distancia y colisiones."""
    rows = []
    for wid, w, ph, split in entries:
        rr = flatten(read_by_rule(w, rules))
        rows.append({"word_id": wid, "word": w, "split": split, "phonemes": list(ph), "rule_reading": rr,
                     "repair_distance": edit_distance(rr, ph),
                     "repair_normalized": round(edit_distance(rr, ph) / max(1, len(ph)), 4)})
    by_reading = defaultdict(list)
    for r in rows:
        by_reading[" ".join(r["rule_reading"])].append(r["word_id"])
    for r in rows:
        r["collides_with"] = [x for x in by_reading[" ".join(r["rule_reading"])] if x != r["word_id"]]
    split_of = {r["word_id"]: r["split"] for r in rows}
    for r in rows:
        r["collides_within_split"] = [x for x in r["collides_with"] if split_of[x] == r["split"]]
    return rows


def summarize(rows) -> dict:
    """Por partición: distancia media, % de palabras exactas por regla y techo de recuperabilidad."""
    out = {}
    for split in sorted({r["split"] for r in rows}) + ["all"]:
        rs = [r for r in rows if split == "all" or r["split"] == split]
        if not rs:
            continue
        n = len(rs)
        out[split] = {
            "n_words": n,
            "mean_repair_distance": round(sum(r["repair_distance"] for r in rs) / n, 4),
            "mean_repair_normalized": round(sum(r["repair_normalized"] for r in rs) / n, 4),
            "pct_exact_by_rule": round(100 * sum(r["repair_distance"] == 0 for r in rs) / n, 2),
            "n_colliding": sum(bool(r["collides_with"]) for r in rs),
            "recoverability_ceiling": round(1 - sum(bool(r["collides_with"]) for r in rs) / n, 4),
            "recoverability_within_split": round(1 - sum(bool(r["collides_within_split"]) for r in rs) / n, 4),
        }
    return out


# ---------------------------------------------------------------------------
# Reglas con contexto (condición contexto, paper §3.4 y §6.3: tamaño de grano)
# ---------------------------------------------------------------------------
BOUNDARY = "#"


def context_keys(word: str) -> list[str]:
    """Clave «anterior|letra|siguiente» de cada letra (``#`` en los bordes de la palabra)."""
    return [f"{word[i - 1] if i else BOUNDARY}|{word[i]}|{word[i + 1] if i + 1 < len(word) else BOUNDARY}"
            for i in range(len(word))]


def fit_context_rules(train_alignments, eps_threshold: float = 0.5) -> dict:
    """{«anterior|letra|siguiente»: regla} con el mismo criterio que ``fit_rules`` (muda si calla en
    más de ``eps_threshold``; si no, el trozo más frecuente), sobre las palabras de train."""
    table: dict[str, Counter] = defaultdict(Counter)
    for al in train_alignments:
        word = "".join(g for g, _ in al)
        for key, (_, p) in zip(context_keys(word), al):
            table[key][chunk_str(p)] += 1
    return {k: _rule(c, eps_threshold, "train") for k, c in table.items()}


def read_by_context_rule(word: str, ctx_rules: dict, rules: dict) -> tuple[list[list[str]], int]:
    """Por letra, la regla de su contexto ±1; si ese contexto no apareció en train, la regla de la
    letra sola. Devuelve (fonemas por letra, cuántas letras usaron la regla sin contexto)."""
    out, fallback = [], 0
    for key, ch in zip(context_keys(word), word):
        r = ctx_rules.get(key)
        if r is None:
            fallback += 1
            r = rules.get(ch)
            if r is None or r["phonemes"] is None:
                raise KeyError(f"la letra {ch!r} de {word!r} no tiene regla")
        out.append(list(r["phonemes"]))
    return out, fallback


def add_context(rows, ctx_rules: dict, rules: dict) -> None:
    """Agrega a cada fila de ``word_table`` la lectura con contexto y su distancia de reparación."""
    for r in rows:
        per, fb = read_by_context_rule(r["word"], ctx_rules, rules)
        rr = flatten(per)
        r["context_reading"] = rr
        r["context_repair_distance"] = edit_distance(rr, r["phonemes"])
        r["context_fallback_letters"] = fb


def summarize_context(rows) -> dict:
    out = {}
    for split in sorted({r["split"] for r in rows}) + ["all"]:
        rs = [r for r in rows if split == "all" or r["split"] == split]
        n, letters = len(rs), sum(len(r["word"]) for r in rs)
        out[split] = {"mean_repair_distance": round(sum(r["context_repair_distance"] for r in rs) / n, 4),
                      "pct_exact_by_rule": round(100 * sum(r["context_repair_distance"] == 0 for r in rs) / n, 2),
                      "pct_letters_without_context": round(100 * sum(r["context_fallback_letters"] for r in rs) / letters, 2)}
    return out
