"""Fase F1 (lado texto): pool, IPA, alineación, vocabulario equiparado, pseudopalabras y opacidad.

Uso:
    .venv/bin/python scripts/build_lexicon.py            # es, fr, en con los valores del plan
    .venv/bin/python scripts/build_lexicon.py --B 200    # bootstrap corto para probar
    .venv/bin/python scripts/build_lexicon.py --write-preregistro   # además reescribe PREREGISTRO.md

PREREGISTRO.md sólo se escribe con --write-preregistro, y el script se niega si el archivo
está commiteado y el texto nuevo difiere del commiteado (salvo --force): el pre-registro que
vale es el commiteado antes de la primera corrida de F3.

Escribe:
    data/lexicon/<lang>/{pool,vocab,align,pseudowords}.tsv, units.json
    data/fonemas/phonemes_ipa.json
    experiments/opacity/{opacity,validation,vocab_selection}.json, gold_template_<lang>.tsv
    PREREGISTRO.md (sólo con --write-preregistro)
Requiere wordfreq y los TSV de WikiPron en data/reference/wikipron/ (validación).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import ipa  # noqa: E402
from utils.g2p_align import alignment_str, letter_targets  # noqa: E402
from utils.opacity import build_table, conditional_entropy, edit_distance, measure, rule_distance  # noqa: E402
from utils.piper_synth import plan_stress  # noqa: E402
from utils.vocab_builder import (FORM_FILTER_CRITERIA, build_pool, lexicon_phoneme_forms,  # noqa: E402
                                 make_pseudowords, phoneme_counts, select_vocab, shared_forms, split_words)

VERSION = "1.1.0"
WIKIPRON = {"es": "spa_latn_la_broad_filtered.tsv", "fr": "fra_latn_broad_filtered.tsv",
            "en": "eng_latn_us_broad_filtered.tsv"}
# Origen de los TSV de WikiPron: los tres coinciden byte a byte (sha256) con los de este commit
# del repositorio (verificado bajándolos de raw.githubusercontent.com el 2026-11-23).
WIKIPRON_SOURCE = {
    "repo": "https://github.com/CUNY-CL/wikipron",
    "commit": "d282e848a211ea31cfd730f0ced8bc8cdab9e83d",
    "commit_date": "2026-07-23",
    "url_template": "https://raw.githubusercontent.com/CUNY-CL/wikipron/{commit}/data/scrape/tsv/{file}",
    "verificacion": "sha256 de los archivos locales = sha256 de los del commit",
}

# Mapeo WikiPron → convenciones de utils.ipa (para comparar, no se usa en el léxico)
WIKIPRON_MAP = {
    "common": {"strip": ["͡", "‿", "ˈ", "ˌ", "."], "unit": {"g": "ɡ"}},
    "es": {"strip": ["ː"], "unit": {"β": "b", "ð": "d", "ɣ": "ɡ", "ŋ": "n", "w̝": "w", "ʎ": "ʝ", "ɟʝ": "ʝ"},
           "seq": {}},
    "fr": {"strip": ["ː"], "unit": {"r": "ʁ"}, "seq": {}},
    "en": {"strip": ["ː"], "unit": {"ɜ": "ɝ", "l̩": "ə l", "n̩": "ə n", "m̩": "ə m", "ʍ": "w", "ɫ": "l",
                                    "ɒ": "ɑ", "ɾ": "t", "e": "eɪ", "o": "oʊ", "ɪ̯": "", "ʊ̯": "",
                                    "ɝ˞": "ɝ"},
           # las secuencias se aplican ANTES que las unidades (si no, e ɪ → eɪ ɪ)
           "seq": {("a", "ɪ̯"): ("aɪ",), ("a", "ɪ"): ("aɪ",), ("e", "ɪ̯"): ("eɪ",), ("e", "ɪ"): ("eɪ",),
                   ("o", "ʊ̯"): ("oʊ",), ("o", "ʊ"): ("oʊ",), ("a", "ʊ̯"): ("aʊ",), ("a", "ʊ"): ("aʊ",),
                   ("ɔ", "ɪ̯"): ("ɔɪ",), ("ɔ", "ɪ"): ("ɔɪ",), ("ə", "ʊ"): ("oʊ",), ("d", "ʒ"): ("dʒ",),
                   ("t", "ʃ"): ("tʃ",)}},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:
        return "desconocido"


def provenance(params: dict) -> dict:
    import wordfreq
    code = ["utils/ipa.py", "utils/g2p_align.py", "utils/opacity.py", "utils/vocab_builder.py",
            "scripts/build_lexicon.py"]
    wp = {k: sha256(ROOT / "data/reference/wikipron" / v) for k, v in WIKIPRON.items()
          if (ROOT / "data/reference/wikipron" / v).exists()}
    inputs = {"wordfreq": wordfreq.__version__ if hasattr(wordfreq, "__version__") else _pkg_version("wordfreq"),
              "espeak_ng": ipa.espeak_version(), "wikipron_sha256": wp, "wikipron_source": wikipron_source(),
              "code_sha256": {c: sha256(ROOT / c) for c in code}}
    inputs_hash = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status), "inputs": inputs, "inputs_hash": inputs_hash, "params": params}


def wikipron_source() -> dict:
    return {**WIKIPRON_SOURCE, "files": {l: WIKIPRON_SOURCE["url_template"].format(commit=WIKIPRON_SOURCE["commit"], file=f)
                                         for l, f in WIKIPRON.items()}}


def _pkg_version(name):
    from importlib.metadata import version
    return version(name)


def write_tsv(path: Path, rows: list[dict], cols: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


# ---------------------------------------------------------------------------
# WikiPron
# ---------------------------------------------------------------------------
def load_wikipron(lang: str) -> dict:
    path = ROOT / "data/reference/wikipron" / WIKIPRON[lang]
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf8").splitlines():
        if "\t" not in line:
            continue
        w, p = line.split("\t", 1)
        out.setdefault(w, []).append(p.split())
    return out


def map_wikipron(units: list[str], lang: str) -> list[str]:
    import unicodedata
    tab_c, tab = WIKIPRON_MAP["common"], WIKIPRON_MAP[lang]
    us = []
    for u in units:
        u = unicodedata.normalize("NFC", u)
        for s in tab_c["strip"] + tab["strip"]:
            u = u.replace(s, "")
        if u:
            us.append(u)
    for src, dst in tab.get("seq", {}).items():
        out, i = [], 0
        while i < len(us):
            if tuple(us[i:i + len(src)]) == src:
                out.extend(dst)
                i += len(src)
            else:
                out.append(us[i])
                i += 1
        us = out
    final = []
    for u in us:
        u = tab_c["unit"].get(u, u)
        u = tab["unit"].get(u, u)
        final.extend(x for x in u.split(" ") if x)
    return final


def validate_against_wikipron(entries, lang, wp) -> dict:
    n_found = n_exact = sum_ed = sum_len = 0
    examples, confusions = [], Counter()
    for e in entries:
        variants = wp.get(e.word)
        if not variants:
            continue
        n_found += 1
        mapped = [map_wikipron(v, lang) for v in variants]
        eds = [edit_distance(e.phonemes, m) for m in mapped]
        k = int(np.argmin(eds))
        sum_ed += eds[k]
        sum_len += len(mapped[k])
        n_exact += eds[k] == 0
        if eds[k] > 0:
            if len(examples) < 40:
                examples.append({"word": e.word, "espeak": " ".join(e.phonemes), "wikipron": " ".join(mapped[k]),
                                 "ed": eds[k]})
            if len(mapped[k]) == len(e.phonemes):
                for x, y in zip(e.phonemes, mapped[k]):
                    if x != y:
                        confusions[f"{x}→{y}"] += 1
    return {
        "n_words": len(entries), "n_in_wikipron": n_found,
        "phoneme_error_rate": sum_ed / sum_len if sum_len else None,
        "pct_exact": 100.0 * n_exact / n_found if n_found else None,
        "top_substitutions_espeak_to_wikipron": dict(confusions.most_common(15)),
        "examples": examples,
    }


# ---------------------------------------------------------------------------
def restart_agreement(res) -> dict:
    """sd de H(P|G) (plugin, por tipo) entre reinicios y acuerdo por letra con el mejor."""
    idx = [i for i in range(len(res.alignments)) if all(r[i] is not None for r in res.restart_alignments)]
    Hs = [conditional_entropy(build_table([r[i] for i in idx]), "plugin") for r in res.restart_alignments]
    best = res.restart_alignments[res.best_restart]
    agree = []
    for k, r in enumerate(res.restart_alignments):
        same = tot = 0
        for i in idx:
            a, b = letter_targets(best[i]), letter_targets(r[i])
            same += sum(x == y for x, y in zip(a, b))
            tot += len(a)
        agree.append(same / tot)
    return {"H_by_restart": Hs, "sd_H": float(np.std(Hs, ddof=1)) if len(Hs) > 1 else 0.0,
            "letter_agreement_with_best": agree, "logliks": res.restart_logliks, "best_restart": res.best_restart}


def round_floats(x, nd=4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: round_floats(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [round_floats(v, nd) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", default=list(ipa.LANGS))
    ap.add_argument("--voice-es", default="es-419", help="es-419 (seseo, ʝ) o es (θ): decisión pendiente")
    ap.add_argument("--voice-fr", default="fr")
    ap.add_argument("--voice-en", default="en-us")
    ap.add_argument("--n-pool", type=int, default=10000)
    ap.add_argument("--n-vocab", type=int, default=1200)
    ap.add_argument("--sizes", type=int, nargs=3, default=[800, 200, 200])
    ap.add_argument("--n-pseudo", type=int, default=50)
    ap.add_argument("--smd-max", type=float, default=0.1)
    ap.add_argument("--match-on", nargs="+", default=["n_phonemes", "zipf"], choices=["n_letters", "n_phonemes", "zipf"],
                    help="variables que se equiparan entre idiomas; las demás quedan como covariables (FONEMAS.md §4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--em-iter", type=int, default=50)
    ap.add_argument("--em-restarts", type=int, default=5)
    ap.add_argument("--max-p", type=int, default=2)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--n-gold", type=int, default=30)
    ap.add_argument("--write-preregistro", action="store_true",
                    help="reescribir PREREGISTRO.md (se niega si está commiteado y difiere, salvo --force)")
    ap.add_argument("--force", action="store_true", help="con --write-preregistro: pisar uno commiteado distinto")
    ap.add_argument("--no-lexicon-check", action="store_true",
                    help="no transcribir todo wordfreq para excluir pseudopalabras (más rápido; para probar)")
    args = ap.parse_args()

    voices = {"es": args.voice_es, "fr": args.voice_fr, "en": args.voice_en}
    align_params = {"max_g": 1, "max_p": args.max_p, "allow_eps": True, "n_iter": args.em_iter,
                    "n_restarts": args.em_restarts, "seed": args.seed}
    params = {"langs": args.langs, "voices": {l: voices[l] for l in args.langs}, "n_pool": args.n_pool,
              "n_vocab": args.n_vocab, "sizes": args.sizes, "n_pseudo": args.n_pseudo, "smd_max": args.smd_max,
              "match_on": args.match_on,
              "seed": args.seed, "align": align_params, "bootstrap_B": args.B, "estimator": "miller_madow",
              "nivel_unidad": "letra", "normalization_version": ipa.NORMALIZATION_VERSION}
    prov = provenance(params)
    created = dt.datetime.now().isoformat(timespec="seconds")
    print(f"espeak-ng {ipa.espeak_version()} · normalización {ipa.NORMALIZATION_VERSION} · commit {prov['commit'][:8]}"
          f"{' (con cambios sin commitear)' if prov['dirty'] else ''}")

    pools, all_entries, align_info = {}, {}, {}
    for lang in args.langs:
        entries, res = build_pool(lang, n_pool=args.n_pool, voice=voices[lang], align_params=align_params)
        all_entries[lang] = entries
        ok = [e for e in entries if e.status == "ok"]
        pools[lang] = ok
        n_trans = sum(1 for e in entries if e.phonemes and not e.status.startswith(("homografo", "otro")))
        agr = restart_agreement(res)
        align_info[lang] = {
            "n_examined": len(entries), "n_ok": len(ok), "status_counts": dict(Counter(e.status.split(":")[0] for e in entries)),
            "n_unaligned": res.n_unaligned, "pct_unaligned": 100.0 * res.n_unaligned / max(1, res.n_unaligned + len(ok)),
            "restarts": agr,
        }
        align_info[lang]["form_filter"] = {k: sorted(e.word for e in entries if e.status.split(":")[0] == k)
                                           for k in FORM_FILTER_CRITERIA}
        print(f"[{lang}] examinadas {len(entries)}, válidas {len(ok)}, sin alineación {res.n_unaligned} "
              f"({align_info[lang]['pct_unaligned']:.2f} %), sd H entre reinicios {agr['sd_H']:.4f} bits, "
              f"descartes {align_info[lang]['status_counts']}")

    selected, sel_report = select_vocab(pools, n=args.n_vocab, seed=args.seed, smd_max=args.smd_max,
                                        match_on=args.match_on)
    print(f"Selección: max |SMD| = {sel_report['max_abs_smd']:.3f} ({'ok' if sel_report['smd_ok'] else 'NO llega'}), "
          f"capacidad común {sel_report['capacity_common']}")

    wiki = {lang: load_wikipron(lang) for lang in args.langs}
    validation = {"version": VERSION, "created": created, "reference": "WikiPron (broad, filtered)",
                  "files": WIKIPRON, "source": wikipron_source(), "mapping_table": {k: {kk: ({" ".join(s): " ".join(d) for s, d in vv.items()}
                                                                if kk == "seq" else vv) for kk, vv in v.items()}
                                                       for k, v in WIKIPRON_MAP.items()},
                  "method": "Distancia de edición entre la transcripción normalizada y la variante de WikiPron más "
                            "cercana (mapeada); error por fonema = Σ distancias / Σ largo de la referencia.",
                  "provenance": prov, "langs": {}}
    opacity = {"version": VERSION, "created": created, "normalization_version": ipa.NORMALIZATION_VERSION,
               "espeak_version": ipa.espeak_version(), "params": params, "provenance": prov,
               "definitions": {
                   "H_PG": "H(fonema|letra) en bits, Miller–Madow, sobre pares letra→trozo (ε, 1 o 2 fonemas)",
                   "type": "cada palabra cuenta una vez", "token": "cada palabra pesa por su frecuencia (wordfreq)",
                   "ci": CI_DEFINITION,
                   "ci_percentile_raw": "percentiles 2,5 y 97,5 crudos de las réplicas (sin desplazar), para comparar",
                   "value_eq": "media de las réplicas con tokens igualados",
                   "alignment_scope": EM_SCOPE,
                   "bayes_ceiling": "Σ_g p(g)·max_p p(p|g): techo del speller puntual (S0)",
                   "H_GP": "H(letra|trozo de fonemas), escritura",
               },
               "wikipron_source": wikipron_source(), "form_filter_criteria": FORM_FILTER_CRITERIA,
               "alignment": align_info, "langs": {}}
    inventory_counts = {}
    preview = {}
    split_checks, stress_summary = {}, {}
    for lang in args.langs:
        out_dir = ROOT / "data/lexicon" / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        vocab = selected[lang]
        split = split_words(vocab, tuple(args.sizes), seed=args.seed)
        ids = {e.word: f"w_{i + 1:04d}" for i, e in enumerate(vocab)}
        train = [e for e in vocab if split[e.word] == "train"]
        test = [e for e in vocab if split[e.word] == "test"]
        val = [e for e in vocab if split[e.word] == "val"]
        split_checks[lang] = {"train_test": shared_forms(train, test), "train_val": shared_forms(train, val),
                              "val_test": shared_forms(val, test),
                              "n_ipa_repetidas_en_vocab": len(vocab) - len({tuple(e.phonemes) for e in vocab})}
        # pool.tsv
        wp = wiki[lang]
        write_tsv(out_dir / "pool.tsv", [{
            "word": e.word, "zipf": f"{e.zipf:.2f}", "espeak_raw": e.raw, "phonemes": e.ipa,
            "n_letters": e.n_letters, "n_phonemes": e.n_phonemes if e.phonemes else "", "status": e.status,
            "in_wikipron": int(e.word in wp), "in_vocab": int(e.word in ids)} for e in all_entries[lang]],
            ["word", "zipf", "espeak_raw", "phonemes", "n_letters", "n_phonemes", "status", "in_wikipron", "in_vocab"])
        write_tsv(out_dir / "vocab.tsv", [{
            "word_id": ids[e.word], "word": e.word, "phonemes": e.ipa, "n_letters": e.n_letters,
            "n_phonemes": e.n_phonemes, "zipf": f"{e.zipf:.2f}", "split": split[e.word]} for e in vocab],
            ["word_id", "word", "phonemes", "n_letters", "n_phonemes", "zipf", "split"])
        write_tsv(out_dir / "align.tsv", [{
            "word_id": ids.get(e.word, ""), "word": e.word, "phonemes": e.ipa,
            "letter_targets": " ".join(letter_targets(e.alignment)), "alignment": alignment_str(e.alignment),
            "split": split.get(e.word, "pool")} for e in pools[lang]],
            ["word_id", "word", "phonemes", "letter_targets", "alignment", "split"])
        # pseudopalabras: largo en fonemas como el del vocabulario
        lex_ph = set() if args.no_lexicon_check else lexicon_phoneme_forms(lang, voices[lang])
        pseudo = make_pseudowords(train, all_entries[lang], lang, n=args.n_pseudo, seed=args.seed,
                                  target_lengths=[e.n_phonemes for e in vocab], lexicon_phonemes=lex_ph)
        pids = [f"p_{i + 1:03d}" for i in range(len(pseudo))]
        # acento: el mismo plan que la síntesis (espeak sobre la grafía; regla de respaldo)
        for p in pseudo:
            sp = plan_stress(p["phonemes"], lang, "espeak", p["spelling"], voices[lang])
            p["stress_index"], p["stress_source"], p["stress_detail"] = sp.index, sp.source, sp.detail
        v_st = Counter(plan_stress(e.phonemes, lang, "espeak", e.word, voices[lang]).source for e in vocab)
        p_st = Counter(p["stress_source"] for p in pseudo)
        stress_summary[lang] = {"vocab": dict(v_st), "pseudowords": dict(p_st),
                                "pct_espeak_vocab": 100.0 * v_st.get("espeak", 0) / len(vocab),
                                "pct_espeak_pseudowords": 100.0 * p_st.get("espeak", 0) / max(1, len(pseudo)),
                                "lexicon_forms_checked": len(lex_ph)}
        write_tsv(out_dir / "pseudowords.tsv", [{
            "pseudo_id": pid, "spelling": p["spelling"], "phonemes": " ".join(p["phonemes"]),
            "n_letters": len(p["spelling"]), "n_phonemes": len(p["phonemes"]),
            "onset": " ".join(p["onset"]) or "∅", "rime": " ".join(p["rime"]),
            "spelling_source": p["spelling_source"], "rule_consistent": int(p["rule_consistent"]),
            "stress_index": "" if p["stress_index"] is None else p["stress_index"], "stress_source": p["stress_source"]}
            for pid, p in zip(pids, pseudo)],
            ["pseudo_id", "spelling", "phonemes", "n_letters", "n_phonemes", "onset", "rime", "spelling_source",
             "rule_consistent", "stress_index", "stress_source"])
        # inventario y units.json
        inv = phoneme_counts(pools[lang])
        inventory_counts[lang] = dict(inv)
        tr_counts = phoneme_counts(train)
        voc_counts = phoneme_counts(vocab)
        phon_sorted = sorted(inv, key=lambda p: (-inv[p], p))
        letters = sorted({ch for e in pools[lang] for ch in e.word})
        units = {
            "lang": lang, "voice": voices[lang], "normalization_version": ipa.NORMALIZATION_VERSION,
            "created": created,
            "ids": "Los ids (w_NNNN, p_NNN, ph_NN, l_NN) son POR IDIOMA: w_0001 de es no es w_0001 de fr. "
                   "Toda referencia lleva el idioma (data/lexicon/<lang>/, data/audios/<lang>/). Los w_ se "
                   "numeran por frecuencia dentro del vocabulario y cambian si se regenera F1.",
            "words": [{"id": ids[e.word], "word": e.word, "split": split[e.word]} for e in vocab],
            "pseudowords": [{"id": pid, "spelling": p["spelling"], "phonemes": " ".join(p["phonemes"])}
                            for pid, p in zip(pids, pseudo)],
            "phonemes": [{"id": f"ph_{i:02d}", "ipa": p, "n_pool_tokens": inv[p], "n_vocab_tokens": voc_counts.get(p, 0),
                          "n_train_tokens": tr_counts.get(p, 0)} for i, p in enumerate(phon_sorted)],
            "letters": [{"id": f"l_{i:02d}", "letter": ch} for i, ch in enumerate(letters)],
        }
        (out_dir / "units.json").write_text(json.dumps(units, ensure_ascii=False, indent=2), encoding="utf8")
        n_ge20 = sum(1 for p in phon_sorted if tr_counts.get(p, 0) >= 20)
        n_in_vocab = sum(1 for p in phon_sorted if voc_counts.get(p, 0) > 0)
        # opacidad sobre pool y vocabulario
        lang_op = {}
        for scope, ents in (("pool", pools[lang]), ("vocab", vocab)):
            lang_op[scope] = ents
        tr_al = [e.alignment for e in train]
        heldout = [(e.word, e.phonemes) for e in vocab if split[e.word] != "train"]
        rule = {"train": rule_distance(tr_al, [(e.word, e.phonemes) for e in train]),
                "val_test": rule_distance(tr_al, heldout)}
        pseudo_len = Counter(len(p["phonemes"]) for p in pseudo)
        vocab_len = Counter(e.n_phonemes for e in vocab)
        opacity["langs"][lang] = {"_entries": lang_op, "rule_reading": rule,
                                  "pseudowords": {"n": len(pseudo),
                                                  "pct_rule_consistent": 100.0 * np.mean([p["rule_consistent"] for p in pseudo]), "mean_n_phonemes": float(np.mean([len(p["phonemes"]) for p in pseudo])),
                                                  "mean_n_phonemes_vocab": float(np.mean([e.n_phonemes for e in vocab])),
                                                  "n_phonemes_hist": dict(sorted(pseudo_len.items())),
                                                  "vocab_n_phonemes_hist": dict(sorted(vocab_len.items()))},
                                  "train_classes": {
            "n_phoneme_classes_vocab": n_in_vocab, "n_classes_ge20_train": n_ge20,
            "classes_lt20_train": {p: tr_counts.get(p, 0) for p in phon_sorted
                                   if voc_counts.get(p, 0) > 0 and tr_counts.get(p, 0) < 20}}}
        validation["langs"][lang] = {"vocab": validate_against_wikipron(vocab, lang, wp),
                                     "pool": validate_against_wikipron(pools[lang], lang, wp)}
        v = validation["langs"][lang]["vocab"]
        print(f"[{lang}] WikiPron vocab: {v['n_in_wikipron']}/{v['n_words']} encontradas, error por fonema "
              f"{100 * v['phoneme_error_rate']:.1f} %, exactas {v['pct_exact']:.1f} %; clases con ≥20 en train "
              f"{n_ge20}/{n_in_vocab}")
        # patrón oro
        rng = np.random.default_rng(args.seed + 1)
        gold = [vocab[i] for i in sorted(rng.choice(len(vocab), size=min(args.n_gold, len(vocab)), replace=False))]
        write_tsv(ROOT / "experiments/opacity" / f"gold_template_{lang}.tsv", [{
            "word_id": ids[e.word], "word": e.word, "phonemes": e.ipa,
            "auto_letter_targets": " ".join(letter_targets(e.alignment)),
            "auto_alignment": alignment_str(e.alignment), "gold_letter_targets": "", "notes": ""} for e in gold],
            ["word_id", "word", "phonemes", "auto_letter_targets", "auto_alignment", "gold_letter_targets", "notes"])
        preview[lang] = {"pseudo": pseudo[:8], "vocab": [(e.word, e.ipa, alignment_str(e.alignment)) for e in vocab[:8]]}

    # Opacidad con tokens igualados entre idiomas (por alcance)
    for scope in ("pool", "vocab"):
        T = min(sum(e.n_letters for e in opacity["langs"][l]["_entries"][scope]) for l in args.langs)
        for lang in args.langs:
            ents = opacity["langs"][lang]["_entries"][scope]
            m = measure([e.alignment for e in ents], weights=[10 ** e.zipf for e in ents], B=args.B,
                        seed=args.seed, equal_tokens=T)
            m["equal_tokens"] = T
            m["scope"] = scope
            opacity["langs"][lang].setdefault("scopes", {})[scope] = m
            print(f"[{lang}] {scope}: H(P|G) tipo {m['H_PG']['type']['value']:.3f} "
                  f"[{m['H_PG']['type']['ci'][0]:.3f}, {m['H_PG']['type']['ci'][1]:.3f}] · token "
                  f"{m['H_PG']['token']['value']:.3f} · techo Bayes {m['bayes_ceiling']['value']:.3f} · "
                  f"H ±1 {m['H_PG_ctx1']['value']:.3f} · H(G|P) {m['H_GP']['type']['value']:.3f}")
    for lang in args.langs:
        d = opacity["langs"][lang]
        d.pop("_entries")
        # el alcance principal arriba (vocab), con el pool al lado
        main = d["scopes"]["vocab"]
        for k in ("H_PG", "H_GP", "H_PG_ctx1", "H_PG_ctx2", "bayes_ceiling", "bayes_ceiling_ctx1",
                  "bayes_ceiling_ctx2", "complexity", "n_words", "n_letter_tokens", "per_letter", "scope"):
            d[k] = main[k]
    opacity["order"] = order_report(opacity, args.langs)
    out_exp = ROOT / "experiments/opacity"
    out_exp.mkdir(parents=True, exist_ok=True)
    (out_exp / "opacity.json").write_text(json.dumps(round_floats(opacity, 5), ensure_ascii=False, indent=2), encoding="utf8")
    (out_exp / "validation.json").write_text(json.dumps(round_floats(validation, 5), ensure_ascii=False, indent=2), encoding="utf8")
    sel_report["provenance"] = prov
    sel_report["created"] = created
    sel_report["split_shared_forms"] = split_checks
    sel_report["stress"] = stress_summary
    sel_report["form_filter_criteria"] = FORM_FILTER_CRITERIA
    sel_report["form_filter_counts"] = {l: {k: len(v) for k, v in align_info[l]["form_filter"].items()}
                                        for l in args.langs}
    for l in args.langs:
        print(f"[{l}] formas compartidas train-test: {split_checks[l]['train_test']}; acento espeak: "
              f"vocab {stress_summary[l]['pct_espeak_vocab']:.1f} %, pseudo {stress_summary[l]['pct_espeak_pseudowords']:.1f} %")
    sel_report["pseudo_preview"] = preview
    (out_exp / "vocab_selection.json").write_text(json.dumps(round_floats(sel_report, 5), ensure_ascii=False, indent=2), encoding="utf8")
    ipa.write_inventory(ROOT / "data/fonemas/phonemes_ipa.json", inventory_counts, {l: voices[l] for l in args.langs})
    print("Orden:", json.dumps(opacity["order"], ensure_ascii=False))
    if args.write_preregistro:
        path = ROOT / "PREREGISTRO.md"
        text = render_preregistro(opacity, validation, sel_report, align_info, args.langs, prov)
        decision = preregistro_decision(text, committed_text(path), args.force)
        if decision == "write":
            path.write_text(text, encoding="utf8")
            print(f"PREREGISTRO.md escrito{' (con --force sobre el commiteado)' if args.force else ''}.")
        elif decision == "unchanged":
            print("PREREGISTRO.md: el cuerpo coincide con el commiteado; no se reescribe.")
        else:
            cand = ROOT / "experiments/opacity/PREREGISTRO.candidato.md"
            cand.write_text(text, encoding="utf8")
            sys.exit(f"PREREGISTRO.md está commiteado y el texto nuevo difiere: no se pisa. El candidato quedó en "
                     f"{cand.relative_to(ROOT)}; usar --force para reemplazarlo.")
    else:
        print("PREREGISTRO.md no se tocó (usar --write-preregistro).")


FF_LABELS = {"nombre_propio": "nombres propios", "sigla": "siglas y abreviaturas", "numero_romano": "números romanos",
             "variante_tilde": "variantes que difieren sólo en tildes", "homofono": "homófonos"}
CI_DEFINITION = ("IC 95 % por bootstrap sobre palabras, percentil desplazado: [p2,5 + d; p97,5 + d] con "
                 "d = valor con todos los datos − media de las réplicas (corrige el sesgo hacia abajo de la "
                 "entropía remuestreada, que repite palabras). Cada réplica remuestrea palabras hasta juntar el "
                 "mismo número de letras en todos los idiomas. Los percentiles crudos van en ci_percentile_raw.")
EM_SCOPE = ("La EM de alineación letra→fonemas se ajusta sobre todo el pool del idioma, que incluye las "
            "palabras de val y test: la alineación es una etiqueta (cómo se reparten los fonemas conocidos "
            "entre las letras), no una entrada del modelo. La lectura por regla (rule_reading) y las "
            "pseudopalabras (onsets, rimas y correspondencias fonema→grafema) usan sólo las palabras de train.")


def _body(text: str) -> str:
    """Texto del pre-registro sin la línea de encabezado (fecha, commit, huella), para comparar."""
    return "\n".join(l for l in text.splitlines() if not l.startswith("Generado por `scripts/build_lexicon.py`"))


def committed_text(path: Path) -> str | None:
    """Contenido de ``path`` en HEAD, o None si no está commiteado."""
    try:
        return subprocess.check_output(["git", "show", f"HEAD:{path.relative_to(ROOT).as_posix()}"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return None


def preregistro_decision(new_text: str, committed: str | None, force: bool) -> str:
    """'write' | 'unchanged' | 'refuse'. Se niega si hay uno commiteado cuyo cuerpo difiere del
    nuevo, salvo ``force``; si sólo cambia el encabezado (fecha, commit), no se reescribe."""
    if committed is None:
        return "write"
    if _body(committed) == _body(new_text):
        return "unchanged"
    return "write" if force else "refuse"


def _f(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def _ci(d, nd=3):
    return f"{_f(d['value'], nd)} [{_f(d['ci'][0], nd)}; {_f(d['ci'][1], nd)}]"


def render_preregistro(opacity, validation, sel, align_info, langs, prov) -> str:
    """Texto de PREREGISTRO.md con las cifras medidas, el orden medido y las predicciones derivadas."""
    L = opacity["langs"]
    names = {"es": "español", "fr": "francés", "en": "inglés"}
    o_vt = opacity["order"]["vocab_type"]
    o_pt = opacity["order"]["pool_type"]
    order_str = " < ".join(o_vt["order"])
    lines = []
    w = lines.append
    w("# Pre-registro: opacidad medida y predicciones (fase F1e)")
    w("")
    w(f"Generado por `scripts/build_lexicon.py` el {opacity['created']}, **antes de entrenar ningún modelo** "
      f"con este vocabulario. Commit base `{prov['commit']}` (rama `{prov['branch']}`"
      f"{', con cambios sin commitear: el commit que agrega este archivo es el que vale' if prov['dirty'] else ''}). "
      f"Huella de entradas `{prov['inputs_hash'][:16]}`; espeak-ng {opacity['espeak_version']}; normalización "
      f"{opacity['normalization_version']}; voces {', '.join(f'{k}={v}' for k, v in opacity['params']['voices'].items())}; "
      f"semilla {opacity['params']['seed']}; bootstrap B = {opacity['params']['bootstrap_B']}.")
    w("")
    w("Las cifras salen de `experiments/opacity/opacity.json` y `validation.json`; nada se escribió a mano. "
      "El script sólo reescribe este archivo con `--write-preregistro` y se niega a pisar una versión commiteada distinta salvo `--force`: lo que vale es la versión commiteada antes de la primera corrida de F3.")
    w("")
    w("## 1. Qué se midió")
    w("")
    prm = opacity["params"]
    match_on = prm.get("match_on") or ["n_letters", "n_phonemes", "zipf"]
    lab = {"n_letters": "n_letras", "n_phonemes": "n_fonemas", "zipf": "Zipf"}
    matched = ", ".join(lab[k] for k in match_on)
    covs = [lab[k] for k in lab if k not in match_on]
    w(f"- Pool: hasta {prm['n_pool']} palabras frecuentes por idioma (wordfreq), una sola palabra, letras del idioma, transcriptas con espeak-ng y normalizadas a nivel fonémico (`utils/ipa.py`, tabla versionada). Se descartaron homógrafos heterófonos (lista explícita), préstamos (marca de cambio de idioma o fonema fuera del inventario) y palabras más frecuentes en otro idioma.")
    ff = {l: {k: len(v) for k, v in align_info[l]["form_filter"].items()} for l in langs}
    w("- Formas repetidas o no léxicas (`utils/vocab_builder.FormFilter`), ANTES de equiparar y partir, para que ninguna forma escrita ni hablada se comparta dentro del idioma (y por lo tanto entre train y test): "
      + "; ".join(f"{FF_LABELS.get(k, k)} ({', '.join(f'{l} {ff[l][k]}' for l in langs)})" for k in FORM_FILTER_CRITERIA)
      + ". Criterios en `opacity.json` → `form_filter_criteria`; en los homófonos y variantes con tilde se queda la palabra más frecuente.")
    w("- Alineación letra → {ε, 1, 2 fonemas} por EM con 5 reinicios (`utils/g2p_align.py`). " + EM_SCOPE)
    w("- H(P|G) en bits, Miller–Madow, sobre pares letra → trozo de fonemas. Por tipo (cada palabra una vez, la medida principal) y por token (frecuencia). " + CI_DEFINITION)
    w(f"- Vocabulario del experimento: {prm['n_vocab']} palabras por idioma equiparadas en {matched}"
      + (f" ({', '.join(covs)} queda como covariable: igualarlo también igualaría la diferencia letras − fonemas, que es parte de la opacidad)" if covs else "")
      + f"; partición por palabras {'/'.join(str(x) for x in prm['sizes'])}. Formas compartidas entre train y test (grafía, grafía sin tildes, IPA): "
      + ", ".join(f"{l} {sum(len(v) for v in sel['split_shared_forms'][l]['train_test'].values())}" for l in langs) + ".")
    w("- Pseudopalabras: recombinación onset–rima de train; su forma fonológica no coincide con ninguna palabra del pool ni de todo el léxico de wordfreq transcripto (" + ", ".join(f"{l} {sel['stress'][l]['lexicon_forms_checked']} formas" for l in langs) + "), y su grafía derivada no está en wordfreq.")
    w("- Acento para la síntesis (F2): el de espeak sobre la grafía, ubicado en las unidades normalizadas; regla por idioma sólo de respaldo. Palabras con acento de espeak: " + ", ".join(f"{l} {_f(sel['stress'][l]['pct_espeak_vocab'], 1)} %" for l in langs) + "; pseudopalabras: " + ", ".join(f"{l} {_f(sel['stress'][l]['pct_espeak_pseudowords'], 1)} %" for l in langs) + " (el resto, regla).")
    w("- Referencia de transcripción: WikiPron, commit `" + WIKIPRON_SOURCE["commit"][:12] + "` de " + WIKIPRON_SOURCE["repo"] + " (sha256 de los TSV en `validation.json`).")
    w("")
    for scope, title in (("vocab", f"Vocabulario del experimento ({prm['n_vocab']} palabras)"), ("pool", "Pool (caracteriza la ortografía)")):
        w(f"## 2{'a' if scope == 'vocab' else 'b'}. {title}")
        w("")
        w("| Idioma | H(P\\|G) tipo [IC 95 %] | H(P\\|G) token [IC 95 %] | H(G\\|P) tipo | H(P\\|G, ±1) | H(P\\|G, ±2) | Techo de Bayes S0 | Techo con ±1 |")
        w("|---|---|---|---|---|---|---|---|")
        for l in langs:
            m = L[l]["scopes"][scope]
            w(f"| {l} | {_ci(m['H_PG']['type'])} | {_ci(m['H_PG']['token'])} | {_ci(m['H_GP']['type'])} | "
              f"{_f(m['H_PG_ctx1']['value'])} | {_f(m['H_PG_ctx2']['value'])} | {_ci(m['bayes_ceiling'])} | "
              f"{_f(m['bayes_ceiling_ctx1']['value'])} |")
        w("")
        w("| Idioma | Palabras | Letras | Letras distintas | Fonemas distintos | % letras → ε | % letras → 2 fonemas | % palabras con igual nº de letras y fonemas |")
        w("|---|---|---|---|---|---|---|---|")
        for l in langs:
            m = L[l]["scopes"][scope]
            c = m["complexity"]
            w(f"| {l} | {m['n_words']} | {m['n_letter_tokens']} | {c['n_letter_types']} | {c['n_phoneme_types']} | "
              f"{_f(c['pct_letters_eps'], 1)} | {_f(c['pct_letters_two_phonemes'], 1)} | {_f(c['pct_words_equal_length'], 1)} |")
        w("")
    w("Lectura por regla (cada letra → su trozo más frecuente en train; es la salida de un speller S0 perfecto):")
    w("")
    w("| Idioma | Distancia fonémica media (val+test) | Normalizada por largo | % palabras exactas (val+test) | % exactas en train |")
    w("|---|---|---|---|---|")
    for l in langs:
        r = L[l]["rule_reading"]
        w(f"| {l} | {_f(r['val_test']['mean_distance'], 2)} | {_f(r['val_test']['mean_normalized'], 3)} | "
          f"{_f(r['val_test']['pct_words_exact'], 1)} | {_f(r['train']['pct_words_exact'], 1)} |")
    w("")
    w("## 3. Orden medido")
    w("")
    ok_v = o_vt["matches_es_fr_en"] and o_vt["ci_non_overlapping"]
    w(f"- Vocabulario, por tipo: **{order_str}**; IC {'sin' if o_vt['ci_non_overlapping'] else 'CON'} solapamiento.")
    w(f"- Pool, por tipo: **{' < '.join(o_pt['order'])}**; IC {'sin' if o_pt['ci_non_overlapping'] else 'CON'} solapamiento.")
    for k in ("vocab_token", "pool_token"):
        o = opacity["order"][k]
        w(f"- {k.replace('_', ', por ')}: {' < '.join(o['order'])}; IC {'sin' if o['ci_non_overlapping'] else 'CON'} solapamiento.")
    w("")
    if ok_v:
        w(f"El orden esperado es < fr < en se confirma en el vocabulario del experimento con IC sin solapamiento. Las predicciones de abajo usan este orden medido ({order_str}).")
    else:
        w(f"**Aviso:** en el vocabulario del experimento el orden {'no es es < fr < en' if not o_vt['matches_es_fr_en'] else 'es es < fr < en pero los IC se solapan'}. "
          "Según PLAN_IPA.md §5, hay que avisar antes de seguir; las predicciones usan el orden medido.")
    w("")
    w("## 4. Hipótesis y predicciones")
    w("")
    w("**Hipótesis principal: decisión pendiente del usuario** (PLAN_IPA.md §1, decisión 1; la propuesta del plan es H2). Se miden las dos.")
    w("")
    w(f"Orden de dificultad predicho en todas las medidas: **{order_str}** (de más fácil a más difícil), igual al orden de H(P|G) por tipo del vocabulario.")
    w("")
    w("**H1 — speller con contexto (S1, ventana ±k).** \"En un modelo que aprende a convertir letras en fonemas según la palabra, la dificultad de aprendizaje aumenta con H(P|G), con la fonología del léxico fija.\"")
    w("- Qué se mide: épocas hasta criterio del speller (0,80 de exactitud por token en val durante 3 épocas, máximo 200, censura declarada) y exactitud por token y por palabra en las 50 palabras de test y en las 50 pseudopalabras; área bajo la curva de val.")
    w(f"- Predicción: épocas hasta criterio {order_str}; exactitud en test en el orden inverso. El techo de S1 con ventana ±1 está cerca de {', '.join(f'{l} {_f(L[l]['scopes']['vocab']['bayes_ceiling_ctx1']['value'])}' for l in langs)} (techo de Bayes con ±1 en el vocabulario; optimista por escasez de contextos).")
    w("")
    w("**H2 — lector con speller puntual (P2W(S0)).** \"Cuando la decodificación usa correspondencias letra-fonema sin contexto, acceder a la forma hablada de la palabra cuesta más cuanto más se aleja la pronunciación por regla de la real, y esa distancia crece con H(P|G).\"")
    w("- Qué se mide: efecto ortográfico = exactitud de lectura en test de P2W(S0) menos la del oráculo (mismo formato, fonemas verdaderos), por idioma, media y dispersión entre ≥ 5 semillas; épocas hasta criterio del lector; rango de las pseudopalabras entre 20 distractores; y, por ítem, la distancia fonémica entre la lectura por regla y la real como predictor (modelo mixto con palabra y semilla aleatorias).")
    w(f"- Predicción: el costo P2W(S0) − oráculo crece en el orden {order_str}; la exactitud por token de S0 en test queda dentro de ±0,05 del techo de Bayes ({', '.join(f'{l} {_f(L[l]['scopes']['vocab']['bayes_ceiling']['value'])}' for l in langs)}); a nivel de ítem, más distancia por regla → menos exactitud, con pendiente del mismo signo en los tres idiomas.")
    w("- Si el oráculo ya ordena los idiomas igual que P2W(S0), el efecto no es ortográfico.")
    w("")
    w("## 5. Criterios y controles (de PLAN_IPA.md §5)")
    w("")
    w("- Jueces válidos antes de juzgar: TinyEars-fonemas κ ≥ 0,8 en test por idioma; TinyEars-palabras ≥ 90 % en test; TinyEyes ≥ 98 % y ≥ 90 % con una fuente no vista. Juez independiente (otra semilla) y centroide más cercano para evaluar.")
    w("- Réplica: ≥ 5 semillas por idioma y variante; cadena entera por semilla; mismos hiperparámetros en los tres idiomas; el test se evalúa una vez.")
    w("- Nulos: speller barajado ≈ max p(fonema); speller transparentizado; lector con pesos al azar ≈ 1/N; lector con orden barajado por debajo del normal.")
    w("- Vías aisladas: si TinyEars o TinyEyes ya ordenan los idiomas igual, el efecto no se atribuye a la ortografía.")
    w("- Sin p-valores entre tres idiomas: media e IC entre semillas, análisis por ítem y, si se aprueba, ortografías artificiales (F7).")
    w("")
    w("## 6. Controles de esta fase y lo que no cumple")
    w("")
    w("| Control | es | fr | en | Criterio |")
    w("|---|---|---|---|---|")
    w("| Error por fonema contra WikiPron (vocabulario) | " + " | ".join(
        f"{_f(100 * validation['langs'][l]['vocab']['phoneme_error_rate'], 1)} %" for l in langs) + " | ≤ 5 % |")
    w("| Palabras exactas contra WikiPron (vocabulario) | " + " | ".join(
        f"{_f(validation['langs'][l]['vocab']['pct_exact'], 1)} %" for l in langs) + " | — |")
    w("| sd de H entre reinicios de EM (pool) | " + " | ".join(
        f"{_f(align_info[l]['restarts']['sd_H'], 4)}" for l in langs) + " | < 0,02 bits |")
    w("| % palabras sin alineación (pool) | " + " | ".join(
        f"{_f(align_info[l]['pct_unaligned'], 2)} %" for l in langs) + " | ≤ 2 % |")
    smd_max = sel["max_abs_smd"]
    w(f"| max \\|SMD\\| entre idiomas ({matched}) | {_f(smd_max, 3)} | | | < 0,1 |")
    if covs:
        cov_smd = {k: max(abs(d[k]) for d in sel["smd"].values()) for k in lab if k not in match_on}
        w("| max \\|SMD\\| de las covariables (" + ", ".join(f"{lab[k]} {_f(v, 2)}" for k, v in cov_smd.items()) + ") | se informa | | | — |")
    w("| Clases fonémicas con ≥ 20 tokens en train / clases en el vocabulario | " + " | ".join(
        f"{L[l]['train_classes']['n_classes_ge20_train']}/{L[l]['train_classes']['n_phoneme_classes_vocab']}" for l in langs) + " | todas |")
    w("| Acuerdo con 30 alineaciones a mano | pendiente | pendiente | pendiente | ≥ 95 % |")
    w("| Escucha de 20 palabras | pendiente | pendiente | pendiente | — |")
    w("")
    w("Desvíos y avisos:")
    for l in langs:
        tc = L[l]["train_classes"]
        if tc["n_classes_ge20_train"] < tc["n_phoneme_classes_vocab"]:
            rare = ", ".join(f"{p} ({n})" for p, n in sorted(tc["classes_lt20_train"].items(), key=lambda kv: kv[1]))
            w(f"- {l}: clases con menos de 20 tokens en train: {rare}.")
    hom = {l: len(align_info[l]["form_filter"]["homofono"]) for l in langs}
    w("- El filtro de homófonos (se queda la forma más frecuente) pesa distinto por idioma: "
      + ", ".join(f"{l} {hom[l]}" for l in langs) + " formas descartadas. En francés son sobre todo flexiones que "
      "difieren sólo en letras mudas (autre/autres, avait/avais/avaient): el pool y el vocabulario quedan con menos "
      "letras mudas de las que tiene el francés escrito, así que su H(P|G) es una cota baja de la opacidad francesa. "
      "Es necesario para el juez de palabras (dos clases con el mismo audio no se pueden distinguir).")
    if "n_letters" in match_on:
        w("- La equiparación en n_letras y n_fonemas favorece, en inglés y francés, palabras con menos letras mudas: compará H del vocabulario con la del pool (tablas 2a y 2b).")
    else:
        w("- El número de letras no se equipara: las palabras de francés e inglés tienen más letras por fonema, como en el pool. Es parte de la opacidad que se mide, no un desbalance a corregir.")
    w("- La opacidad medida es la de las reglas de espeak-ng normalizadas; el cruce con WikiPron acota ese sesgo pero no lo elimina.")
    w("- H con contexto ±1/±2 está sesgada hacia abajo por la escasez de contextos (Miller–Madow no alcanza); sirve para ordenar, no como valor absoluto.")
    w("")
    return "\n".join(lines) + "\n"


def order_report(opacity, langs) -> dict:
    out = {}
    for scope in ("pool", "vocab"):
        for kind in ("type", "token"):
            vals = {l: opacity["langs"][l]["scopes"][scope]["H_PG"][kind] for l in langs}
            order = sorted(langs, key=lambda l: vals[l]["value"])
            sep = all(vals[a]["ci"][1] < vals[b]["ci"][0] for a, b in zip(order, order[1:]))
            out[f"{scope}_{kind}"] = {"order": order, "ci_non_overlapping": sep,
                                      "matches_es_fr_en": order == ["es", "fr", "en"]}
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
