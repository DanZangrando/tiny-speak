"""Genera el audio de un idioma con Piper: palabras, pseudopalabras y cortes de fonema (F2).

Entrada (contrato con F1):
  data/lexicon/<lang>/vocab.tsv        word_id, word, phonemes, n_letters, n_phonemes, zipf, split
  data/lexicon/<lang>/pseudowords.tsv  pseudo_id, spelling, phonemes, n_letters, n_phonemes
  (phonemes = IPA normalizado separado por espacios, sin acento)
Voces: data/voices/registry.json (habilitadas, del idioma) menos las que fallan el filtro de
calidad (experiments/voices/quality.json). Una voz que no está en quality.json no pasa sin
filtro: la corrida se detiene (se evalúa con scripts/build_voice_registry.py) salvo
`--evaluate-missing`, que la mide en el momento con utils/piper_synth.evaluate_voice y la
descarta si no pasa; `--ignore-quality` saltea el filtro y queda en la procedencia.
Acento: utils/piper_synth.plan_stress (espeak de F1 sobre la grafía, regla de respaldo); la
fuente queda en `params.stress_source` de cada muestra y en el reporte, por tipo de unidad.
Procedencia: provenance_<run_id>.json por corrida en cada <lang>/<kind> (con run_id en cada
fila del índice), commit con `dirty` según `git status --porcelain` y diff stat, sha256 de
cada .onnx (cacheado por tamaño+mtime) y del .onnx.json.

Para cada unidad y voz: N variaciones (noise_scale, noise_w_scale, length_scale con semilla).
Las palabras de train además se cortan en fonemas (con todas las voces: `voice_role` en el
índice separa el test de hablante no visto) y en silencio inicial/final.
Escribe con utils/audio_store (data/audios/<lang>/{words,pseudowords,phonemes}/).
Validación por corrida (opcional, GPU si hay): error de límites contra wav2vec2 sobre una
muestra de palabras (`--validate-n`).

Ejemplo de prueba:
  .venv/bin/python scripts/generate_audio_piper.py --lang es \
      --vocab tests/fixtures/lexicon/es/vocab.tsv --pseudowords tests/fixtures/lexicon/es/pseudowords.tsv \
      --out-root /tmp/audios --variations 2 --max-voices 2 --limit 10 --validate-n 10
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.audio_store import AudioStore, clear, new_run_id, phoneme_unit_id  # noqa: E402
from utils.piper_synth import (  # noqa: E402
    DEFAULT_RANGES, QUALITY_THRESHOLDS, REGISTRY_PATH, STRESS_MODES, VOICES_DIR, PiperSynth,
    evaluate_voice, extract_cut, is_quiet, load_registry, plan_cuts, plan_stress, sample_variations, voices_for,
)
from utils.provenance import git_info, package_versions, voice_files  # noqa: E402

QUALITY_PATH = ROOT / "experiments" / "voices" / "quality.json"


def read_tsv(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_commit() -> dict:
    """Commit con `dirty` según `git status --porcelain` (preparados, sin preparar y sin
    seguimiento) y el diff stat contra HEAD."""
    return git_info(ROOT)


def versions() -> dict:
    return package_versions(("piper-tts", "onnxruntime", "numpy", "soundfile"))


def load_units_voice(lang: str, path: str | None) -> str | None:
    """Voz de espeak de F1 (campo `voice` de units.json), para el acento."""
    p = Path(path) if path else ROOT / "data" / "lexicon" / lang / "units.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf8")).get("voice")


def load_units_map(lang: str, path: str | None) -> dict | None:
    """Mapa fonema → id ASCII de data/lexicon/<lang>/units.json.

    Acepta `phonemes` como lista [{"id", "ipa", ...}] (formato de F1) o como dict {ipa: id}."""
    p = Path(path) if path else ROOT / "data" / "lexicon" / lang / "units.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf8"))
    m = d.get("phonemes") if isinstance(d, dict) else None
    if isinstance(m, list) and all(isinstance(x, dict) and "id" in x and "ipa" in x for x in m):
        m = {x["ipa"]: x["id"] for x in m}
    if isinstance(m, dict) and all(isinstance(v, str) for v in m.values()):
        return m
    print(f"aviso: {p} no trae 'phonemes' como [{{id, ipa}}] o {{ipa: id}}; uso ids ph_<hex>", file=sys.stderr)
    return None


class QualityMissing(RuntimeError):
    pass


def filter_by_quality(vs, quality: dict | None, evaluate=None):
    """Aplica el filtro de calidad. `quality`: contenido de quality.json (None = no existe).

    Una voz sin fila en quality.json no pasa sin filtro: con `evaluate` (función voz → fila
    {pass, reasons, ...}) se mide en el momento; sin ella, QualityMissing.
    Devuelve (voces que pasan, descartadas, evaluadas en el momento)."""
    q = {r["voice_id"]: r for r in (quality or {}).get("voces", [])}
    keep, rejected, evaluated = [], [], []
    missing = [v.voice_id for v in vs if v.voice_id not in q]
    if missing and evaluate is None:
        raise QualityMissing(f"voces sin evaluar en quality.json: {missing}. Correr "
                             "scripts/build_voice_registry.py o usar --evaluate-missing.")
    for v in vs:
        r = q.get(v.voice_id)
        if r is None:
            r = evaluate(v)
            evaluated.append(r)
        if r["pass"]:
            keep.append(v)
        else:
            rejected.append({"voice_id": v.voice_id, "reasons": r["reasons"]})
    return keep, rejected, evaluated


def select_voices(lang, args, synth=None):
    reg = load_registry(args.registry)
    vs = voices_for(lang, registry=reg)
    roles = set(args.roles.split(","))
    vs = [v for v in vs if v.role in roles]
    if args.voices:
        want = set(args.voices.split(","))
        vs = [v for v in vs if v.voice_id in want]
    rejected, evaluated = [], []
    if not args.ignore_quality:
        qpath = Path(args.quality)
        quality = json.loads(qpath.read_text()) if qpath.exists() else None
        evaluate = None
        if args.evaluate_missing:
            synth = synth or PiperSynth(args.voices_dir)
            evaluate = lambda v: evaluate_voice(synth, v)  # noqa: E731
        try:
            vs, rejected, evaluated = filter_by_quality(vs, quality, evaluate)
        except QualityMissing as e:
            sys.exit(str(e))
    if args.max_voices:
        vs = vs[: args.max_voices]
    return vs, rejected, evaluated


def stats(xs):
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, float)
    return {"n": int(a.size), "min": round(float(a.min()), 1), "mediana": round(float(np.median(a)), 1),
            "p95": round(float(np.percentile(a, 95)), 1), "max": round(float(a.max()), 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, choices=["es", "fr", "en"])
    ap.add_argument("--vocab", help="vocab.tsv (defecto data/lexicon/<lang>/vocab.tsv)")
    ap.add_argument("--pseudowords", help="pseudowords.tsv (defecto data/lexicon/<lang>/pseudowords.tsv)")
    ap.add_argument("--out-root", default=str(ROOT / "data" / "audios"))
    ap.add_argument("--registry", default=str(REGISTRY_PATH))
    ap.add_argument("--quality", default=str(QUALITY_PATH))
    ap.add_argument("--ignore-quality", action="store_true",
                    help="no aplicar el filtro de calidad (queda en la procedencia)")
    ap.add_argument("--evaluate-missing", action="store_true",
                    help="medir en el momento las voces que no están en quality.json")
    ap.add_argument("--run-id", help="id de la corrida (defecto: fecha y hora)")
    ap.add_argument("--voices-dir", default=str(VOICES_DIR))
    ap.add_argument("--roles", default="train,test")
    ap.add_argument("--voices", help="lista de voice_id separados por coma")
    ap.add_argument("--max-voices", type=int, default=0, help="usar sólo las primeras N voces (pruebas)")
    ap.add_argument("--variations", type=int, default=5, help="variaciones por voz y unidad")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-scale", type=float, nargs=2, default=DEFAULT_RANGES["noise_scale"],
                    help="rango, como factor del valor por defecto de la voz")
    ap.add_argument("--noise-w-scale", type=float, nargs=2, default=DEFAULT_RANGES["noise_w_scale"],
                    help="rango, como factor del valor por defecto de la voz")
    ap.add_argument("--length-scale", type=float, nargs=2, default=DEFAULT_RANGES["length_scale"],
                    help="rango absoluto")
    ap.add_argument("--stress", choices=STRESS_MODES, default="espeak")
    ap.add_argument("--margin-ms", type=float, default=20.0)
    ap.add_argument("--min-dur-ms", type=float, default=60.0)
    ap.add_argument("--pad-mode", choices=["ceros", "contexto"], default="ceros")
    ap.add_argument("--no-silence", action="store_true", help="no cortar la clase silencio")
    ap.add_argument("--silence-max-ms", type=float, default=200.0)
    ap.add_argument("--silence-max-rel-db", type=float, default=-25.0,
                    help="un corte de silencio se descarta si no está este nivel por debajo de la palabra")
    ap.add_argument("--units-json", help="mapa de ids de fonema (defecto data/lexicon/<lang>/units.json)")
    ap.add_argument("--limit", type=int, default=0, help="sólo las primeras N palabras y N pseudopalabras")
    ap.add_argument("--kinds", default="words,pseudowords")
    ap.add_argument("--words-kind", default="words", help="carpeta de las palabras (pool_words para el pool extra)")
    ap.add_argument("--phonemes-kind", default="phonemes", help="carpeta de los cortes (phonemes_pool para el pool extra)")
    ap.add_argument("--cut-splits", default="train", help="particiones cuyas palabras se cortan en fonemas")
    ap.add_argument("--cut-labels", default=None,
                    help="cortar sólo estos fonemas (separados por coma); sin silencios. Defecto: todos")
    ap.add_argument("--clear", action="store_true", help="borrar <lang>/<kind> antes de escribir")
    ap.add_argument("--validate-n", type=int, default=20, help="palabras para validar con wav2vec2 (0 = no)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    lang = args.lang
    t0 = time.time()
    vocab_path = Path(args.vocab or ROOT / "data" / "lexicon" / lang / "vocab.tsv")
    pseudo_path = Path(args.pseudowords or ROOT / "data" / "lexicon" / lang / "pseudowords.tsv")
    kinds = args.kinds.split(",")
    words = read_tsv(vocab_path) if "words" in kinds else []
    pseudos = read_tsv(pseudo_path) if "pseudowords" in kinds and pseudo_path.exists() else []
    if args.limit:
        words, pseudos = words[: args.limit], pseudos[: args.limit]

    synth = PiperSynth(args.voices_dir)
    voices, rejected, evaluated = select_voices(lang, args, synth)
    if not voices:
        sys.exit(f"no hay voces habilitadas para {lang}")
    print(f"[{lang}] voces: {[v.voice_id for v in voices]}; descartadas por calidad: {rejected}"
          f"{'; evaluadas en el momento: ' + str([r['voice_id'] for r in evaluated]) if evaluated else ''}")
    run_id = args.run_id or new_run_id()

    root = Path(args.out_root)
    if args.clear:
        out_kind = {"words": args.words_kind, "pseudowords": "pseudowords"}
        for k in [out_kind[k] for k in kinds] + ([args.phonemes_kind] if "words" in kinds else []):
            clear(root, lang, k)
    cut_splits = set(args.cut_splits.split(","))
    cut_labels = set(args.cut_labels.split(",")) if args.cut_labels else None
    units_map = load_units_map(lang, args.units_json)
    espeak_voice = load_units_voice(lang, args.units_json)
    ranges = {"noise_scale": tuple(args.noise_scale), "noise_w_scale": tuple(args.noise_w_scale),
              "length_scale": tuple(args.length_scale)}

    rng = np.random.default_rng(args.seed)
    val_ids = set()
    if args.validate_n and words:
        idx = rng.choice(len(words), size=min(args.validate_n, len(words)), replace=False)
        val_ids = {words[i]["word_id"] for i in idx}
    val_items = []

    report = {"durations_ms": defaultdict(list), "cuts_por_clase": Counter(), "cuts_padded": Counter(),
              "sin_alineacion": [], "stress_source": defaultdict(Counter), "stress_detail": defaultdict(Counter),
              "stress_regla": defaultdict(list), "errores": [],
              "silencios_descartados": 0, "silencio_inicial_largo": []}
    st_ph = AudioStore(root, lang, args.phonemes_kind, run_id) if "words" in kinds else None

    def process(kind, unit_id, spelling, phon, split, store):
        units = phon.split()
        # el acento no depende de la voz: sale del espeak de F1 sobre la grafía (o de la regla)
        sp = plan_stress(units, lang, args.stress, spelling, espeak_voice)
        stress_idx, src = sp.index, sp.source
        report["stress_source"][kind][src] += 1
        report["stress_detail"][kind][sp.detail] += 1
        if src == "regla":
            report["stress_regla"][kind].append(spelling)
        for v in voices:
            defaults = synth.defaults(v.model)
            for var in sample_variations(args.variations, args.seed, f"{lang}|{v.voice_id}|{unit_id}",
                                         defaults, ranges):
                try:
                    r = synth.synth_units(v, units, var, stress_idx, sp.mark)
                except ValueError as e:
                    report["errores"].append({"unit_id": unit_id, "voice": v.voice_id, "error": str(e)})
                    break
                sample = f"{v.slug}__v{var.k:02d}"
                params = {**var.as_dict(), "stress_index": stress_idx, "stress_mark": sp.mark,
                          "stress_source": src, "stress_detail": sp.detail, "piper_text": r.piper_text}
                store.add(unit_id, sample, r.audio, r.sr, label=spelling, voice=v.model, speaker=v.speaker_id,
                          voice_id=v.voice_id, split=split, voice_role=v.role, params=params)
                report["durations_ms"][kind].append(len(r.audio) / r.sr * 1000)
                if r.grouped is None:
                    report["sin_alineacion"].append(f"{kind}:{unit_id}:{sample}")
                    continue
                if r.grouped.lead_end / r.sr * 1000 > QUALITY_THRESHOLDS["lead_silence_ms"]:
                    report["silencio_inicial_largo"].append(f"{kind}:{unit_id}:{sample}")
                if kind == "words" and var.k == 0 and unit_id in val_ids:
                    val_items.append({"voice": v.voice_id, "unit_id": unit_id, "phonemes": units,
                                      "starts_ms": [s / r.sr * 1000 for _, s, _ in r.grouped.segments],
                                      "audio": r.audio, "sr": r.sr})
                if kind != "words" or split not in cut_splits:
                    continue
                cuts = plan_cuts(r.grouped, r.sr, labels=units, margin_ms=args.margin_ms,
                                 min_dur_ms=args.min_dur_ms, pad_mode=args.pad_mode,
                                 include_silence=not args.no_silence and cut_labels is None,
                                 silence_max_ms=args.silence_max_ms)
                if cut_labels is not None:
                    cuts = [c for c in cuts if c.label in cut_labels]
                for c in cuts:
                    pos = {-1: "ini", -2: "fin"}.get(c.index, f"{c.index:02d}")
                    seg = extract_cut(r.audio, c)
                    if c.cls == "silencio" and not is_quiet(seg, r.audio, args.silence_max_rel_db):
                        report["silencios_descartados"] += 1
                        continue
                    ms = lambda n: n / r.sr * 1000  # noqa: E731
                    st_ph.add(phoneme_unit_id(c.label, units_map), f"{unit_id}__{sample}__{pos}", seg, r.sr,
                              label=c.label, voice=v.model, speaker=v.speaker_id, voice_id=v.voice_id, split=split,
                              voice_role=v.role, start_ms=ms(c.start), end_ms=ms(c.end),
                              source_sample=f"{unit_id}/{sample}",
                              params={**var.as_dict(), "class": c.cls, "core_start_ms": round(ms(c.core_start), 2),
                                      "core_end_ms": round(ms(c.core_end), 2), "pad_left": c.pad_left,
                                      "pad_right": c.pad_right, "position": c.index})
                    report["cuts_por_clase"][c.cls] += 1
                    report["durations_ms"]["phonemes_core"].append(ms(c.core_end - c.core_start))
                    report["durations_ms"]["phonemes_cut"].append(len(seg) / r.sr * 1000)
                    if c.pad_left or c.pad_right:
                        report["cuts_padded"][c.cls] += 1

    stores = {}
    if words:
        stores["words"] = AudioStore(root, lang, args.words_kind, run_id)
        for w in words:
            process("words", w["word_id"], w["word"], w["phonemes"], w["split"], stores["words"])
    if pseudos:
        stores["pseudowords"] = AudioStore(root, lang, "pseudowords", run_id)
        for p in pseudos:
            process("pseudowords", p["pseudo_id"], p["spelling"], p["phonemes"], "pseudo", stores["pseudowords"])
    if st_ph is not None:
        stores["phonemes"] = st_ph

    validation = None
    if val_items:
        from utils.alignment_check import run_check

        tv = time.time()
        validation = run_check(val_items, device=args.device)
        validation["segundos"] = round(time.time() - tv, 1)
        (root / lang / args.words_kind).mkdir(parents=True, exist_ok=True)
        (root / lang / args.words_kind / "alignment_check.json").write_text(
            json.dumps(validation, ensure_ascii=False, indent=1))

    inputs = {"vocab": {"path": str(vocab_path), "sha256": sha256(vocab_path)} if words else None,
              "pseudowords": {"path": str(pseudo_path), "sha256": sha256(pseudo_path)} if pseudos else None,
              "registry": {"path": args.registry, "sha256": sha256(args.registry)},
              "quality": {"path": args.quality, "sha256": sha256(args.quality)} if Path(args.quality).exists() else None,
              "voices": voice_files(args.voices_dir, {v.model for v in voices})}
    params = {k: v for k, v in vars(args).items()}
    params["ranges"] = ranges
    summary = {
        "lang": lang, "segundos": round(time.time() - t0, 1),
        "run_id": run_id, "voces": [v.voice_id for v in voices], "voces_descartadas": rejected,
        "voces_evaluadas_en_el_momento": evaluated, "filtro_de_calidad": not args.ignore_quality,
        "n_words": len(words), "n_pseudowords": len(pseudos),
        "durations_ms": {k: stats(v) for k, v in report["durations_ms"].items()},
        "cuts_por_clase": dict(report["cuts_por_clase"]), "cuts_con_relleno": dict(report["cuts_padded"]),
        "silencios_descartados_por_energia": report["silencios_descartados"],
        "silencio_inicial_largo": report["silencio_inicial_largo"],
        "sin_alineacion": report["sin_alineacion"],
        "stress_source": {k: dict(v) for k, v in report["stress_source"].items()},
        "stress_detail": {k: dict(v) for k, v in report["stress_detail"].items()},
        "stress_pct_espeak": {k: round(100 * v.get("espeak", 0) / max(1, sum(v.values())), 1)
                              for k, v in report["stress_source"].items()},
        "stress_regla": {k: v for k, v in report["stress_regla"].items()},
        "errores": report["errores"],
        "validacion": None if validation is None else {"summary": validation["summary"],
                                                        "n_items": validation["n_items"],
                                                        "n_skipped": validation["n_skipped"],
                                                        "segundos": validation["segundos"]},
    }
    g = git_commit()
    prov = {"created": datetime.now().isoformat(timespec="seconds"), "run_id": run_id,
            "commit": g["commit"], "dirty": g["dirty"], "git_status": g["status"], "diff_stat": g["diff_stat"],
            "script": "scripts/generate_audio_piper.py", "argv": sys.argv[1:], "params": params,
            "seed": args.seed, "versions": versions(), "inputs": inputs,
            "quality_thresholds": QUALITY_THRESHOLDS,
            "espeak_voice_acento": espeak_voice,
            "convenciones": {"acento": "ver utils/piper_synth.STRESS_MODES",
                             "oclusiva": "cierre + explosión (segmento de Piper entero)",
                             "margen_ms": args.margin_ms, "duracion_min_ms": args.min_dur_ms,
                             "relleno": args.pad_mode,
                             "audio_no_bit_a_bit": "onnxruntime sortea el ruido de VITS sin semilla; "
                                                   "lo reproducible son los parámetros"},
            "summary": summary}
    for st in stores.values():
        st.save_index()
        st.write_provenance(prov)
    (root / lang).mkdir(parents=True, exist_ok=True)
    name = "report" if args.words_kind == "words" else f"report_{args.words_kind}"
    (root / lang / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    (root / lang / f"{name}_{run_id}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


if __name__ == "__main__":
    main()
