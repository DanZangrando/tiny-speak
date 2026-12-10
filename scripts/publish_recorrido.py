"""Datos de la página «Recorrido» (web/app/recorrido/): el trabajo resumido para presentarlo, con todo
lo que necesita dentro del repositorio para verse sin la API y sin data/ (el visor de la Mac).

Lee la corrida citable (corridas/EXP-002) y el preregistro, y escribe en web/public/recorrido/:
- datos.json: opacidad prerregistrada, reglas por letra (con cuántas veces suena cada letra de cada
  manera), jueces, TinyEyes, exactitud de TinyReader por condición, efecto ortográfico, curvas de
  validación promediadas y ejemplos de palabras de prueba leídas por el modelo;
- letras/<fuente>/<código>.png: cada letra de los tres idiomas en 4 fuentes de entrenamiento y las
  2 de prueba que TinyEyes nunca vio (copias de data/visual/letters/, nombres simples).

Uso:  .venv/bin/python scripts/publish_recorrido.py [--corrida EXP-002]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "public" / "recorrido"
LANGS = ["es", "fr", "en"]
FONTS = [("train", "helvetica"), ("train", "times"), ("train", "avantgarde"), ("train", "palatino"),
         ("test", "noto_sans"), ("test", "noto_serif")]
CONDS = ["oraculo", "regla", "lectura"]


def eps(ph: str) -> str:
    return "∅" if ph in ("ε", "") else ph.replace("+", " ")


def opacity_from_prereg() -> dict:
    """Tabla 2a del preregistro: H(P|G) por tipo [IC], H(G|P) y techo de Bayes, por idioma."""
    text = (ROOT / "PREREGISTRO.md").read_text(encoding="utf8")
    sec = text.split("## 2a.", 1)[1].split("## 2b.", 1)[0]
    out = {}
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] in LANGS and len(cells) >= 7 and "[" in cells[1]:
            m = re.match(r"([\d,]+) \[([\d,]+); ([\d,]+)\]", cells[1])
            f = lambda s: float(s.replace(",", "."))
            out[cells[0]] = {"hpg": f(m.group(1)), "ic": [f(m.group(2)), f(m.group(3))], "hgp": f(cells[3].split()[0]),
                             "techo": f(cells[6].split()[0])}
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] in LANGS and len(cells) == 8 and "[" not in cells[1]:
            out[cells[0]].update({"letras_mudas_pct": float(cells[5].replace(",", ".")),
                                  "igual_largo_pct": float(cells[7].replace(",", "."))})
    return out


def mean_sd(xs):
    return {"media": statistics.mean(xs), "de": statistics.stdev(xs) if len(xs) > 1 else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corrida", default="EXP-002")
    args = ap.parse_args()
    run = ROOT / "corridas" / args.corrida
    exp = run / "experiments"

    # letras: imágenes con nombres simples
    if OUT.exists():
        shutil.rmtree(OUT / "letras", ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    letters_dir = ROOT / "data" / "visual" / "letters"

    trans = json.loads((exp / "transparency" / "summary.json").read_text(encoding="utf8"))
    opac = opacity_from_prereg()
    seg_idx = json.loads((ROOT / "web" / "public" / "muestras" / "segmentacion" / "indice.json").read_text(encoding="utf8"))

    datos = {"corrida": args.corrida, "script": "scripts/publish_recorrido.py",
             "fuentes": [{"particion": s, "fuente": f} for s, f in FONTS], "idiomas": {}}
    all_letters: set[str] = set()
    for lang in LANGS:
        lr = json.loads((run / "lexicon" / lang / "letter_rules.json").read_text(encoding="utf8"))
        reglas = []
        for letra, r in sorted(lr["rules"].items()):
            n = r.get("n") or sum(r.get("counts", {}).values()) or 1
            counts = sorted(r.get("counts", {}).items(), key=lambda kv: -kv[1])
            reglas.append({"letra": letra, "cp": f"{ord(letra):04x}", "regla": [eps(p) for p in r["phonemes"]] or ["∅"],
                           "p": r["p"], "n": n,
                           "sonidos": [{"fonemas": eps(k), "n": v, "p": v / n} for k, v in counts[:6]]})
            all_letters.add(letra)
        summ = lr["summary"]["all"]

        # jueces y TinyEyes
        jw = json.loads((exp / "judges" / "words_eq3" / lang / "s0" / "test_report.json").read_text(encoding="utf8"))
        jp = json.loads((exp / "judges" / "phonemes_eq3" / lang / "s0" / "test_report.json").read_text(encoding="utf8"))
        ey = json.loads((exp / "eyes" / "rule" / lang / "s0" / "test_report.json").read_text(encoding="utf8"))

        # TinyReader: exactitud, efecto, curvas y palabras de prueba
        acc = {c: {"media": trans["accuracy"][c][lang]["mean"], "de": trans["accuracy"][c][lang]["sd"]} for c in CONDS}
        eff = trans["effect"][lang]
        curvas = {}
        per_word: dict[str, dict[str, list[float]]] = {}
        for c in CONDS:
            seeds = sorted((exp / "reader" / c / lang).glob("s*"))
            hist = []
            for s in seeds:
                rows = [json.loads(l) for l in (s / "history.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
                hist.append([r["val_judge_acc"] for r in rows if "val_judge_acc" in r])
                rep = json.loads((s / "test_report.json").read_text(encoding="utf8"))
                for w in rep["test"]["per_word"]:
                    per_word.setdefault(w["word_id"], {}).setdefault(c, []).append(w["judge_acc"])
            n_ep = min(len(h) for h in hist)
            curvas[c] = [round(statistics.mean(h[e] for h in hist), 4) for e in range(n_ep)]

        words = {w["word_id"]: w for w in lr["words"]}
        align = {}
        for line in (ROOT / "data" / "lexicon" / lang / "align.tsv").read_text(encoding="utf8").splitlines()[1:]:
            c = line.split("\t")
            if c[0]:
                align[c[0]] = [{"letra": a.split(":", 1)[0], "fonemas": [eps(p) for p in a.split(":", 1)[1].split()]}
                               for a in c[4].split("|")]
        ejemplos = []
        for wid, d in per_word.items():
            w = words.get(wid)
            if not w or "oraculo" not in d or "lectura" not in d:
                continue
            ejemplos.append({"word_id": wid, "palabra": w["word"], "fonemas": w["phonemes"],
                             "por_regla": [eps(p) for p in w["rule_reading"]], "distancia": w["repair_distance"],
                             "alineacion": align.get(wid, []),
                             "oraculo": statistics.mean(d["oraculo"]), "lectura": statistics.mean(d["lectura"])})
        # bien leídas aunque haya que reparar, y las que pierde la ortografía (el oráculo sí las lee)
        reparadas = sorted([e for e in ejemplos if e["distancia"] >= 1 and e["lectura"] >= 0.99 and e["oraculo"] >= 0.99],
                           key=lambda e: (-e["distancia"], e["palabra"]))[:4]
        exactas = sorted([e for e in ejemplos if e["distancia"] == 0 and e["lectura"] >= 0.99],
                         key=lambda e: (-len(e["palabra"]), e["palabra"]))[:2]
        perdidas = sorted([e for e in ejemplos if e["oraculo"] >= 0.8 and e["lectura"] <= 0.2],
                          key=lambda e: (e["lectura"] - e["oraculo"], e["palabra"]))[:4]

        # audios: palabras de la muestra de segmentación (en el repositorio)
        audio = []
        for w in seg_idx["idiomas"][lang]["palabras"][:8]:
            audio.append({"palabra": w["palabra"], "fonemas": w["fonemas"],
                          "muestras": [{k: m[k] for k in ("archivo", "fuente", "voz", "rol", "duracion_ms", "segmentos")}
                                       | ({"variacion": m["variacion"]} if "variacion" in m else {})
                                       for m in w["muestras"]]})

        datos["idiomas"][lang] = {
            "opacidad": opac[lang],
            "reglas": reglas,
            "lectura_por_regla": {"palabras_exactas_pct": summ["pct_exact_by_rule"],
                                  "distancia_media": summ["mean_repair_distance"]},
            "juez_palabras": {"kappa": jw["kappa"], "mswc": jw["per_source"]["mswc"]["accuracy"],
                              "piper": jw["per_source"]["piper"]["accuracy"], "clases": jw["data"]["n_classes"],
                              "n_train": jw["data"]["n"]["train"]},
            "juez_fonemas": {"kappa": jp["kappa"], "balanceada": jp["balanced_accuracy"],
                             "clases": jp["data"].get("n_classes"), "n_train": jp["data"]["n"]["train"]},
            "tinyeyes": {"letras_bien": ey["test"]["letter_accuracy"], "imagenes": ey["test"]["n_images"],
                         "mse": ey["test"]["mse"]},
            "tinyreader": {"exactitud": acc, "efecto": {"valor": eff["lectura_menos_oraculo"], "ic95": eff["ci95"]},
                           "curvas_validacion": curvas},
            "ejemplos": {"exactas": exactas, "reparadas": reparadas, "perdidas": perdidas},
            "audio": audio,
        }
    for k in ("fr_menos_es", "en_menos_es", "en_menos_fr"):
        if k in trans["effect"]:
            datos.setdefault("contrastes", {})[k] = {"valor": trans["effect"][k]["value"], "ic95": trans["effect"][k]["ci95"]}
    st = exp / "estadistica" / "summary.json"
    if st.exists():
        s = json.loads(st.read_text(encoding="utf8"))
        lrt = s.get("glmm", {}).get("lrt_interaccion")
        if lrt:
            datos["glmm_lrt"] = lrt

    # letras: 4 fuentes de entrenamiento y las 2 de prueba
    n = 0
    for split, font in FONTS:
        for letra in sorted(all_letters):
            src = letters_dir / split / font / f"{ord(letra):04x}_00.png"
            if src.exists():
                dst = OUT / "letras" / font / f"{ord(letra):04x}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                n += 1
    # esquemas dibujados del paper (figura 1: el modelo; figura 2: la vía auditiva), como archivos SVG
    html = (ROOT / "paper" / "paper.html").read_text(encoding="utf8")
    for fig_n, name in ((1, "modelo"), (2, "via_auditiva")):
        for m in re.finditer(r"<figure.*?</figure>", html, flags=re.S):
            f = m.group(0)
            if f"Figura {fig_n}." in f and "<svg" in f:
                svg = f[f.index("<svg"): f.rindex("</svg>") + 6]
                if "xmlns=" not in svg[:300]:
                    svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
                svg = svg.replace(">", '><style>text{font-family:"Noto Sans","Lato",Helvetica,Arial,sans-serif}</style>', 1)
                (OUT / f"{name}.svg").write_text(svg, encoding="utf8")
                break
    (OUT / "datos.json").write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"{OUT.relative_to(ROOT)}: datos.json y {n} imágenes de letras ({len(all_letters)} letras × {len(FONTS)} fuentes)")


if __name__ == "__main__":
    main()
