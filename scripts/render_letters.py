"""Imágenes de letras sueltas para TinyEyes (paso 2).

- Letras: la unión de ``units.json["letters"]`` de es, fr y en, en minúscula y una por imagen
  (sin dígrafos: «eau» son tres letras). Cada idioma usa sólo sus letras al entrenar.
- Fuentes del sistema agrupadas por DISEÑO: los clones métricos (Liberation Sans, Nimbus Sans,
  FreeSans) son un mismo grupo, para que una fuente "no vista" no tenga un gemelo en train.
- Partición por grupo, con semilla: test = 1 grupo serif + 1 sans; val = otro serif + otro sans;
  el resto, train. Así la prueba mide letras en un diseño de fuente que TinyEyes nunca vio.
- Variabilidad por imagen (semilla por imagen): archivo de la familia (regular, itálica, negrita),
  tamaño, rotación, desplazamiento y un poco de ruido. Balance: la misma cantidad de imágenes por
  letra en cada grupo (uniforme por letra, decisión del 2026-12-04).
- Un grupo entra sólo si todas sus fuentes tienen glifo para todas las letras (fontTools cmap).

Salida: data/visual/letters/<split>/<grupo>/<codepoint>_<k>.png (64×64, gris) e index.tsv,
manifest.json con la partición, parámetros, commit y sha256 de cada fuente.

Uso: .venv/bin/python scripts/render_letters.py [--per-letter-train 24 --per-letter-eval 12 --seed 0]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.provenance import git_info, sha256_file  # noqa: E402

D = "/usr/share/fonts/"
FONT_GROUPS = {  # grupo: (tipo, [archivos])
    "helvetica": ("sans", [D + "truetype/liberation/LiberationSans-Regular.ttf", D + "truetype/liberation/LiberationSans-Italic.ttf",
                           D + "truetype/liberation/LiberationSans-Bold.ttf", D + "opentype/urw-base35/NimbusSans-Regular.otf",
                           D + "truetype/freefont/FreeSans.ttf", D + "truetype/freefont/FreeSansOblique.ttf"]),
    "dejavu_sans": ("sans", [D + "truetype/dejavu/DejaVuSans.ttf", D + "truetype/dejavu/DejaVuSans-Oblique.ttf",
                             D + "truetype/dejavu/DejaVuSans-Bold.ttf"]),
    "avantgarde": ("sans", [D + "opentype/urw-base35/URWGothic-Book.otf", D + "opentype/urw-base35/URWGothic-BookOblique.otf",
                            D + "opentype/urw-base35/URWGothic-Demi.otf"]),
    "lato": ("sans", [D + "truetype/lato/Lato-Regular.ttf", D + "truetype/lato/Lato-Italic.ttf", D + "truetype/lato/Lato-Bold.ttf"]),
    "roboto": ("sans", [D + "truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
                        D + "truetype/roboto/unhinted/RobotoTTF/Roboto-Italic.ttf",
                        D + "truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf"]),
    "noto_sans": ("sans", [D + "truetype/noto/NotoSans-Regular.ttf", D + "truetype/noto/NotoSans-Italic.ttf",
                           D + "truetype/noto/NotoSans-Bold.ttf"]),
    "times": ("serif", [D + "truetype/liberation/LiberationSerif-Regular.ttf", D + "truetype/liberation/LiberationSerif-Italic.ttf",
                        D + "truetype/liberation/LiberationSerif-Bold.ttf", D + "opentype/urw-base35/NimbusRoman-Regular.otf",
                        D + "truetype/freefont/FreeSerif.ttf", D + "truetype/freefont/FreeSerifItalic.ttf"]),
    "dejavu_serif": ("serif", [D + "truetype/dejavu/DejaVuSerif.ttf", D + "truetype/dejavu/DejaVuSerif-Italic.ttf",
                               D + "truetype/dejavu/DejaVuSerif-Bold.ttf"]),
    "century": ("serif", [D + "opentype/urw-base35/C059-Roman.otf", D + "opentype/urw-base35/C059-Italic.otf",
                          D + "opentype/urw-base35/C059-Bold.otf"]),
    "palatino": ("serif", [D + "opentype/urw-base35/P052-Roman.otf", D + "opentype/urw-base35/P052-Italic.otf",
                           D + "opentype/urw-base35/P052-Bold.otf"]),
    "bookman": ("serif", [D + "opentype/urw-base35/URWBookman-Light.otf", D + "opentype/urw-base35/URWBookman-LightItalic.otf",
                          D + "opentype/urw-base35/URWBookman-Demi.otf"]),
    "noto_serif": ("serif", [D + "truetype/noto/NotoSerif-Regular.ttf", D + "truetype/noto/NotoSerif-Italic.ttf",
                             D + "truetype/noto/NotoSerif-Bold.ttf"]),
}
COLUMNS = ["file", "letter", "codepoint", "split", "group", "group_kind", "font", "size", "rotation", "dx", "dy",
           "noise", "seed"]


def letters_union(langs=("es", "fr", "en")) -> list[str]:
    s = set()
    for lang in langs:
        u = json.loads((ROOT / "data" / "lexicon" / lang / "units.json").read_text(encoding="utf8"))
        s |= {x["letter"] for x in u["letters"]}
    return sorted(s)


def covers(font: str, letters) -> list[str]:
    from fontTools.ttLib import TTFont

    cmap = TTFont(font, lazy=True).getBestCmap()
    return [c for c in letters if ord(c) not in cmap]


def split_groups(groups: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for kind in ("serif", "sans"):
        names = sorted(g for g, (k, _) in groups.items() if k == kind)
        order = [names[i] for i in rng.permutation(len(names))]
        out[order[0]], out[order[1]] = "test", "val"
        for g in order[2:]:
            out[g] = "train"
    return out


def render(letter, font_path, size, rotation, dx, dy, noise, rng, canvas=64):
    from PIL import Image, ImageDraw, ImageFont

    big = canvas * 2
    img = Image.new("L", (big, big), 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, size * 2)
    l, t, r, b = draw.textbbox((0, 0), letter, font=font)
    draw.text(((big - (r - l)) / 2 - l, (big - (b - t)) / 2 - t), letter, font=font, fill=0)
    img = img.rotate(rotation, resample=Image.BICUBIC, fillcolor=255, translate=(dx * 2, dy * 2))
    img = img.resize((canvas, canvas), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32)
    if noise > 0:
        a = np.clip(a + rng.normal(0, noise * 255, a.shape), 0, 255)
    return Image.fromarray(a.astype(np.uint8))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-letter-train", type=int, default=24, help="imágenes por letra y grupo de train")
    ap.add_argument("--per-letter-eval", type=int, default=12, help="imágenes por letra y grupo de val/test")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    g = git_info(ROOT)
    letters = letters_union()
    groups, dropped = {}, {}
    for name, (kind, files) in FONT_GROUPS.items():
        files = [f for f in files if Path(f).exists()]
        missing = {Path(f).name: covers(f, letters) for f in files}
        missing = {k: v for k, v in missing.items() if v}
        if not files or missing:
            dropped[name] = missing or "sin archivos"
            continue
        groups[name] = (kind, files)
    split = split_groups(groups, args.seed)
    from workspace import letters_dir, records_root

    out = letters_dir()
    if out.exists():
        raise SystemExit(f"ya existe {out}: borrarla a mano antes de regenerar")
    rows = []
    for gi, (name, (kind, files)) in enumerate(sorted(groups.items())):
        sp = split[name]
        n = args.per_letter_train if sp == "train" else args.per_letter_eval
        (out / sp / name).mkdir(parents=True)
        for li, letter in enumerate(letters):
            for k in range(n):
                s = args.seed * 1_000_003 + gi * 10_007 + li * 101 + k
                rng = np.random.default_rng(s)
                font = files[k % len(files)]
                p = {"size": int(rng.integers(28, 41)), "rotation": round(float(rng.uniform(-8, 8)), 2),
                     "dx": int(rng.integers(-4, 5)), "dy": int(rng.integers(-4, 5)),
                     "noise": round(float(rng.uniform(0, 0.05)), 3)}
                fn = f"{sp}/{name}/{ord(letter):04x}_{k:02d}.png"
                render(letter, font, rng=rng, **p).save(out / fn)
                rows.append({"file": fn, "letter": letter, "codepoint": f"{ord(letter):04x}", "split": sp, "group": name,
                             "group_kind": kind, "font": Path(font).name, **p, "seed": s})
    with (out / "index.tsv").open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    manifest = {"created": datetime.now().isoformat(timespec="seconds"), "script": "scripts/render_letters.py",
                "commit": g["commit"], "dirty": g["dirty"], "params": vars(args), "letters": letters,
                "split": {sp: sorted(k for k, v in split.items() if v == sp) for sp in ("train", "val", "test")},
                "groups": {k: {"kind": v[0], "fonts": {Path(f).name: sha256_file(f) for f in v[1]}} for k, v in groups.items()},
                "dropped_groups": dropped,
                "n_images": {sp: sum(r["split"] == sp for r in rows) for sp in ("train", "val", "test")}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    rec = records_root() / "letters"
    rec.mkdir(parents=True, exist_ok=True)
    (rec / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(json.dumps({k: manifest[k] for k in ("split", "dropped_groups", "n_images")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
