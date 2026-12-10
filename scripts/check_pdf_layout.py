"""Revisa el armado del PDF del paper: qué páginas quedan con mucho blanco al final.

Una figura o tabla que no entra en lo que queda de página salta a la siguiente y deja un hueco.
Para cada página se busca la última fila con contenido (sin contar el número de página) y se informa
qué fracción del alto útil queda vacía, junto con el comienzo de la página siguiente.

Uso: .venv/bin/python scripts/check_pdf_layout.py paper/paper.pdf [--umbral 0.2]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--umbral", type=float, default=0.2)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-r", "30", "-gray", "-png", args.pdf, f"{d}/p"], check=True)
        pages = sorted(Path(d).glob("p-*.png"))
        rows = []
        for k, f in enumerate(pages, 1):
            a = np.asarray(Image.open(f), dtype=float)
            h = a.shape[0]
            top, bottom = int(h * 0.074), int(h * 0.925)  # márgenes de 22 mm en A4; el número de página queda fuera
            ink = np.where((a[top:bottom] < 235).any(axis=1))[0]
            last = (ink.max() + 1) if len(ink) else 0
            empty = 1 - last / (bottom - top)
            nxt = subprocess.run(["pdftotext", "-f", str(k + 1), "-l", str(k + 1), "-layout", args.pdf, "-"],
                                 capture_output=True, text=True).stdout.strip().splitlines()
            head = next((l.strip() for l in nxt if l.strip()), "")[:70]
            rows.append((k, empty, head))
        bad = [r for r in rows if r[1] > args.umbral and r[0] < len(rows)]
        print(f"{len(rows)} páginas; {len(bad)} con más de {args.umbral:.0%} en blanco al final")
        for k, e, head in bad:
            print(f"  p{k:>2}: {e:.0%} en blanco · la siguiente empieza con: {head}")


if __name__ == "__main__":
    main()
