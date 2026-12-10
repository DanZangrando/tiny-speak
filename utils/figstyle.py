"""Estilo de las figuras del paper (scripts/paper_figures.py).

Un solo lugar para la tipografía, los colores y las marcas, para que todas las figuras se lean como
un sistema. Sigue la guía de visualización del proyecto:
- tipografía sans (Lato) frente a la serif del texto; títulos alineados a la izquierda;
- ejes y grilla recesivos (línea fina, gris, sin marco); los datos son lo único fuerte;
- colores categóricos en orden fijo, validados para daltonismo (todos los pares, hasta 3 series;
  pares adyacentes, hasta 6), siempre con etiqueta directa o leyenda, nunca sólo color;
- el texto nunca lleva el color de la serie; el color va en la marca de al lado;
- líneas de 2 px, puntos con anillo blanco, rellenos al ~10 %, 2 px de separación entre barras.

Paletas validadas con la herramienta de la guía (validate_palette.js, modo claro):
  IDIOMA      es azul, fr naranja, en aguamarina        todos los pares: CVD ΔE ≥ 9,2
  CONDICION   oráculo aguamarina, regla amarillo, lectura violeta   todos los pares: CVD ΔE ≥ 9,1
  CLASE       seis clases de sonido, en el orden de la paleta    pares adyacentes: CVD ΔE ≥ 9,1
"""
from __future__ import annotations

import matplotlib as mpl

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e0"
SURFACE = "#ffffff"
WASH = "#f4f3ef"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")

LANG = {"es": BLUE, "fr": ORANGE, "en": AQUA}
LANG_NAME = {"es": "Español", "fr": "Francés", "en": "Inglés"}
COND = {"oraculo": AQUA, "regla": YELLOW, "lectura": VIOLET}
COND_NAME = {"oraculo": "Oráculo", "regla": "Regla", "lectura": "Lectura"}
SOURCE = {"Piper": VIOLET, "MSWC": "#3a3936"}  # fuera de la paleta de clases: no se confunde con ninguna

# Clases de sonido, plegadas a seis (más de seis colores no se distinguen)
CLASS_ORDER = ["vocal", "oclusiva", "fricativa", "nasal", "líquida y aprox.", "silencio"]
CLASS = dict(zip(CLASS_ORDER, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#9a9993"]))


def fold_class(c: str) -> str:
    """Clase amplia (de utils.phon_features.broad_class o utils.piper_synth.phone_class) → una de seis."""
    c = (c or "").lower()
    if c.startswith("vocal") or c == "diptongo":
        return "vocal"
    if c in ("oclusiva", "africada"):
        return "oclusiva"
    if c == "fricativa":
        return "fricativa"
    if c == "nasal":
        return "nasal"
    if c in ("sil", "silencio"):
        return "silencio"
    return "líquida y aprox."  # lateral, vibrante, aproximante, líquida, semivocal, otra


def apply() -> None:
    mpl.rcParams.update({
        "font.family": ["Lato", "Noto Sans", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "axes.labelsize": 8.5,
        "axes.labelcolor": INK2,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.facecolor": SURFACE,
        "axes.prop_cycle": mpl.cycler(color=[BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]),
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 4,
        "ytick.major.pad": 4,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.handlelength": 1.2,
        "figure.facecolor": SURFACE,
        "figure.dpi": 110,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "svg.fonttype": "path",  # texto como trazos: se ve igual en cualquier máquina
        "image.interpolation": "nearest",
    })


def dot(ax, x, y, color, s=36, z=3, **kw):
    """Punto con anillo del color de la superficie (se lee aunque se superponga)."""
    return ax.scatter(x, y, s=s, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=z, **kw)


def label(ax, x, y, text, color=INK, size=8.5, weight="normal", **kw):
    kw.setdefault("va", "center")
    return ax.text(x, y, text, color=color, fontsize=size, fontweight=weight, **kw)


def subtitle(ax, text):
    """Línea gris bajo el título del panel (sube el título para dejarle lugar)."""
    ax.set_title(ax.get_title(loc="left"), loc="left", pad=19)
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                fontsize=8, color=INK2, va="bottom", ha="left")


def key(fig_or_ax, items, loc="upper left", ncol=None, **kw):
    """Leyenda de puntos de color con texto en tinta (no en el color de la serie)."""
    import matplotlib.lines as mlines

    handles = [mlines.Line2D([], [], marker="o", ls="", markersize=6.5, markerfacecolor=c, markeredgecolor=SURFACE,
                             markeredgewidth=0.8, label=n) for n, c in items]
    return fig_or_ax.legend(handles=handles, loc=loc, ncol=ncol or len(items), handletextpad=0.3,
                            columnspacing=1.2, labelcolor=INK2, **kw)


def clean_xy(ax):
    """Panel sin ejes (proyecciones 2D: las coordenadas no tienen unidades)."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor(WASH)


def save(fig, path):
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".svg"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
