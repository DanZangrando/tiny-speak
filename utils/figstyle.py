"""Estilo de las figuras del paper (scripts/paper_figures.py) y su correspondencia con la app.

Un solo lugar para tamaño, tipografía, colores y marcas, para que todas las figuras se lean como un
sistema y coincidan con la app (skill tinyspeak-ui):
- se dibujan al tamaño en que se imprimen: el ancho de texto del paper (A4 con 20 mm de margen =
  170 mm = 6,7 pulgadas). Así la letra mide lo mismo en todas (7–9 pt) y el PDF no la achica;
- tipografía Noto Sans, la que usa la app para el IPA (cubre ʃ ʒ ɲ ʁ θ ð ɑ̃);
- fondo blanco; ejes y grilla recesivos; los datos son lo único fuerte;
- colores categóricos en orden fijo, validados para daltonismo con la herramienta de la guía de
  visualización (validate_palette.js, todos los pares), siempre con etiqueta directa o leyenda:
    IDIOMA     es #1f8a70, fr #7a5cc2, en #d9622b   (los de la app: api/states.py LANGUAGE_COLORS)
    CONDICION  oráculo #d9622b, regla #4a5bc4, lectura #1f8a70
               (nunca en la misma figura que los idiomas coloreados)
    CLASE      seis clases de sonido (pares adyacentes)
- el espectrograma usa la misma escala de color que la app (web/components/melspec.ts).
"""
from __future__ import annotations

import matplotlib as mpl

WIDTH = 6.7  # pulgadas: el ancho del texto del paper

INK = "#1a1c24"
INK2 = "#5b6070"
MUTED = "#9aa0b2"
GRID = "#e6e4de"
SURFACE = "#ffffff"
OK_BG, BAD_BG = "#e3f4ec", "#fbe4e3"

LANG = {"es": "#1f8a70", "fr": "#7a5cc2", "en": "#d9622b"}
LANG_NAME = {"es": "Español", "fr": "Francés", "en": "Inglés"}
COND = {"oraculo": "#d9622b", "regla": "#4a5bc4", "lectura": "#1f8a70"}
COND_NAME = {"oraculo": "Oráculo", "regla": "Regla", "lectura": "Lectura"}
SOURCE = {"Piper": "#4a5bc4", "MSWC": "#2f2e2b"}  # MSWC en tinta: no se confunde con ninguna clase de sonido
SOURCE_NAME = {"Piper": "Piper (voces sintéticas)", "MSWC": "MSWC (hablantes reales)"}

CLASS_ORDER = ["vocal", "oclusiva", "fricativa", "nasal", "líquida y aprox.", "silencio"]
CLASS = dict(zip(CLASS_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#9aa0b2"]))

SPECTRO = ["#14112b", "#2b2470", "#4a5bc4", "#1f8a70", "#c9d86b", "#fff6dc"]


def fold_class(c: str) -> str:
    """Clase amplia (utils.phon_features.broad_class o utils.piper_synth.phone_class) → una de seis."""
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
    return "líquida y aprox."


def apply() -> None:
    mpl.rcParams.update({
        "font.family": ["Noto Sans", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 5,
        "axes.labelsize": 7.5,
        "axes.labelcolor": INK2,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.facecolor": SURFACE,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "lines.linewidth": 1.4,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 7.2,
        "legend.handlelength": 1.0,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.2,
        "figure.facecolor": SURFACE,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.04,
        "figure.constrained_layout.w_pad": 0.04,
        "savefig.facecolor": SURFACE,
        "svg.fonttype": "path",
        "image.interpolation": "nearest",
    })


def fig(h, ncols=1, nrows=1, **kw):
    import matplotlib.pyplot as plt

    return plt.subplots(nrows, ncols, figsize=(WIDTH, h), **kw)


def dot(ax, x, y, color, s=22, z=3, **kw):
    """Punto con anillo blanco (se lee aunque se superponga)."""
    return ax.scatter(x, y, s=s, color=color, edgecolor=SURFACE, linewidth=0.8, zorder=z, **kw)


def label(ax, x, y, text, color=INK, size=7.2, weight="normal", **kw):
    kw.setdefault("va", "center")
    return ax.text(x, y, text, color=color, fontsize=size, fontweight=weight, **kw)


def title(ax, text, sub=None):
    """Título del panel y, debajo, una línea gris que dice qué se muestra (alineados al eje)."""
    ax.set_title(text + ("\n" if sub else ""), loc="left", pad=4)
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                    fontsize=6.8, color=INK2, va="bottom", ha="left")


def key(where, items, loc="upper left", ncol=None, **kw):
    """Leyenda de puntos de color; el texto va en tinta, no en el color de la serie."""
    import matplotlib.lines as mlines

    handles = [mlines.Line2D([], [], marker="o", ls="", markersize=5, markerfacecolor=c, markeredgecolor=SURFACE,
                             markeredgewidth=0.6, label=n) for n, c in items]
    return where.legend(handles=handles, loc=loc, ncol=ncol or len(items), labelcolor=INK2, **kw)


def frame(ax, xlabel=None, ylabel=None):
    """Panel de una proyección: marco fino, sin números (las coordenadas no tienen unidades), ejes rotulados."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(GRID)
        s.set_linewidth(0.6)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=2)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=2)


def comma_axis(ax, axis="x", nd=None):
    """Números del eje con coma decimal (y signo menos tipográfico)."""
    from matplotlib.ticker import FuncFormatter

    def fmt(v, _):
        t = f"{v:g}" if nd is None else f"{v:.{nd}f}"
        return t.replace(".", ",").replace("-", "−")

    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(FuncFormatter(fmt))


def spectro_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("tinyspeak", SPECTRO)


def save(f, path):
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(path.with_suffix(".svg"))
    f.savefig(path.with_suffix(".png"), dpi=220)
