"""Shared editorial chart style.

Carried over from the RLVR reasoning-effort project so the two posts read as one body of
work: light theme, CVD-safe indigo/teal/amber/rose categorical palette, 2x DPI for
retina and LinkedIn.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BG = "#FFFFFF"
PANEL = "#F8FAFC"
INK = "#1E293B"
TITLE = "#0F172A"
MUTED = "#64748B"
GRID = "#E7ECF2"

INDIGO = "#4F46E5"
TEAL = "#0D9488"
AMBER = "#D97706"
ROSE = "#E11D48"
EMERALD = "#059669"
SLATE = "#94A3B8"
OK = "#10B981"
NO = "#F1A0AE"

# Diverging scale for the composition-efficiency heatmap: rose = the stack under-delivers
# versus the product of its parts, emerald = it over-delivers, white = perfectly additive.
DIVERGING = [ROSE, "#F1A0AE", "#FFFFFF", "#7DD3B0", EMERALD]

FIG_DIR = "blog/figures"

FONT = "DejaVu Sans"
for _cand in ["Helvetica Neue", "Helvetica", "Arial"]:
    try:
        font_manager.findfont(_cand, fallback_to_default=False)
        FONT = _cand
        break
    except Exception:
        pass


def apply_style():
    plt.rcParams.update({
        "font.family": [FONT, "DejaVu Sans"],
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TITLE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    })


def clean(ax, xgrid=False, ygrid=True):
    ax.tick_params(length=0, labelsize=10)
    ax.grid(axis="x", visible=xgrid)
    ax.grid(axis="y", visible=ygrid)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def save(fig, name, fig_dir: str = FIG_DIR):
    os.makedirs(fig_dir, exist_ok=True)
    p = os.path.join(fig_dir, f"{name}.png")
    fig.savefig(p, bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("wrote", p)
    return p


def annotate_source(fig, text="Measured on Modal L40S · vLLM 0.26 · Qwen3-8B · Spider dev (n=80)"):
    """Every figure states where its numbers came from. Non-negotiable in this house."""
    fig.text(0.005, -0.02, text, fontsize=8, color=MUTED, ha="left", va="top")
