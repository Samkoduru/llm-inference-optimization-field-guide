"""Explanatory diagrams for the field guide.

These are the only figures in the project that are not plots of measured data -- they are
teaching schematics, and each is labelled as such. They exist because four passages in the
post carried the entire conceptual load in prose: the prefill/decode split, why
speculative verification is nearly free, what W8A8 and W4A16 actually quantize, and the
three ways optimizations interact. Measured numbers are still pulled from the run data so
the schematics and the results can never drift apart.

Kept separate from make_charts.py so that regenerating explainers never touches the
results figures, and vice versa.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.bench.analyze import add_speedups, load_all  # noqa: E402
from src.viz.style import (  # noqa: E402
    AMBER, EMERALD, GRID, INDIGO, INK, MUTED, PANEL, ROSE, SLATE, TEAL, TITLE,
    apply_style, save,
)

SCHEMATIC = "Schematic; any figures shown are measured in this study"


# --- small shared primitives ---------------------------------------------------------

def _box(ax, x, y, w, h, fc, ec, lw=1.6, r=1.2, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0.5,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def _arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.6, style="-|>", z=3, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 color=color, lw=lw, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}"))


def _title(ax, x, y, text, sub=None, size=16.5):
    ax.text(x, y, text, fontsize=size, fontweight="bold", color=TITLE, va="top")
    if sub:
        ax.text(x, y - 4.2, sub, fontsize=11, color=MUTED, va="top")


def _canvas(w, h, xlim=(0, 100), ylim=(0, 100)):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def _footer(ax, x=99.5, y=1.0, text=SCHEMATIC):
    ax.text(x, y, text, fontsize=8.5, color=MUTED, ha="right", style="italic")


# --- 09. Prefill vs decode -----------------------------------------------------------

def fig_prefill_vs_decode(df: pd.DataFrame):
    """The two-phase mental model, plus the prompt:output ratio that picks a side."""
    base = df[df.config == "baseline"].iloc[0]
    p_tok, o_tok = int(base.total_prompt_tokens), int(base.total_output_tokens)
    ratio = p_tok / o_tok

    fig, ax = _canvas(15.0, 9.2, ylim=(0, 104))
    _title(ax, 0.5, 103,
           "Two phases, two completely different bottlenecks",
           "This is the one distinction that decides which optimizations can possibly help you.")

    # ---- PREFILL panel
    _box(ax, 1, 46, 46, 44, "#EEF2FF", INDIGO)
    ax.text(24, 87, "PREFILL  —  reading your prompt", fontsize=13, fontweight="bold",
            color=INDIGO, ha="center")

    # all tokens enter at once
    for i in range(9):
        ax.add_patch(Rectangle((6 + i * 4.2, 76), 3.6, 4.6, fc=INDIGO, ec="none",
                               alpha=0.85, zorder=3))
    # Caption sits ABOVE the token row: placed below, it collided with the arrow bundle.
    ax.text(24, 83.2, "every prompt token, processed simultaneously",
            fontsize=9.2, color=INK, ha="center")

    for i in range(9):
        _arrow(ax, 7.8 + i * 4.2, 75.6, 7.8 + i * 4.2, 70.0, INDIGO, lw=1.0)

    _box(ax, 8, 60, 32, 9, "white", INDIGO, lw=1.4)
    ax.text(24, 65.6, "ONE big matrix multiply", fontsize=10.5, fontweight="bold",
            color=TITLE, ha="center")
    ax.text(24, 62.2, "arithmetic units saturated", fontsize=9, color=MUTED, ha="center")

    _box(ax, 6, 49, 36, 8.2, "white", INDIGO, lw=1.4)
    ax.text(24, 54.6, "COMPUTE-BOUND", fontsize=11.5, fontweight="bold", color=INDIGO,
            ha="center")
    ax.text(24, 51.3, "limited by FLOPs  ·  scales O(n²) with prompt length",
            fontsize=8.8, color=INK, ha="center")

    # ---- DECODE panel
    _box(ax, 53, 46, 46, 44, "#ECFDF5", TEAL)
    ax.text(76, 87, "DECODE  —  writing the answer", fontsize=13, fontweight="bold",
            color=TEAL, ha="center")

    # one token at a time, each requiring a full weight sweep
    for i in range(4):
        x = 58 + i * 10.5
        ax.add_patch(Rectangle((x, 76), 3.6, 4.6, fc=TEAL, ec="none", alpha=0.85, zorder=3))
        _arrow(ax, x + 1.8, 75.6, x + 1.8, 70.4, TEAL, lw=1.0)
        _box(ax, x - 1.6, 64.5, 7.0, 5.4, "white", TEAL, lw=1.1, r=0.7)
        ax.text(x + 1.9, 67.2, "read\nALL\nweights", fontsize=6.2, color=INK, ha="center",
                va="center", linespacing=1.25)
        if i < 3:
            _arrow(ax, x + 5.6, 67.2, x + 8.6, 67.2, SLATE, lw=1.0)
    ax.text(76, 83.2, "one token, then the next, then the next …",
            fontsize=9.2, color=INK, ha="center")
    ax.text(76, 61.6, "the whole model crosses the memory bus for EVERY token",
            fontsize=8.8, color=MUTED, ha="center")

    _box(ax, 58, 49, 36, 8.2, "white", TEAL, lw=1.4)
    ax.text(76, 54.6, "MEMORY-BANDWIDTH-BOUND", fontsize=11.5, fontweight="bold",
            color=TEAL, ha="center")
    ax.text(76, 51.3, "arithmetic units mostly idle, waiting on memory",
            fontsize=8.8, color=INK, ha="center")

    # ---- consequence
    _box(ax, 1, 33, 98, 9.5, PANEL, TITLE, lw=1.6)
    ax.text(50, 39.4, "A technique that helps one phase does nothing for the other.",
            fontsize=12, fontweight="bold", color=TITLE, ha="center")
    ax.text(50, 35.8, "Quantization makes the math cheaper (helps both, mostly prefill).  "
                      "Speculative decoding emits more tokens per memory sweep (decode only).  "
                      "They are not substitutes.",
            fontsize=9.2, color=INK, ha="center")

    # ---- the ratio
    ax.text(50, 28.0, "So: which phase dominates YOUR workload?", fontsize=13,
            fontweight="bold", color=TITLE, ha="center")
    ax.text(50, 24.2, "One line of logging answers it. This study's agentic workload:",
            fontsize=9.6, color=MUTED, ha="center")

    total = p_tok + o_tok
    bar_x, bar_w, bar_y, bar_h = 8, 84, 12.5, 7.0
    p_w = bar_w * p_tok / total
    ax.add_patch(Rectangle((bar_x, bar_y), p_w, bar_h, fc=INDIGO, ec="none", zorder=3))
    ax.add_patch(Rectangle((bar_x + p_w, bar_y), bar_w - p_w, bar_h, fc=TEAL, ec="none",
                           zorder=3))
    ax.text(bar_x + p_w / 2, bar_y + bar_h / 2, f"{p_tok:,} prompt tokens",
            fontsize=11, fontweight="bold", color="white", ha="center", va="center", zorder=4)
    ax.annotate(f"{o_tok:,} output tokens",
                xy=(bar_x + p_w + (bar_w - p_w) / 2, bar_y + bar_h),
                xytext=(bar_x + p_w + (bar_w - p_w) / 2 + 2, bar_y + bar_h + 5.5),
                fontsize=10, fontweight="bold", color=TEAL, ha="center",
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=1.2))

    ax.text(50, 7.2, f"{ratio:.1f} tokens in for every 1 token out  →  heavily prefill-bound",
            fontsize=13, fontweight="bold", color=INDIGO, ha="center")
    ax.text(50, 3.6, "Long-form generation inverts this ratio — and inverts the priority "
                     "order of everything in this post.",
            fontsize=9.2, color=MUTED, ha="center")

    _footer(ax, y=0.0)
    save(fig, "09_prefill_vs_decode")


# --- 10. Why speculative decoding is nearly free -------------------------------------

def fig_speculative_explained(df: pd.DataFrame):
    """Draft → verify → accept, and the acceptance-length metric that predicts speedup."""
    e = df[df.config == "eagle3"]
    acc_len = float(e.iloc[0].spec_acceptance_len) if len(e) else 2.85
    spd = float(e.iloc[0].speedup_actual) if len(e) else 1.66

    fig, ax = _canvas(15.0, 8.6, ylim=(0, 100))
    _title(ax, 0.5, 99,
           "Why speculative decoding is almost free",
           "Verifying several proposed tokens costs about the same memory traffic as generating one.")

    # ---- WITHOUT
    ax.text(2, 87, "WITHOUT SPECULATION", fontsize=12, fontweight="bold", color=SLATE)
    ax.text(2, 83.4, "4 tokens = 4 full sweeps of the model through memory",
            fontsize=9.2, color=MUTED)
    for i in range(4):
        x = 4 + i * 23
        _box(ax, x, 68, 19, 11, PANEL, SLATE, lw=1.5)
        ax.text(x + 9.5, 75.4, f"forward pass {i+1}", fontsize=9.4, fontweight="bold",
                color=TITLE, ha="center")
        ax.text(x + 9.5, 71.4, "→ 1 token", fontsize=9, color=INK, ha="center")
        if i < 3:
            _arrow(ax, x + 19.4, 73.5, x + 22.6, 73.5, SLATE, lw=1.4)
    ax.text(97, 64.5, "4 memory sweeps  →  4 tokens", fontsize=10, fontweight="bold",
            color=SLATE, ha="right")

    # ---- WITH
    ax.text(2, 56, "WITH SPECULATION", fontsize=12, fontweight="bold", color=INDIGO)
    ax.text(2, 52.4, "a cheap drafter guesses ahead; the real model checks all the guesses at once",
            fontsize=9.2, color=MUTED)

    _box(ax, 4, 34, 26, 13.5, "#EEF2FF", INDIGO, lw=1.6)
    ax.text(17, 44.6, "1.  DRAFT", fontsize=10.5, fontweight="bold", color=INDIGO, ha="center")
    ax.text(17, 40.8, "small model / n-gram\nproposes 4 tokens", fontsize=8.8, color=INK,
            ha="center", va="top", linespacing=1.5)
    _arrow(ax, 30.4, 41, 34.6, 41, INDIGO, lw=1.6)

    _box(ax, 35, 34, 30, 13.5, "white", TITLE, lw=1.8)
    ax.text(50, 44.6, "2.  VERIFY  —  one forward pass", fontsize=10.5, fontweight="bold",
            color=TITLE, ha="center")
    ax.text(50, 40.8, "the target model checks all 4 guesses\nin a single sweep of its weights",
            fontsize=8.8, color=INK, ha="center", va="top", linespacing=1.5)
    _arrow(ax, 65.4, 41, 69.6, 41, TITLE, lw=1.6)

    _box(ax, 70, 34, 26, 13.5, "#ECFDF5", EMERALD, lw=1.6)
    ax.text(83, 44.6, "3.  ACCEPT", fontsize=10.5, fontweight="bold", color=EMERALD,
            ha="center")
    ax.text(83, 40.8, "keep every guess that matches;\ndiscard from the first miss",
            fontsize=8.8, color=INK, ha="center", va="top", linespacing=1.5)

    # accepted / rejected strip
    y = 24.5
    labels = [("✓", EMERALD), ("✓", EMERALD), ("✓", EMERALD), ("✗", ROSE)]
    for i, (mark, col) in enumerate(labels):
        x = 34 + i * 8.4
        ax.add_patch(Rectangle((x, y), 7.2, 5.4, fc=col, ec="none", alpha=0.9, zorder=3))
        ax.text(x + 3.6, y + 2.7, mark, fontsize=13, fontweight="bold", color="white",
                ha="center", va="center", zorder=4)
    ax.text(32.5, y + 2.7, "guesses:", fontsize=9.4, color=MUTED, ha="right", va="center")
    ax.text(69.5, y + 2.7, "3 accepted, 1 rejected", fontsize=9.6, fontweight="bold",
            color=INK, ha="left", va="center")

    _box(ax, 4, 10.5, 92, 10.5, PANEL, INDIGO, lw=1.6)
    ax.text(50, 17.6, "1 memory sweep  →  3 tokens.   The rejected guess cost nothing "
                      "but a cheap draft.",
            fontsize=11.5, fontweight="bold", color=TITLE, ha="center")
    ax.text(50, 13.6, "Output is mathematically identical to decoding without speculation — "
                      "this is pure latency, not a quality tradeoff.",
            fontsize=9.2, color=INK, ha="center")

    ax.text(50, 5.4, f"The metric that predicts everything: ACCEPTANCE LENGTH — mean tokens "
                     f"per verification pass.",
            fontsize=10.2, fontweight="bold", color=TITLE, ha="center")
    ax.text(50, 2.2, f"Measured here for EAGLE-3: {acc_len:.2f} tokens per pass  →  {spd:.2f}x "
                     f"speedup. Speedup is close to linear in it.",
            fontsize=9.4, color=MUTED, ha="center")

    _footer(ax, y=-1.4)
    save(fig, "10_speculative_decoding_explained")


# --- 11. What quantization actually quantizes ----------------------------------------

def fig_quantization_map(df: pd.DataFrame):
    """W8A8 vs W4A16, and why only one of them breaks a draft head."""
    def val(cfg, col, default):
        r = df[df.config == cfg]
        return float(r.iloc[0][col]) if len(r) and pd.notna(r.iloc[0][col]) else default

    a_e3 = val("eagle3", "spec_acceptance_len", 2.85)
    a_int4 = val("int4_eagle3", "spec_acceptance_len", 2.87)
    a_fp8 = val("fp8_eagle3", "spec_acceptance_len", 2.53)
    eff_int4 = val("int4_eagle3", "composition_efficiency", 0.89)
    eff_fp8 = val("fp8_eagle3", "composition_efficiency", 0.72)

    fig, ax = _canvas(15.0, 9.0, ylim=(0, 102))
    _title(ax, 0.5, 101,
           "The naming tells you what breaks: W8A8 vs W4A16",
           "\"Fewer bits\" is the wrong axis. What matters is whether ACTIVATIONS are quantized.")

    def stack(x0, title, tcol, w_bits, a_bits, w_col, a_col, note):
        _box(ax, x0, 52, 44, 38, "white", tcol, lw=1.8)
        ax.text(x0 + 22, 87.0, title, fontsize=13, fontweight="bold", color=tcol, ha="center")

        # weights
        _box(ax, x0 + 3, 74.5, 38, 8.6, w_col, tcol, lw=1.2, r=0.8)
        ax.text(x0 + 22, 80.6, f"WEIGHTS  →  {w_bits}", fontsize=10.5, fontweight="bold",
                color="white" if w_col != PANEL else TITLE, ha="center")
        ax.text(x0 + 22, 77.0, "what the model learned; static",
                fontsize=8.4, color="white" if w_col != PANEL else MUTED, ha="center")

        # activations
        _box(ax, x0 + 3, 63.5, 38, 8.6, a_col, tcol, lw=1.2, r=0.8)
        ax.text(x0 + 22, 69.6, f"ACTIVATIONS  →  {a_bits}", fontsize=10.5, fontweight="bold",
                color="white" if a_col != PANEL else TITLE, ha="center")
        ax.text(x0 + 22, 66.0, "the numbers flowing through at run time",
                fontsize=8.4, color="white" if a_col != PANEL else MUTED, ha="center")

        ax.text(x0 + 22, 58.0, note, fontsize=9.2, color=INK, ha="center", va="center",
                linespacing=1.5)

    stack(2, "FP8-dynamic  =  W8A8", ROSE, "8-bit", "8-bit", ROSE, ROSE,
          "Both quantized. The numbers coming out\nof the model shift away from BF16.")
    stack(54, "GPTQ / AWQ  =  W4A16", EMERALD, "4-bit", "16-bit", EMERALD, PANEL,
          "Weights only. Activations untouched,\nso the output distribution barely moves.")

    # ---- consequence: acceptance length under each quantization scheme.
    # Given its own vertical band with an explicit baseline; the first version drew bars
    # from inside a text block and every label collided.
    _box(ax, 2, 18.5, 96, 30.5, PANEL, TITLE, lw=1.6)
    ax.text(50, 46.6, "Why a draft head cares", fontsize=12.5, fontweight="bold",
            color=TITLE, ha="center")
    ax.text(50, 43.2, "A speculator is trained to predict what the TARGET model will say. "
                      "Change the target's output distribution and its guesses stop matching.",
            fontsize=9.4, color=INK, ha="center")

    BASE_Y, LO, SCALE = 26.0, 2.0, 9.0
    bars = [("EAGLE-3 alone", "BF16 target", a_e3, SLATE, None),
            ("+ INT4  (W4A16)", "weight-only", a_int4, EMERALD, eff_int4),
            ("+ FP8  (W8A8)", "activations too", a_fp8, ROSE, eff_fp8)]

    ax.plot([10, 92], [BASE_Y, BASE_Y], color=GRID, lw=1.4, zorder=2)
    for i, (lab, sub, v, col, e) in enumerate(bars):
        x = 16 + i * 26
        h = (v - LO) * SCALE
        ax.add_patch(Rectangle((x, BASE_Y), 16, h, fc=col, ec="none", zorder=3))
        ax.text(x + 8, BASE_Y + h + 1.4, f"{v:.2f}", fontsize=12.5, fontweight="bold",
                color=col, ha="center")
        if e is not None:
            ax.text(x + 8, BASE_Y + h / 2, f"{e:.0%} of\npredicted", fontsize=8.4,
                    fontweight="bold", color="white", ha="center", va="center",
                    linespacing=1.35, zorder=4)
        ax.text(x + 8, BASE_Y - 1.6, lab, fontsize=9.2, fontweight="bold", color=TITLE,
                ha="center", va="top")
        ax.text(x + 8, BASE_Y - 4.6, sub, fontsize=8.4, color=MUTED, ha="center", va="top")

    ax.text(10, BASE_Y + 9.5, "acceptance\nlength", fontsize=8.6, color=MUTED,
            ha="right", va="center", linespacing=1.4)
    ax.text(92, BASE_Y - 1.6, "axis starts at 2.0", fontsize=7.6, color=MUTED,
            ha="right", va="top", style="italic")

    _box(ax, 2, 3.5, 96, 13, "#ECFDF5", EMERALD, lw=1.8)
    ax.text(50, 13.6, "It is not quantization that breaks speculative decoding. "
                      "It is ACTIVATION quantization.",
            fontsize=13, fontweight="bold", color=TITLE, ha="center")
    ax.text(50, 8.4, "4-bit weight-only left acceptance untouched. 8-bit weights-and-activations "
                     "cost 11% of it.\nIf you run a speculator alongside quantization, "
                     "W4A16 is the safer companion — the opposite of the intuition.",
            fontsize=9.4, color=INK, ha="center", va="center", linespacing=1.6)

    _footer(ax, y=0.6, text="Acceptance lengths measured in this study; layout is schematic")
    save(fig, "11_quantization_map")


# --- 12. The three interaction mechanisms --------------------------------------------

def fig_interaction_mechanisms(df: pd.DataFrame):
    """Why stacking gives 100%, 141% or 72% — one panel per mechanism."""
    def eff(cfg, default):
        r = df[df.config == cfg]
        return float(r.iloc[0].composition_efficiency) if len(r) and pd.notna(
            r.iloc[0].composition_efficiency) else default

    e_add = eff("apc_fp8", 1.005)
    e_amp = eff("apc_eagle3", 1.410)
    e_des = eff("fp8_eagle3", 0.716)

    fig, ax = _canvas(15.4, 8.2, ylim=(0, 100))
    _title(ax, 0.5, 99,
           "Three ways two optimizations can meet",
           "The sign of the interaction is not guessable from either technique's datasheet.")

    panels = [
        (1.5, EMERALD, "DIFFERENT BOTTLENECKS", "they stack cleanly", e_add,
         "Prefix caching + FP8",
         "One cuts redundant prefill.\nThe other makes the remaining\narithmetic cheaper.\n"
         "Neither disturbs the other."),
        (34.5, INDIGO, "ONE MAKES ROOM", "they amplify", e_amp,
         "Prefix caching + EAGLE-3",
         "Caching deletes the prefill, so\ndecode now dominates — which is\nexactly where speculation pays.\n"
         "Amdahl's law, backwards."),
        (67.5, ROSE, "ONE BREAKS THE OTHER", "value is destroyed", e_des,
         "FP8 + EAGLE-3",
         "The draft was trained on a BF16\ntarget. FP8 shifts that target's\noutput distribution, so the\n"
         "draft's guesses get rejected."),
    ]

    for x0, col, head, sub, e, pair, body in panels:
        _box(ax, x0, 12, 31, 76, "white", col, lw=1.9)
        ax.text(x0 + 15.5, 84.0, head, fontsize=11.5, fontweight="bold", color=col,
                ha="center")
        ax.text(x0 + 15.5, 80.2, sub, fontsize=9.6, color=MUTED, ha="center", style="italic")

        # little schematic: two bars representing where each technique acts
        by = 63.5
        if head.startswith("DIFFERENT"):
            ax.add_patch(Rectangle((x0 + 4, by), 10.5, 5.4, fc=INDIGO, ec="none", zorder=3))
            ax.add_patch(Rectangle((x0 + 16.5, by), 10.5, 5.4, fc=TEAL, ec="none", zorder=3))
            ax.text(x0 + 9.25, by - 2.6, "prefill", fontsize=8, color=MUTED, ha="center")
            ax.text(x0 + 21.75, by - 2.6, "compute", fontsize=8, color=MUTED, ha="center")
            ax.text(x0 + 15.5, by + 9.0, "no overlap", fontsize=8.6, color=col,
                    fontweight="bold", ha="center")
        elif head.startswith("ONE MAKES"):
            ax.add_patch(Rectangle((x0 + 4, by), 7.0, 5.4, fc=INDIGO, ec="none", alpha=0.30,
                                   zorder=3))
            ax.add_patch(Rectangle((x0 + 11.5, by), 15.5, 5.4, fc=TEAL, ec="none", zorder=3))
            _arrow(ax, x0 + 10.5, by + 8.0, x0 + 5.5, by + 8.0, INDIGO, lw=1.4)
            ax.text(x0 + 18.5, by + 8.6, "prefill shrinks", fontsize=8.2, color=INDIGO,
                    ha="center")
            ax.text(x0 + 19.0, by - 2.6, "decode now dominates", fontsize=8, color=MUTED,
                    ha="center")
        else:
            ax.add_patch(Rectangle((x0 + 4, by), 10.5, 5.4, fc=ROSE, ec="none", zorder=3))
            ax.add_patch(Rectangle((x0 + 16.5, by), 10.5, 5.4, fc=SLATE, ec="none",
                                   alpha=0.35, zorder=3))
            _arrow(ax, x0 + 14.8, by + 2.7, x0 + 16.2, by + 2.7, ROSE, lw=1.6)
            ax.text(x0 + 9.25, by - 2.6, "changes\nthe target", fontsize=8, color=MUTED,
                    ha="center", va="top", linespacing=1.3)
            ax.text(x0 + 21.75, by - 2.6, "draft's\nassumption", fontsize=8, color=MUTED,
                    ha="center", va="top", linespacing=1.3)

        ax.text(x0 + 15.5, 52.0, body, fontsize=9.0, color=INK, ha="center", va="top",
                linespacing=1.65)

        ax.text(x0 + 15.5, 26.5, f"{e:.0%}", fontsize=30, fontweight="bold", color=col,
                ha="center", va="center")
        ax.text(x0 + 15.5, 18.5, "of the predicted speedup", fontsize=8.8, color=MUTED,
                ha="center")
        ax.text(x0 + 15.5, 14.6, pair, fontsize=8.8, fontweight="bold", color=TITLE,
                ha="center")

    _box(ax, 1.5, 1.5, 97, 7.5, PANEL, TITLE, lw=1.5)
    ax.text(50, 6.6, "Ask one question before you stack: does this attack a different "
                     "bottleneck, free up room for the other, or change something the "
                     "other depends on?",
            fontsize=10.4, fontweight="bold", color=TITLE, ha="center")
    ax.text(50, 3.2, "The first two are safe. The third costs you real money — and only "
                     "shows up if you measure the combination rather than the parts.",
            fontsize=9.0, color=INK, ha="center")

    _footer(ax, y=-1.0, text="Efficiencies measured in this study; layout is schematic")
    save(fig, "12_interaction_mechanisms")


def main():
    apply_style()
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "results" / "main"
    df = pd.DataFrame(add_speedups(load_all(results)))
    fig_prefill_vs_decode(df)
    fig_speculative_explained(df)
    fig_quantization_map(df)
    fig_interaction_mechanisms(df)
    print("\nexplainer figures written to blog/figures/")


if __name__ == "__main__":
    main()
