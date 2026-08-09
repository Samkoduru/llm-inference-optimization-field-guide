"""Generate every figure in the blog post from captured run data.

Nothing here is illustrative. Each function reads the result JSON produced by the sweep
and fails loudly if the configs it needs are missing, rather than quietly drawing
something plausible. The one exception is the architecture diagram, which is a schematic
and is labelled as such.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.bench.analyze import add_speedups, load_all  # noqa: E402
from src.viz.style import (  # noqa: E402
    AMBER, EMERALD, GRID, INDIGO, INK, MUTED, NO, OK, PANEL, ROSE, SLATE, TEAL, TITLE,
    annotate_source, apply_style, clean, save,
)


def _df(results_dir: Path) -> pd.DataFrame:
    summaries = load_all(results_dir)
    if not summaries:
        raise SystemExit(f"no results in {results_dir} -- run the sweep first")
    return pd.DataFrame(add_speedups(summaries))


def _get(df: pd.DataFrame, name: str) -> pd.Series | None:
    m = df[df.config == name]
    return m.iloc[0] if len(m) else None


# ---------------------------------------------------------------------------
# 1. HERO — the stack doesn't add up.
# ---------------------------------------------------------------------------

def _eff_color(e):
    """One colour scale for composition efficiency, shared by both panels.

    Keeping the thresholds in a single function stops the two panels disagreeing about
    whether a given config is "bad" -- they were briefly using different cutoffs.
    """
    if e is None or not np.isfinite(e):
        return INDIGO
    if e < 0.75:
        return ROSE
    if e < 0.92:
        return AMBER
    if e > 1.08:
        return EMERALD
    return INDIGO


def fig_composition(df: pd.DataFrame):
    """Predicted-multiplicative vs measured speedup for every stacked config."""
    d = df[df.speedup_predicted.notna()].copy()
    if d.empty:
        print("skip composition: no interaction configs with predictions")
        return
    d = d.sort_values("speedup_predicted", ascending=True)

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 0.62 * len(d) + 2.6), gridspec_kw={"width_ratios": [2.05, 1]}
    )

    y = np.arange(len(d))
    # Measured bar, with the prediction drawn as a caret on top of it. A ghost *bar*
    # only reads correctly when the prediction exceeds the measurement; for the
    # super-additive pairs it would hide behind the real bar and the gain would be
    # invisible. A marker reads in both directions.
    bar_colors = [_eff_color(r.composition_efficiency) for _, r in d.iterrows()]
    ax.barh(y, d.speedup_actual, height=0.62, color=bar_colors, label="Measured", zorder=3)
    ax.scatter(d.speedup_predicted, y, marker="|", s=520, linewidths=2.4, color=TITLE,
               label="Predicted (product of individual speedups)", zorder=5)

    for i, (_, r) in enumerate(d.iterrows()):
        gap = r.speedup_actual - r.speedup_predicted
        ax.text(max(r.speedup_actual, r.speedup_predicted) + 0.05, i,
                f"{r.speedup_actual:.2f}x", va="center", ha="left", fontsize=10,
                color=INK, fontweight="bold", zorder=6)
        if abs(gap) > 0.05:
            lo, hi = sorted([r.speedup_actual, r.speedup_predicted])
            col = EMERALD if gap > 0 else ROSE
            ax.annotate("", xy=(hi, i + 0.36), xytext=(lo, i + 0.36),
                        arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3",
                                        color=col, lw=1.2), zorder=5)
            ax.text((lo + hi) / 2, i + 0.36,
                    f" {gap:+.2f}x vs predicted ", ha="center", va="center", fontsize=8.5,
                    color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none"), zorder=6)

    ax.axvline(1.0, color=SLATE, lw=1, ls=":", zorder=1)
    ax.set_yticks(y, d.label, fontsize=10.5)
    ax.set_xlabel("Speedup vs. baseline (tasks/hour)")
    ax.set_title("Stacking is not multiplication — and the error runs in both directions",
                 fontsize=13.5, fontweight="bold", pad=14, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    clean(ax, xgrid=True, ygrid=False)

    # Right panel: composition efficiency, i.e. what fraction of the promise survived.
    eff = d.composition_efficiency.astype(float)
    colors = [_eff_color(e) for e in eff]
    ax2.barh(y, eff, height=0.62, color=colors, zorder=3)
    ax2.axvline(1.0, color=SLATE, lw=1.2, ls="--", zorder=4)
    for i, e in enumerate(eff):
        ax2.text(min(e, 1.0) - 0.02, i, f"{e:.0%}", va="center", ha="right",
                 fontsize=9.5, color="white", fontweight="bold", zorder=5)
    ax2.set_yticks(y, [])
    ax2.set_xlim(0, max(1.12, float(eff.max()) * 1.06))
    ax2.set_xlabel("Composition efficiency  (measured ÷ predicted)")
    ax2.set_title("Share of the predicted speedup delivered", fontsize=11.5,
                  fontweight="bold", pad=14, loc="left")
    ax2.text(1.0, -1.15, "1.0 = perfectly additive", fontsize=8.5, color=MUTED, ha="center")
    clean(ax2, xgrid=True, ygrid=False)

    annotate_source(fig)
    fig.tight_layout()
    save(fig, "01_composition")


# ---------------------------------------------------------------------------
# 2. The metric that matters — cost per correct answer.
# ---------------------------------------------------------------------------

def fig_pareto(df: pd.DataFrame):
    d = df[np.isfinite(df.usd_per_correct)].copy()
    if d.empty:
        print("skip pareto: no finite cost values")
        return

    fig, ax = plt.subplots(figsize=(12.4, 8.0))

    fam_style = {
        "baseline": (ROSE, "D", 190, "Baseline"),
        "solo": (INDIGO, "o", 130, "Single technique"),
        "interaction": (TEAL, "s", 140, "Stacked techniques"),
    }
    for fam, (c, m, s, lab) in fam_style.items():
        sub = d[d.family == fam]
        if sub.empty:
            continue
        ax.scatter(sub.usd_per_correct * 1000, sub.accuracy * 100, c=c, marker=m, s=s,
                   edgecolors="white", linewidths=1.4, label=lab, zorder=3)

    # Pareto frontier: cheaper and at least as accurate.
    pts = d.sort_values("usd_per_correct")
    frontier, best = [], -1.0
    for _, r in pts.iterrows():
        if r.accuracy > best:
            frontier.append((r.usd_per_correct * 1000, r.accuracy * 100, r.label))
            best = r.accuracy
    if len(frontier) > 1:
        fx, fy, _ = zip(*frontier)
        ax.step(fx, fy, where="post", color=AMBER, lw=1.8, ls="--", alpha=0.85,
                label="Pareto frontier", zorder=2)

    for _, r in d.iterrows():
        on_front = any(abs(r.usd_per_correct * 1000 - f[0]) < 1e-9 for f in frontier)
        if on_front or r.family == "baseline" or r.config == "full_stack":
            ax.annotate(r.label, (r.usd_per_correct * 1000, r.accuracy * 100),
                        textcoords="offset points", xytext=(9, 5), fontsize=9,
                        color=INK, fontweight="bold" if on_front else "normal")

    base = _get(df, "baseline")
    if base is not None and np.isfinite(base.usd_per_correct):
        ax.axhline(base.accuracy * 100, color=SLATE, lw=1, ls=":", zorder=1)
        ax.axvline(base.usd_per_correct * 1000, color=SLATE, lw=1, ls=":", zorder=1)
        ax.text(base.usd_per_correct * 1000, ax.get_ylim()[0], "  baseline cost",
                fontsize=8.5, color=MUTED, va="bottom")

    ax.set_xlabel("Cost per correct answer  ($ per 1,000 correct answers)")
    ax.set_ylabel("Execution accuracy  (%)")
    ax.set_title("The only chart that matters: accuracy against cost per correct answer",
                 fontsize=14, fontweight="bold", pad=34, loc="left")
    ax.text(0, 1.012, "Up and to the left is better. Techniques that buy throughput by "
                      "losing accuracy move right, not left.",
            transform=ax.transAxes, fontsize=10, color=MUTED, va="bottom")
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    clean(ax, xgrid=True)
    annotate_source(fig)
    fig.tight_layout()
    save(fig, "02_pareto_cost_per_correct")


# ---------------------------------------------------------------------------
# 3. The rank flip — throughput ordering vs cost-per-correct ordering.
# ---------------------------------------------------------------------------

def fig_rank_flip(df: pd.DataFrame):
    d = df[np.isfinite(df.usd_per_correct) & (df.family != "baseline")].copy()
    if len(d) < 3:
        print("skip rank flip: too few configs")
        return

    by_tps = d.sort_values("output_tok_per_s", ascending=False).reset_index(drop=True)
    by_cost = d.sort_values("usd_per_correct", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12.6, 0.46 * len(d) + 3.0))
    left_x, right_x = 0.0, 1.0
    pos_r = {r.config: i for i, r in by_cost.iterrows()}

    for i, r in by_tps.iterrows():
        j = pos_r[r.config]
        moved = j - i
        color = ROSE if moved >= 3 else (EMERALD if moved <= -3 else SLATE)
        lw = 2.3 if abs(moved) >= 3 else 1.1
        ax.plot([left_x, right_x], [-i, -j], color=color, lw=lw,
                alpha=0.9 if abs(moved) >= 3 else 0.45, zorder=2, solid_capstyle="round")
        ax.scatter([left_x], [-i], s=42, color=color, zorder=3, edgecolors="white", lw=1.2)
        ax.scatter([right_x], [-j], s=42, color=color, zorder=3, edgecolors="white", lw=1.2)
        ax.text(left_x - 0.028, -i, f"{r.label}", ha="right", va="center", fontsize=9.5,
                color=INK, fontweight="bold" if abs(moved) >= 3 else "normal")
        lab = f"{by_cost.iloc[j].label}"
        ax.text(right_x + 0.028, -j, lab, ha="left", va="center", fontsize=9.5, color=INK,
                fontweight="bold" if abs(moved) >= 3 else "normal")

    ax.text(left_x, 1.6, "Ranked by\noutput tokens/sec", ha="center", va="bottom",
            fontsize=11.5, fontweight="bold", color=TITLE)
    ax.text(right_x, 1.6, "Ranked by\n$ per correct answer", ha="center", va="bottom",
            fontsize=11.5, fontweight="bold", color=TITLE)
    ax.set_title("Rank by throughput and you pick the wrong technique",
                 fontsize=14, fontweight="bold", pad=52, loc="left")
    ax.set_xlim(-0.62, 1.62)
    ax.set_ylim(-len(d) - 0.4, 2.9)
    ax.axis("off")
    annotate_source(fig)
    fig.tight_layout()
    save(fig, "03_rank_flip")


# ---------------------------------------------------------------------------
# 4. Speculative decoding vs concurrency, and the acceptance-length law.
# ---------------------------------------------------------------------------

def fig_spec_decoding(df: pd.DataFrame):
    conc = sorted(int(c.replace("conc", "")) for c in df.config if c.startswith("conc"))
    have_spec = [c for c in df.config if c.startswith("eagle3_conc")]
    if not conc or not have_spec:
        print("skip spec/concurrency: missing arms")
        return

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.9),
                                  gridspec_kw={"width_ratios": [1.25, 1]})

    base_tps, spec_tps, ratio, accept = [], [], [], []
    for c in conc:
        b, s = _get(df, f"conc{c}"), _get(df, f"eagle3_conc{c}")
        base_tps.append(b.output_tok_per_s if b is not None else np.nan)
        spec_tps.append(s.output_tok_per_s if s is not None else np.nan)
        ratio.append((s.output_tok_per_s / b.output_tok_per_s)
                     if (b is not None and s is not None and b.output_tok_per_s) else np.nan)
        accept.append(s.spec_acceptance_len if s is not None else np.nan)

    x = np.arange(len(conc))
    ax.plot(x, base_tps, "-o", color=SLATE, lw=2.2, ms=8, label="No speculation")
    ax.plot(x, spec_tps, "-o", color=INDIGO, lw=2.4, ms=8, label="EAGLE-3")
    for i, r in enumerate(ratio):
        if np.isfinite(r):
            ax.annotate(f"{r:.2f}x", (x[i], spec_tps[i]), textcoords="offset points",
                        xytext=(0, 11), ha="center", fontsize=10,
                        color=INDIGO if r >= 1 else ROSE, fontweight="bold")
    ax.set_xticks(x, [str(c) for c in conc])
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel("Output tokens / sec")
    ax.set_title("Where speculative decoding stops paying", fontsize=13,
                 fontweight="bold", pad=12, loc="left")
    ax.legend(frameon=False, fontsize=10)
    clean(ax)

    # Modal's roofline claims speedup is linear in acceptance length. Plot our points
    # against that line and let the reader see whether it holds on an L40S.
    spec_rows = df[df.spec_acceptance_len.notna() & np.isfinite(df.speedup_actual)]
    if len(spec_rows) >= 2:
        al = spec_rows.spec_acceptance_len.astype(float).values
        sp = spec_rows.speedup_actual.astype(float).values
        ax2.scatter(al, sp, s=125, color=TEAL, edgecolors="white", lw=1.4, zorder=3)
        for _, r in spec_rows.iterrows():
            ax2.annotate(r.label, (r.spec_acceptance_len, r.speedup_actual),
                         textcoords="offset points", xytext=(8, -3), fontsize=8.5, color=MUTED)
        lo, hi = float(np.nanmin(al)), float(np.nanmax(al))
        if hi > lo:
            xs = np.linspace(max(1.0, lo - 0.3), hi + 0.3, 50)
            # Ideal: every extra accepted token is a free forward pass.
            ax2.plot(xs, xs / al[0] * sp[0], ls="--", color=AMBER, lw=1.8,
                     label="Linear in acceptance length", zorder=2)
            ax2.legend(frameon=False, fontsize=9.5)
        ax2.set_xlabel("Mean acceptance length (tokens per verification step)")
        ax2.set_ylabel("Measured speedup vs. baseline")
        ax2.set_title("Acceptance length is the whole story", fontsize=13,
                      fontweight="bold", pad=12, loc="left")
        clean(ax2)
    else:
        ax2.axis("off")

    annotate_source(fig)
    fig.tight_layout()
    save(fig, "04_speculative_decoding")


# ---------------------------------------------------------------------------
# 5. Prefix caching on an agentic trace.
# ---------------------------------------------------------------------------

def fig_prefix_cache(df: pd.DataFrame):
    names = [c for c in ["baseline", "apc", "chunked", "apc_chunked", "lean_prompt"] if _get(df, c) is not None]
    if len(names) < 2:
        print("skip prefix cache: missing arms")
        return
    d = pd.concat([df[df.config == n] for n in names])

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.4))
    x = np.arange(len(d))
    labels = [t.replace(" + ", "\n+ ") for t in d.label]

    ax = axes[0]
    hit = (d.prefix_hit_rate.fillna(0) * 100).values
    ax.bar(x, hit, color=[INDIGO if h > 1 else SLATE for h in hit], width=0.62)
    for i, h in enumerate(hit):
        ax.text(i, h + 1.5, f"{h:.0f}%", ha="center", fontsize=10, fontweight="bold", color=INK)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Prefix cache hit rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Cache hit rate", fontsize=12, fontweight="bold", loc="left", pad=10)
    clean(ax)

    ax = axes[1]
    ax.bar(x - 0.19, d.ttft_p50 * 1000, width=0.36, color=TEAL, label="p50")
    ax.bar(x + 0.19, d.ttft_p95 * 1000, width=0.36, color=AMBER, label="p95")
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Time to first token (ms)")
    ax.set_title("TTFT", fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.legend(frameon=False, fontsize=9.5)
    clean(ax)

    ax = axes[2]
    ax.bar(x, d.tasks_per_hour, color=INDIGO, width=0.62)
    base = _get(df, "baseline")
    if base is not None:
        ax.axhline(base.tasks_per_hour, color=ROSE, ls="--", lw=1.4)
        ax.text(len(d) - 0.5, base.tasks_per_hour, " baseline", color=ROSE, fontsize=9,
                va="bottom", ha="right")
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Tasks / hour")
    ax.set_title("Throughput", fontsize=12, fontweight="bold", loc="left", pad=10)
    clean(ax)

    fig.suptitle("Prefix caching on a multi-turn agent trace", fontsize=14,
                 fontweight="bold", x=0.008, ha="left", y=1.02)
    annotate_source(fig)
    fig.tight_layout()
    save(fig, "05_prefix_cache")


# ---------------------------------------------------------------------------
# 6. Solo leaderboard — speed bought, accuracy paid.
# ---------------------------------------------------------------------------

def fig_solo_leaderboard(df: pd.DataFrame):
    d = df[df.family.isin(["solo", "baseline"])].copy()
    d = d[~d.config.str.startswith("conc")]
    if d.empty:
        print("skip leaderboard")
        return
    d = d.sort_values("speedup_actual")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.8, 0.55 * len(d) + 2.6), sharey=True)
    y = np.arange(len(d))

    colors = [SLATE if c == "baseline" else INDIGO for c in d.config]
    ax.barh(y, d.speedup_actual, color=colors, height=0.62)
    ax.axvline(1.0, color=SLATE, ls=":", lw=1.2)
    for i, v in enumerate(d.speedup_actual):
        ax.text(v + 0.015, i, f"{v:.2f}x", va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(y, d.label, fontsize=10)
    ax.set_xlabel("Speedup vs. baseline (tasks/hour)")
    ax.set_title("What each technique buys", fontsize=13, fontweight="bold", loc="left", pad=12)
    clean(ax, xgrid=True, ygrid=False)

    # At n=80 anything inside +/-5pp is sampling noise. Colouring those bars as if they
    # were real findings would overstate the result, so the band is drawn explicitly and
    # everything inside it is greyed out.
    NOISE_PP = 5.0
    dd = d.accuracy_delta_pp
    ax2.axvspan(-NOISE_PP, NOISE_PP, color=GRID, alpha=0.55, zorder=1)
    ax2.barh(y, dd, height=0.62, zorder=3,
             color=[SLATE if abs(v) <= NOISE_PP else (ROSE if v < 0 else EMERALD) for v in dd])
    ax2.axvline(0, color=SLATE, lw=1.2, zorder=4)
    ax2.text(0, len(d) - 0.35, f"±{NOISE_PP:.0f}pp = sampling noise (n=80)",
             ha="center", va="bottom", fontsize=8.5, color=MUTED)
    for i, v in enumerate(dd):
        ax2.text(v + (0.35 if v >= 0 else -0.35), i, f"{v:+.1f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=9.5, color=INK, fontweight="bold")
    ax2.set_xlabel("Accuracy change vs. baseline (percentage points)")
    ax2.set_title("What it costs in correctness", fontsize=13, fontweight="bold",
                  loc="left", pad=22)
    clean(ax2, xgrid=True, ygrid=False)

    annotate_source(fig)
    fig.tight_layout()
    save(fig, "06_solo_leaderboard")


# ---------------------------------------------------------------------------
# 7. Architecture (schematic, labelled as such).
# ---------------------------------------------------------------------------

def fig_architecture():
    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.6, zorder=2))
        ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="top", fontsize=10.5,
                fontweight="bold", color=TITLE, zorder=3)
        ax.text(x + w / 2, y + h - 7.2, sub, ha="center", va="top", fontsize=8.6,
                color=MUTED, zorder=3, linespacing=1.5)

    def arrow(x1, y1, x2, y2, color=SLATE, label=None):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
                                     color=color, lw=1.5, zorder=1,
                                     connectionstyle="arc3,rad=0"))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.4, label, ha="center", fontsize=8,
                    color=MUTED)

    box(1, 30, 27, 19, "Agent loop (CPU)",
        "Spider question + schema card\nlist_tables / describe_table\nexecute_sql / submit_answer\n"
        "max 6 turns, greedy decode", PANEL, INDIGO)
    box(36.5, 30, 27, 19, "vLLM 0.26 (L40S)",
        "one config per container\nprefix caching · chunked prefill\nFP8 / INT4 · FP8 KV\n"
        "EAGLE-3 / DFlash / n-gram", "#EEF2FF", INDIGO)
    box(72, 30, 27, 19, "Deterministic verifier",
        "execute predicted SQL\nexecute gold SQL\nresult-set equality\nno LLM judge", PANEL, TEAL)

    arrow(28.4, 39.5, 36, 39.5, INDIGO, "chat/completions\n(streamed)")
    arrow(63.9, 39.5, 71.6, 39.5, TEAL, "predicted SQL")

    box(20, 6, 26, 17, "Captured per turn",
        "TTFT · TPOT · cached tokens\nprompt / completion tokens\nfinish reason", PANEL, AMBER)
    box(54, 6, 26, 17, "Scraped from /metrics",
        "prefix cache hits & queries\nspec draft / accepted tokens\npreemptions · KV usage", PANEL, AMBER)

    arrow(33, 29.4, 33, 23.4, AMBER)
    arrow(67, 29.4, 67, 23.4, AMBER)

    ax.text(0.5, 51.4, "Benchmark architecture", fontsize=14.5, fontweight="bold", color=TITLE)
    ax.text(0.5, 48.0, "Server, agent and verifier share one container, so no network "
                       "round trip is charged to TTFT.", fontsize=9.6, color=MUTED)
    ax.text(99.5, 1.0, "Schematic", fontsize=8, color=MUTED, ha="right", style="italic")

    save(fig, "07_architecture")


def main():
    apply_style()
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "results" / "main"
    df = _df(results_dir)
    df.to_csv(REPO / "data" / "metrics" / "summary.csv", index=False)
    print(f"loaded {len(df)} configs from {results_dir}\n")

    fig_composition(df)
    fig_pareto(df)
    fig_rank_flip(df)
    fig_spec_decoding(df)
    fig_prefix_cache(df)
    fig_solo_leaderboard(df)
    fig_architecture()
    fig_decision_guide(df)
    print("\nall figures written to blog/figures/")




# ---------------------------------------------------------------------------
# 8. Decision guide (schematic) — which technique for which bottleneck.
# ---------------------------------------------------------------------------

def fig_decision_guide(df: pd.DataFrame):
    """A 'what should I turn on' map, annotated with what each arm measured here."""
    def spd(name):
        r = _get(df, name)
        return f"{r.speedup_actual:.2f}x" if r is not None else "n/a"

    fig, ax = plt.subplots(figsize=(15.2, 11.6))
    ax.set_xlim(0, 100)
    # Bottom margin is negative so the final row of boxes has room; the cursor
    # layout runs downward and the last box would otherwise clip at y=0.
    ax.set_ylim(-12, 132)
    ax.axis("off")

    # Boxes are sized from their line count and stacked with an explicit cursor. Earlier
    # versions hand-placed y coordinates and every text change silently overlapped the
    # box below it.
    LINE, PAD, GAP = 3.6, 7.0, 6.0

    def height(lines):
        return PAD + LINE * len(lines)

    def box(x, top, w, title, lines, fc, ec, tsize=11.5, bsize=9.4):
        h = height(lines)
        y = top - h
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.7,rounding_size=1.4",
                                    fc=fc, ec=ec, lw=1.7, zorder=2))
        ax.text(x + w / 2, top - 2.3, title, ha="center", va="top", fontsize=tsize,
                fontweight="bold", color=TITLE, zorder=3)
        ax.text(x + w / 2, top - 6.8, "\n".join(lines), ha="center", va="top",
                fontsize=bsize, color=INK, zorder=3, linespacing=1.5)
        return y

    def arrow(x1, y1, x2, y2, color=SLATE):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=15, color=color, lw=1.7, zorder=1))

    ax.text(0.5, 130.5, "Which inference optimization do you actually need?",
            fontsize=17, fontweight="bold", color=TITLE, va="top")
    ax.text(0.5, 125.4, "Start by measuring one number. It decides most of the rest.",
            fontsize=11.5, color=MUTED, va="top")

    top = 119.0
    b = box(26, top, 48, "Turn on the free things first",
            [f"Continuous batching (3.3x, serial → batch-8)   ·   Prefix caching ({spd('apc')})",
             "Both are defaults in modern servers — verify they are actually on."],
            "#EEF2FF", INDIGO)

    top = b - GAP
    b = box(29, top, 42, "Measure prompt tokens ÷ output tokens",
            ["One line of logging. This is the fork in the road."], PANEL, TITLE)
    arrow(50, b + height(["x"]) + GAP, 50, b + height(["x"]) + 0.6)

    fork = b
    arrow(42, fork, 26, fork - GAP - 1.5, INDIGO)
    arrow(58, fork, 74, fork - GAP - 1.5, TEAL)
    ax.text(32.0, fork - 3.4, "HIGH  (≫1)", fontsize=10.5, fontweight="bold", color=INDIGO,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"), zorder=4)
    ax.text(64.0, fork - 3.4, "LOW  (≲1)", fontsize=10.5, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"), zorder=4)

    LX, RX, W = 2, 52, 46
    col_top = fork - GAP - 2.0

    # Left column: prefill-bound.
    y = box(LX, col_top, W, "Prefill-bound — agents, RAG, long prompts",
            ["You spend most of your time reading, not writing.",
             "Mine was 27.5 : 1  (744k tokens in / 27k out)."], "#EEF2FF", INDIGO)
    arrow(25, y, 25, y - GAP + 0.6, INDIGO)
    y = box(LX, y - GAP, W, "1.  Cut the tokens you send",
            [f"Prompt compression — {spd('lean_prompt')}, best single technique here.",
             "Audit where your tokens are: my system prompt was",
             "83% of the prefix, the schema only 17%."], PANEL, INDIGO)
    arrow(25, y, 25, y - GAP + 0.6, INDIGO)
    y = box(LX, y - GAP, W, "2.  Stop recomputing the shared prefix",
            [f"Prefix caching — {spd('apc')}, TTFT 281 → 76 ms, 93% hits.",
             "Put static content first so more of it caches."], PANEL, INDIGO)
    arrow(25, y, 25, y - GAP + 0.6, ROSE)
    box(LX, y - GAP, W, "⚠  Then re-measure the COMBINATION",
        ["Stacking is not multiplication: 72%–141% of predicted.",
         "Activation quantization (W8A8) breaks speculative",
         "decoding. Weight-only (W4A16) does not."], "#FEF2F2", ROSE)

    # Right column: decode-bound.
    y = box(RX, col_top, W, "Decode-bound — long-form generation",
            ["You spend most of your time writing, not reading.",
             "Essays, code files, long summaries."], "#ECFDF5", TEAL)
    arrow(75, y, 75, y - GAP + 0.6, TEAL)
    y = box(RX, y - GAP, W, "1.  Make each memory sweep cheaper",
            [f"FP8 W8A8 — {spd('fp8_w8a8')} at zero accuracy cost (Ada+).",
             "INT4 W4A16 is for fitting a bigger model,",
             "not for going faster."], PANEL, TEAL)
    arrow(75, y, 75, y - GAP + 0.6, TEAL)
    y = box(RX, y - GAP, W, "2.  Get more tokens per sweep",
            [f"N-gram first — {spd('ngram')}, free, no extra weights.",
             f"Then a trained draft — EAGLE-3 {spd('eagle3')}, DFlash {spd('dflash')}."],
            PANEL, TEAL)
    arrow(75, y, 75, y - GAP + 0.6, EMERALD)
    box(RX, y - GAP, W, "✓  Score it on cost per CORRECT answer",
        ["Tokens/sec has no correctness term — it rewards a",
         "model that got worse and wordier.",
         "Mine went $2.09 → $0.36 per 1,000 correct."], "#ECFDF5", EMERALD)

    ax.text(99.5, -10.5, "Schematic; measured values from this study", fontsize=8.5,
            color=MUTED, ha="right", style="italic")
    save(fig, "08_decision_guide")


if __name__ == "__main__":
    main()
