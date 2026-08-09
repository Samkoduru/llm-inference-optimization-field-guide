"""Generate the markdown tables the blog post embeds, straight from captured run data.

Kept separate from make_charts.py so the prose can be regenerated without re-rendering
figures, and so every number in the post has exactly one source of truth.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.bench.analyze import add_speedups, load_all  # noqa: E402


def _fmt(v, spec="{:.2f}", dash="—"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return dash
    return spec.format(v)


def table_solo(df: pd.DataFrame) -> str:
    d = df[df.family.isin(["baseline", "solo"])].copy()
    d = d[~d.config.str.startswith("conc")].sort_values("speedup_actual", ascending=False)

    out = ["| Technique | Speedup | Accuracy | Δ acc (pp) | Tasks/hr | TTFT p50 | TPOT | $/1k correct |",
           "|---|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        out.append(
            f"| {r.label} | {_fmt(r.speedup_actual)}x | {r.accuracy:.1%} | "
            f"{r.accuracy_delta_pp:+.1f} | {r.tasks_per_hour:,.0f} | "
            f"{_fmt(r.ttft_p50 * 1000, '{:.0f}')} ms | {_fmt(r.tpot_ms_mean, '{:.1f}')} ms | "
            f"${_fmt(r.usd_per_correct * 1000, '{:.2f}')} |"
        )
    return "\n".join(out)


def table_composition(df: pd.DataFrame) -> str:
    d = df[df.speedup_predicted.notna()].copy().sort_values("composition_efficiency")

    out = ["| Stacked config | Predicted | Measured | Efficiency | Lost | Accuracy |",
           "|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        lost = r.speedup_predicted - r.speedup_actual
        out.append(
            f"| {r.label} | {_fmt(r.speedup_predicted)}x | {_fmt(r.speedup_actual)}x | "
            f"{_fmt(r.composition_efficiency * 100, '{:.0f}')}% | "
            f"{_fmt(lost, '{:.2f}')}x | {r.accuracy:.1%} |"
        )
    return "\n".join(out)


def table_full(df: pd.DataFrame) -> str:
    d = df[np.isfinite(df.usd_per_correct)].copy().sort_values("usd_per_correct")

    out = ["| Rank | Config | $/1k correct | Accuracy | Speedup | Output tok/s | Accept. len | Cache hit |",
           "|---|---|---|---|---|---|---|---|"]
    for i, (_, r) in enumerate(d.iterrows(), 1):
        out.append(
            f"| {i} | {r.label} | ${_fmt(r.usd_per_correct * 1000, '{:.2f}')} | "
            f"{r.accuracy:.1%} | {_fmt(r.speedup_actual)}x | {r.output_tok_per_s:,.0f} | "
            f"{_fmt(r.spec_acceptance_len)} | "
            f"{_fmt(r.prefix_hit_rate * 100 if r.prefix_hit_rate is not None else None, '{:.0f}%')} |"
        )
    return "\n".join(out)


def table_spec(df: pd.DataFrame) -> str:
    d = df[df.spec_acceptance_len.notna()].copy().sort_values("spec_acceptance_len", ascending=False)
    if d.empty:
        return "_(no speculative-decoding arms in this run)_"

    out = ["| Config | Accept. rate | Accept. length | Speedup | Output tok/s | Accuracy |",
           "|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        out.append(
            f"| {r.label} | {_fmt(r.spec_acceptance_rate * 100, '{:.0f}')}% | "
            f"{_fmt(r.spec_acceptance_len)} | {_fmt(r.speedup_actual)}x | "
            f"{r.output_tok_per_s:,.0f} | {r.accuracy:.1%} |"
        )
    return "\n".join(out)


def headline_numbers(df: pd.DataFrame) -> dict:
    """The handful of figures the prose leans on. Printed so they can be pasted safely."""
    def g(name, col):
        m = df[df.config == name]
        return float(m.iloc[0][col]) if len(m) else float("nan")

    d_int = df[df.speedup_predicted.notna()]
    worst = d_int.nsmallest(1, "composition_efficiency") if len(d_int) else None

    best_cost = df[np.isfinite(df.usd_per_correct)].nsmallest(1, "usd_per_correct")
    best_tps = df[df.family != "baseline"].nlargest(1, "output_tok_per_s")

    out = {
        "baseline_accuracy": g("baseline", "accuracy"),
        "baseline_tasks_per_hour": g("baseline", "tasks_per_hour"),
        "baseline_usd_per_1k_correct": g("baseline", "usd_per_correct") * 1000,
        "full_stack_predicted": g("full_stack", "speedup_predicted"),
        "full_stack_measured": g("full_stack", "speedup_actual"),
        "full_stack_efficiency": g("full_stack", "composition_efficiency"),
        "full_stack_accuracy": g("full_stack", "accuracy"),
    }
    if worst is not None and len(worst):
        w = worst.iloc[0]
        out["worst_composition_config"] = w.label
        out["worst_composition_efficiency"] = float(w.composition_efficiency)
    if len(best_cost):
        out["cheapest_config"] = best_cost.iloc[0].label
        out["cheapest_usd_per_1k"] = float(best_cost.iloc[0].usd_per_correct) * 1000
    if len(best_tps):
        out["fastest_tokens_config"] = best_tps.iloc[0].label
    return out


def main():
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "results" / "main"
    df = pd.DataFrame(add_speedups(load_all(results_dir)))

    sections = {
        "solo": table_solo(df),
        "composition": table_composition(df),
        "spec": table_spec(df),
        "full": table_full(df),
    }

    out_path = REPO / "blog" / "tables.md"
    body = []
    for name, tbl in sections.items():
        body.append(f"## {name}\n\n{tbl}\n")
    out_path.write_text("\n".join(body))
    print(f"wrote {out_path}\n")

    print("--- headline numbers ---")
    for k, v in headline_numbers(df).items():
        print(f"  {k}: {v if isinstance(v, str) else f'{v:,.3f}'}")


if __name__ == "__main__":
    main()
