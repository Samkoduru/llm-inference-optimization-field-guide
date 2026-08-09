"""Turn raw per-config result JSON into the derived metrics the blog argues from.

The two numbers that carry the whole piece:

  speedup_actual    -- measured throughput relative to the baseline config
  speedup_predicted -- the product of the solo speedups of the techniques stacked

Their ratio is the composition efficiency. If optimizations composed the way the
marketing implies, it would be 1.0 everywhere.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

# Modal L40S list price. Every dollar figure in the blog derives from this one constant.
L40S_USD_PER_HOUR = 0.000542 * 3600  # $1.9512/hr


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def _delta(before: dict, after: dict, key: str) -> float:
    """Prometheus counters are cumulative; the run's value is the difference."""
    return float(after.get(key, 0.0)) - float(before.get(key, 0.0))


@dataclass
class ConfigSummary:
    config: str
    label: str
    family: str
    model: str
    concurrency: int
    predicts: list[str]
    note: str

    n_tasks: int
    n_correct: int
    accuracy: float

    wall_s: float
    boot_s: float
    tasks_per_hour: float
    output_tok_per_s: float
    total_output_tokens: int
    total_prompt_tokens: int
    cached_prompt_tokens: int

    ttft_p50: float
    ttft_p95: float
    tpot_ms_mean: float
    mean_turns: float
    tool_error_rate: float

    prefix_hit_rate: float | None
    spec_acceptance_rate: float | None
    spec_acceptance_len: float | None
    preemptions: float

    usd_per_1k_tasks: float
    usd_per_correct: float
    peak_vram_gb: float | None
    harness_errors: int

    def row(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def summarize(payload: dict, usd_per_hour: float = L40S_USD_PER_HOUR) -> ConfigSummary:
    results = payload["results"]
    n = len(results)
    n_correct = sum(bool(r["correct"]) for r in results)
    wall_s = float(payload["wall_s"])

    turns = [t for r in results for t in r["turns"]]
    out_tok = sum(int(r["completion_tokens"]) for r in results)
    in_tok = sum(int(r["prompt_tokens"]) for r in results)
    cached = sum(int(r.get("cached_tokens", 0)) for r in results)

    mb, ma = payload.get("metrics_before", {}), payload.get("metrics_after", {})

    q = _delta(mb, ma, "vllm:prefix_cache_queries_total")
    h = _delta(mb, ma, "vllm:prefix_cache_hits_total")
    prefix_hit = (h / q) if q > 0 else None

    drafted = _delta(mb, ma, "vllm:spec_decode_num_draft_tokens_total")
    accepted = _delta(mb, ma, "vllm:spec_decode_num_accepted_tokens_total")
    n_drafts = _delta(mb, ma, "vllm:spec_decode_num_drafts_total")
    acc_rate = (accepted / drafted) if drafted > 0 else None
    # Acceptance *length* is what Modal's roofline is linear in: mean tokens emitted per
    # verification step, which is accepted-per-draft plus the always-free bonus token.
    acc_len = (accepted / n_drafts + 1.0) if n_drafts > 0 else None

    tasks_per_hour = n / wall_s * 3600 if wall_s > 0 else 0.0
    usd_per_1k = (1000 / tasks_per_hour) * usd_per_hour if tasks_per_hour > 0 else float("nan")
    usd_per_correct = (
        (wall_s / 3600 * usd_per_hour) / n_correct if n_correct else float("inf")
    )

    return ConfigSummary(
        config=payload["config"], label=payload["label"], family=payload["family"],
        model=payload["model"], concurrency=int(payload.get("concurrency", 8)),
        predicts=payload.get("predicts", []), note=payload.get("note", ""),
        n_tasks=n, n_correct=n_correct, accuracy=n_correct / n if n else 0.0,
        wall_s=wall_s, boot_s=float(payload.get("boot_s", 0)),
        tasks_per_hour=tasks_per_hour,
        output_tok_per_s=out_tok / wall_s if wall_s else 0.0,
        total_output_tokens=out_tok, total_prompt_tokens=in_tok, cached_prompt_tokens=cached,
        ttft_p50=_pct([t["ttft_s"] for t in turns], 0.50),
        ttft_p95=_pct([t["ttft_s"] for t in turns], 0.95),
        tpot_ms_mean=(sum(t["tpot_ms"] for t in turns) / len(turns)) if turns else float("nan"),
        mean_turns=(sum(r["n_turns"] for r in results) / n) if n else 0.0,
        tool_error_rate=(sum(r["tool_errors"] for r in results) / max(len(turns), 1)),
        prefix_hit_rate=prefix_hit, spec_acceptance_rate=acc_rate, spec_acceptance_len=acc_len,
        preemptions=_delta(mb, ma, "vllm:num_preemptions_total"),
        usd_per_1k_tasks=usd_per_1k, usd_per_correct=usd_per_correct,
        peak_vram_gb=payload.get("gpu_snapshot", {}).get("peak_alloc_gb"),
        harness_errors=sum(1 for r in results if r.get("error")),
    )


def load_all(results_dir: Path) -> dict[str, ConfigSummary]:
    out = {}
    for f in sorted(Path(results_dir).glob("*.json")):
        if f.name.startswith("_"):
            continue
        payload = json.loads(f.read_text())
        s = summarize(payload)
        out[s.config] = s
    return out


def add_speedups(summaries: dict[str, ConfigSummary], baseline: str = "baseline") -> list[dict]:
    """Attach measured speedup, predicted-multiplicative speedup, and their ratio.

    Speedup is defined on tasks/hour, not tokens/sec. That is deliberate: a technique
    that makes the model ramble produces more tokens per second while doing *less* work
    per unit time, and tokens/sec would score that as an improvement.
    """
    if baseline not in summaries:
        raise KeyError(f"baseline config '{baseline}' missing from {sorted(summaries)}")
    base = summaries[baseline]

    rows = []
    for name, s in summaries.items():
        r = s.row()
        r["speedup_actual"] = s.tasks_per_hour / base.tasks_per_hour if base.tasks_per_hour else float("nan")
        r["accuracy_delta_pp"] = (s.accuracy - base.accuracy) * 100
        r["cost_ratio"] = (s.usd_per_correct / base.usd_per_correct) if base.usd_per_correct else float("nan")

        pred = None
        if s.predicts:
            parts = []
            for p in s.predicts:
                if p in summaries and summaries[p].tasks_per_hour and base.tasks_per_hour:
                    parts.append(summaries[p].tasks_per_hour / base.tasks_per_hour)
            if len(parts) == len(s.predicts):
                pred = math.prod(parts)
        r["speedup_predicted"] = pred
        # <1.0 means the stack under-delivers versus its parts. This is the thesis.
        r["composition_efficiency"] = (r["speedup_actual"] / pred) if pred else None
        rows.append(r)

    rows.sort(key=lambda x: -x["speedup_actual"])
    return rows


def to_dataframe(rows: list[dict]):
    import pandas as pd

    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys

    import pandas as pd

    d = Path(sys.argv[1] if len(sys.argv) > 1 else "data/results/main")
    summaries = load_all(d)
    if not summaries:
        print(f"no results in {d}")
        raise SystemExit(1)
    rows = add_speedups(summaries)
    df = pd.DataFrame(rows)
    cols = ["config", "label", "accuracy", "accuracy_delta_pp", "tasks_per_hour",
            "speedup_actual", "speedup_predicted", "composition_efficiency",
            "usd_per_correct", "ttft_p50", "spec_acceptance_len", "prefix_hit_rate"]
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(df[[c for c in cols if c in df.columns]].to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
