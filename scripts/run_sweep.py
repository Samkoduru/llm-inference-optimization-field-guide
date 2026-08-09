#!/usr/bin/env python
"""Drive the sweep on Modal, one configuration at a time.

Configs run sequentially rather than in parallel. Two reasons: parallel GPU containers
would multiply burn rate against a $28 ceiling, and more importantly, co-tenancy would
make latency numbers depend on what else was running -- which is exactly the confound
this project exists to avoid.

Usage:
    python scripts/run_sweep.py --smoke                 # tiny model, 4 tasks, ~$1
    python scripts/run_sweep.py --configs baseline apc  # named configs
    python scripts/run_sweep.py --all                   # the full 28-config sweep
    python scripts/run_sweep.py --fetch                 # pull results into data/results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.bench.configs import ALL_CONFIGS, ALL_MODELS, BY_NAME  # noqa: E402

# L40S list price, used for the $/correct-answer headline. Recorded here so the cost
# model in the blog is auditable rather than a number pulled from the air.
GPU_HOURLY = {"L40S": 0.000542 * 3600, "L4": 0.000222 * 3600,
              "A100-40GB": 0.000583 * 3600, "H100": 0.001097 * 3600}


def _order(names: list[str]) -> list[str]:
    """Group by checkpoint so the sweep doesn't thrash between model weights."""
    order = {m: i for i, m in enumerate(ALL_MODELS)}
    return sorted(names, key=lambda n: (order.get(BY_NAME[n].model, 99), n != "baseline", n))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true", help="4 tasks, cheap sanity run")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--prefetch", action="store_true", help="download weights (CPU only)")
    ap.add_argument("--upload-data", action="store_true")
    ap.add_argument("--n-tasks", type=int, default=80)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--gpu", default="L40S")
    args = ap.parse_args()

    import os

    os.environ.setdefault("BENCH_GPU", args.gpu)
    import modal

    from src.modal.app import app, fetch_results, prefetch_models, run_config, upload_spider

    out_dir = REPO / "data" / "results" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.fetch:
        with app.run():
            files = fetch_results.remote(args.tag)
        for name, body in files.items():
            (out_dir / name).write_text(body)
        print(f"fetched {len(files)} result files -> {out_dir}")
        return 0

    if args.upload_data:
        payload = (REPO / "data" / "raw" / "spider_data.zip").read_bytes()
        with app.run():
            print(upload_spider.remote(payload))
        return 0

    if args.prefetch:
        with app.run():
            info = prefetch_models.remote(ALL_MODELS)
        total = sum(v["gb"] for v in info.values())
        print(json.dumps(info, indent=2))
        print(f"total {total:.1f} GB cached")
        return 0

    if args.smoke:
        names = ["baseline", "apc", "eagle3"]
        n_tasks = 4
    elif args.all:
        names = [c.name for c in ALL_CONFIGS]
        n_tasks = args.n_tasks
    elif args.configs:
        names = args.configs
        n_tasks = args.n_tasks
    else:
        ap.error("pass one of --all / --configs / --smoke / --prefetch / --fetch")

    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        print(f"unknown configs: {unknown}", file=sys.stderr)
        return 2

    names = _order(names)
    rate = GPU_HOURLY.get(args.gpu, GPU_HOURLY["L40S"])
    print(f"{len(names)} configs on {args.gpu} (${rate:.2f}/hr), {n_tasks} tasks each")
    print(f"order: {' '.join(names)}\n")

    summaries, spent_s, failures = [], 0.0, []
    with app.run():
        for i, name in enumerate(names, 1):
            print(f"[{i}/{len(names)}] {name} ...", flush=True)
            t0 = time.time()
            try:
                res = run_config.remote(name, n_tasks=n_tasks, tag=args.tag)
                # Bill boot + benchmark: the GPU is held for both, and engine restart
                # cost is a real part of what a config costs to evaluate.
                elapsed = time.time() - t0
                spent_s += elapsed
                res["billed_s"] = round(elapsed, 1)
                res["est_cost_usd"] = round(elapsed / 3600 * rate, 3)
                summaries.append(res)
                print(f"    acc={res['accuracy']:.1%} wall={res['wall_s']}s "
                      f"boot={res['boot_s']}s  ~${res['est_cost_usd']:.2f} "
                      f"(running ${spent_s/3600*rate:.2f})", flush=True)
            except Exception as e:
                # Do NOT truncate: the useful part of a vLLM crash (the "not supported"
                # or assertion line) sits deep in the diagnostic block, and clipping it
                # to a few hundred chars is what made the first failures unreadable.
                msg = f"{type(e).__name__}: {e}"
                failures.append((name, msg))
                (out_dir / f"_failure_{name}.txt").write_text(msg)
                print(f"    FAILED: {msg}", flush=True)

            (out_dir / "_summary.json").write_text(json.dumps(summaries, indent=2))

    print(f"\ndone. ~${spent_s/3600*rate:.2f} across {len(summaries)} configs")
    if failures:
        print(f"\n{len(failures)} FAILED:")
        for n, e in failures:
            print(f"\n=== {n} ===\n{e}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
