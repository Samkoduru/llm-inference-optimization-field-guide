# Plan — The Inference Optimization Stack Doesn't Add Up

## Thesis

Every technique is published in isolation with a speedup number. Nobody publishes what
happens when you stack them, and almost nobody reports the only metric that matters:
**cost per _correct_ answer**. Tokens/sec hides accuracy regressions completely.

Two claims to prove with our own data:

1. **Non-composability.** Measured stacked speedup is materially below the product of
   the individual speedups, and some pairs are actively negative.
2. **Tokens/sec is the wrong denominator.** Ranking techniques by throughput produces a
   different — and wrong — ordering than ranking by $/correct-answer.

## Workload — agentic text-to-SQL

Chosen because it is simultaneously: agentic (the 2026 workload), deterministically
verifiable (execution match, no LLM judge), and long-shared-prefix (so prefix caching and
context compression have something to actually bite on). It is also the workload most
legible to enterprise data teams.

- **Dataset:** Spider dev (`data/raw/spider_data/`) — 1034 examples, 166 SQLite DBs,
  20 distinct DBs in dev. Stratified subsample of N=80 held fixed across every config.
- **Agent loop:** tools = `list_tables`, `describe_table`, `execute_sql`, `submit_answer`.
  The agent inspects the schema, drafts SQL, sees real execution errors, and retries.
  2–5 turns typical.
- **Shared prefix:** system prompt + tool definitions + schema card ≈ 6–10k tokens,
  replayed every turn. This is the thing prefix caching exists for.
- **Verification:** execution match against `dev_gold.sql` — result-set equality on the
  real SQLite DB. Deterministic, no judge, no perplexity proxy.

## Model family — one publisher, one calibration lineage

All checkpoints from RedHatAI so quantization calibration is controlled. Mismatched
draft/target calibration is documented to cost 10–15% acceptance rate; sourcing the whole
family from one publisher removes that confound.

| Arm | Checkpoint |
|---|---|
| BF16 target | `Qwen/Qwen3-8B` |
| FP8 W8A8 | `RedHatAI/Qwen3-8B-FP8-dynamic` |
| INT4 W4A16 | `RedHatAI/Qwen3-8B-quantized.w4a16` |
| EAGLE-3 draft | `RedHatAI/Qwen3-8B-speculator.eagle3` |

Qwen3-8B also has a native thinking toggle, which lets the test-time-compute arm connect
back to the prior RLVR project.

**NVFP4 is out of scope** — `RedHatAI/Qwen3-8B-NVFP4` exists but needs Blackwell; the L40S
is Ada. Will be noted as a limitation rather than silently skipped.

## Hardware & budget

**L40S, $0.000542/sec = $1.95/hr.** Ada supports FP8 W8A8, 48GB fits target + draft.
Chosen over H100 ($3.95/hr) because a $28 ceiling makes wall-clock for debugging worth
more than raw speed.

| Bucket | Est. |
|---|---|
| Harness debug (L4 @ $0.80/hr + Qwen3-0.6B smoke tests) | $3 |
| Main sweep — ~23 configs × ~7 min | $6 |
| Re-runs / second seed | $6 |
| Reserve | $13 |

Weights cached on a Modal Volume so engine restarts don't re-download. SQLite execution
and verification run CPU-side — free.

## Experiment matrix

### Solo arms (each vs. baseline)

| id | Technique | Lever |
|---|---|---|
| `baseline` | none — BF16, eager, no APC | — |
| `apc` | Prefix caching | `enable_prefix_caching` |
| `chunked` | Chunked prefill | `enable_chunked_prefill` |
| `cudagraph` | CUDA graphs | `enforce_eager=False` |
| `fp8_w8a8` | FP8 weights+activations | FP8-dynamic ckpt |
| `int4_w4a16` | INT4 weight-only | w4a16 ckpt |
| `fp8_kv` | FP8 KV cache | `kv_cache_dtype=fp8` |
| `eagle3` | EAGLE-3 spec decoding | `speculative_config` |
| `ngram` | N-gram spec decoding | `speculative_config` |
| `nothink` | Test-time compute off | `enable_thinking=False` |
| `schema_prune` | Context compression | prompt-side |
| `conc_{1,8,32}` | Continuous batching | client concurrency |

### Interaction arms (the money shot)

Pairs chosen because they are each *predicted to conflict*:

- `apc × eagle3` — does caching change where spec decoding pays off?
- `fp8_w8a8 × eagle3` — the documented acceptance-rate failure mode
- `fp8_kv × eagle3` — KV precision degrading draft acceptance
- `int4_w4a16 × eagle3`
- `apc × chunked`
- `eagle3 × conc_32` — the big one: spec decoding is expected to die under batch
- `fp8_w8a8 × fp8_kv`
- `FULL_STACK` — everything on at once

## Metrics captured per config

Performance: TTFT p50/p95, TPOT, end-to-end latency, throughput (tok/s and tasks/hr),
prefix-cache hit rate, spec-decode acceptance rate & accepted-tokens-per-step, peak VRAM,
KV utilization.

Quality: **execution accuracy** (deterministic), turns-to-solve, tool-error rate.

Headline: **$ per correct answer** = (GPU $/hr ÷ tasks/hr) ÷ accuracy.

## Artifacts

1. Interaction heatmap — predicted-multiplicative vs actual measured speedup.
2. Pareto frontier — accuracy vs $/correct-answer, every config as a point.
3. Rank-flip chart — technique ranking by tok/s vs by $/correct-answer, side by side.
4. Spec-decode-vs-concurrency curve — where EAGLE-3 stops paying.
5. Prefix-cache hit rate over agent turns.
6. Architecture diagram of the harness.

Blog post + README in the house style: every figure from captured run data, anything
illustrative labelled as such.
