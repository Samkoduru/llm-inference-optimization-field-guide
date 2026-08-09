# Blog outline — working draft

> Structure only. Every `[N]` is a placeholder for a measured number and must be filled
> from `data/results/main` before publishing. Nothing here gets asserted until the sweep
> has run.

**Working title:** Your Inference Optimizations Are Fighting Each Other

**Subtitle:** I stacked eight techniques on one agentic workload and measured what
actually survived. The stack delivered [N]x, not the [N]x its parts promised.

**Target:** ~2,200 words, 7 figures, 3 tables. Medium.

---

## The hook (150 words)

Open on the concrete gap, not on background. Something close to: every vendor publishes a
speedup number for one technique in isolation. Nobody publishes what happens when you
turn on six at once, which is what every real deployment does. Here is that measurement.

Two claims, both testable, both measured here:
1. Stacked speedups multiply on paper and don't in practice.
2. Tokens/sec ranks techniques in the wrong order. Cost per *correct* answer doesn't.

## 1. Why the usual benchmark is misleading (250 words)

- Tokens/sec has no accuracy term. A technique that degrades the model into rambling
  scores *better*.
- Single-turn chat is not the 2026 workload. Agentic loops replay a large fixed prefix
  every step, which changes which techniques matter.
- Perplexity is not task success.
- → so: agentic text-to-SQL, deterministic execution-match verification, and
  $/correct-answer as the unit.

Figure: **07_architecture** (schematic, labelled).

## 2. The setup (250 words)

Qwen3-8B, one L40S, vLLM 0.26, Spider dev, 80 fixed tasks, greedy. All checkpoints from
one publisher so quantization calibration is controlled. Baseline deliberately naive —
prefix caching, chunked prefill and CUDA graphs explicitly off — and say plainly that
this inflates multiples relative to a stock-vLLM baseline. Report both framings.

Table 1: the 28 configurations.

## 3. What each technique buys on its own (400 words)

Figure: **06_solo_leaderboard** — speedup on the left, accuracy delta on the right.
The two-panel form is the argument: any technique with a big left bar and a red right bar
is a trap.

Walk the notable ones. Call out anything that bought speed by losing accuracy.

## 4. The stack doesn't add up (450 words) — THE CORE

Figure: **01_composition** — predicted (product of parts) vs measured, plus composition
efficiency.

Explain *why* each conflicting pair conflicts, mechanically:
- prefix caching + chunked prefill both target prefill → overlapping, not additive
- FP8/INT4 + EAGLE-3 → draft trained on the BF16 target, so acceptance drops
- FP8 KV + EAGLE-3 → lower KV precision degrades draft agreement
- spec decoding + batch → the GPU is no longer idle, so free verification stops being free

Table 2: predicted vs measured vs efficiency, per stacked config.

## 5. Where speculative decoding stops paying (350 words)

Figure: **04_speculative_decoding** — throughput vs concurrency, and speedup vs
acceptance length.

Test Modal's published roofline (linear in acceptance length; dense models monotonic
across batch size) on hardware they didn't use. Say clearly whether it held.
Compare EAGLE-3 vs DFlash vs n-gram.

## 6. Prefix caching on an agentic trace (250 words)

Figure: **05_prefix_cache** — hit rate, TTFT, throughput.

The measured detail worth reporting: the system prompt was 83% of the shared prefix, so
schema pruning was aimed at the wrong term. Compression that ignores where the tokens
actually are does nothing.

## 7. The metric that changes the answer (400 words)

Figure: **02_pareto_cost_per_correct**, then **03_rank_flip**.

The rank-flip chart is the payoff: the same configs ordered by throughput and by
$/correct-answer, with lines crossing. Name the technique that looks best on throughput
and is mediocre on cost-per-correct, and vice versa.

Table 3: full results, sorted by $/correct.

## 8. What I'd actually ship (200 words)

A short decision list grounded in the measurements — which two or three techniques carry
almost all the benefit, and which are not worth the operational complexity at this scale.

## 9. Limitations (150 words)

Straight from METHODOLOGY.md, not softened: no NVFP4 (needs Blackwell), no PD
disaggregation (needs 2+ GPUs), one model / one size / one GPU, n=80 so sub-±5pp
differences are noise, single seed, Spider schemas are small.

## Close

Total GPU spend. Link to repo. One line on what the next experiment would be.

---

## Figure inventory

| # | File | Carries |
|---|---|---|
| 1 | `01_composition` | the thesis |
| 2 | `02_pareto_cost_per_correct` | the metric |
| 3 | `03_rank_flip` | the payoff |
| 4 | `04_speculative_decoding` | roofline test |
| 5 | `05_prefix_cache` | agentic prefix |
| 6 | `06_solo_leaderboard` | per-technique |
| 7 | `07_architecture` | setup (schematic) |
