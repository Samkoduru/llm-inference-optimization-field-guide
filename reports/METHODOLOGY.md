# Methodology

Everything needed to reproduce or attack the numbers in the blog post.

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA L40S (Ada, 48 GB), one per run, Modal |
| Price basis | $0.000542/sec = **$1.9512/hr** (Modal list, Aug 2026) |
| Serving | vLLM 0.26.0, V1 engine, FlashAttention backend |
| Target model | Qwen3-8B |
| Dataset | Spider dev — 1034 examples, 166 SQLite databases |
| Evaluation set | Fixed 80-task stratified subsample, seed 1337 |

## Why this workload

Agentic text-to-SQL was chosen because it is the only workload that is simultaneously
agentic (multi-turn, tool-using — the shape inference workloads actually took in 2026),
deterministically verifiable (execution match, no LLM judge, no perplexity proxy), and
long-shared-prefix (so prefix caching and context compression have something real to
act on).

## The task set

80 tasks, drawn once with seed 1337 and **held identical across all 28 configurations**.
Comparing configs on different examples would invalidate every delta in the post.

- Stratified 20/20/20/20 across easy / medium / hard / extra difficulty bands. Spider's
  natural distribution skews easy, and quantization damage appears on hard multi-join
  questions long before it appears on `SELECT count(*)` — an unstratified sample would
  under-report the accuracy cost of INT4.
- Spread across all 20 dev databases, so prefix-cache hit rates are not an artefact of
  one database dominating the sample.
- Examples whose **gold** query fails to execute are excluded. A dataset defect would
  otherwise be charged to the model.

## The agent

Tools: `list_tables`, `describe_table`, `execute_sql`, `submit_answer`. Max 6 turns.
If the agent exhausts its turns, the last successfully executed query is submitted —
which is what a real deployment would surface, rather than nothing.

**A text protocol is used instead of native tool-calling.** vLLM's tool-call parsers
behave differently across quantized checkpoints; if the INT4 arm emitted slightly
malformed JSON we would be measuring the tool parser rather than the quantization. A
rigid `ACTION:` protocol parses identically for every arm.

**Greedy decoding everywhere** (temperature 0). Sampling noise would swamp the accuracy
deltas being measured, and speculative decoding's correctness guarantee is cleanest under
greedy.

**Thinking mode is off by default.** Qwen3's reasoning traces would add hundreds of
tokens per turn and make every latency number a measure of the reasoning budget rather
than the serving technique. The `think` arm turns it on to price that choice explicitly.

## Verification

A prediction is correct iff executing it against the real SQLite database returns the
same result set as the gold query.

- Row order is compared **only** when the gold query contains `ORDER BY`; otherwise rows
  are compared as multisets.
- Cell values are normalised: floats rounded to 6dp, numeric strings compared as numbers,
  text lowercased and stripped. This absorbs formatting noise, not semantic differences.
- Column sets must match exactly. Looser matching would inflate every arm equally but
  make the absolute accuracy number meaningless.
- Databases are opened read-only, so a hallucinated `DROP` cannot mutate fixtures shared
  across configs.
- Queries are aborted after 30s via SQLite's progress handler.

Sanity check: gold-vs-gold scores 300/300 on the first 300 dev examples; wrong results,
syntax errors and empty predictions are all correctly rejected.

## The baseline is deliberately naive

vLLM V1 enables prefix caching, chunked prefill and CUDA graphs **by default**. The
baseline explicitly disables all three. If it did not, those three techniques would each
measure ~1.0x — their benefit already baked into the reference point.

This makes the reported speedups larger than a "vs. vLLM defaults" comparison would show.
The blog reports both framings. Anyone comparing these numbers to a stock-vLLM baseline
should expect smaller multiples.

## What is measured

Client-side, per turn: TTFT (first content token off the stream), TPOT (mean ms per
output token after the first), prompt/completion/cached token counts, finish reason.

Server-side, from vLLM's Prometheus `/metrics`, differenced across the run:
prefix cache queries and hits, speculative draft/accepted token counts and draft count,
preemptions, KV utilisation. These are engine-internal and invisible from the client.

Two measurement details worth stating, both found during the smoke run:

- **`prompt_tokens_details.cached_tokens` is always 0** in vLLM's OpenAI-compatible
  response, even when the engine reports an 83.9% prefix-cache hit rate. The client-side
  field is not populated by this version. All prefix-cache numbers in this project come
  from the server's Prometheus counters, which are authoritative.
- **`torch.cuda.max_memory_allocated()` reports 0.** vLLM runs as a subprocess, so the
  benchmark process holds no CUDA allocations and cannot see the engine's allocator. VRAM
  is sampled from `nvidia-smi` on a polling thread and the maximum is kept.

Both the vLLM server and the benchmark client run **in the same container**, so no
network round trip is charged to TTFT.

Each config is preceded by a throwaway warm-up request so the first measured task does
not absorb one-off CUDA graph capture and autotuning.

## Derived metrics

- **Speedup** is defined on **tasks/hour**, not tokens/sec. A technique that makes the
  model ramble produces more tokens per second while doing less useful work per unit
  time; tokens/sec would score that as an improvement.
- **$ per correct answer** = (wall-clock hours × $1.9512) ÷ correct answers. This is the
  headline metric.
- **Predicted speedup** for a stacked config = the product of its components' solo
  speedups.
- **Composition efficiency** = measured ÷ predicted. 1.0 would mean optimizations compose
  the way datasheets imply.
- **Acceptance length** = accepted draft tokens ÷ number of drafts, + 1 for the always-free
  bonus token. This is the quantity Modal's roofline is linear in.

## Known limitations

- **FP8 KV cache is untested — and this one is my fault, not the hardware's.** All four
  `--kv-cache-dtype fp8` configurations failed. The first diagnosis (an Ada limitation)
  was wrong: the real error was `Could not find nvcc`, caused by my own earlier fix of
  dropping the CUDA devel base image to resolve a libcudart.so.13 mismatch. Adding an
  nvcc wheel got the JIT to start, but FlashInfer's kernel build then failed for want of
  the full CUDA toolkit headers. Fixing it properly means a CUDA 13 devel base image
  matched to the vLLM wheel. This also took down the original `full_stack`, which is why
  the headline stack is reported as "no FP8 KV".
- **NVFP4 is untested.** `RedHatAI/Qwen3-8B-NVFP4` exists but requires Blackwell; the
  L40S is Ada. This is the most current quantization format and its absence is a real gap.
- **Prefill/decode disaggregation is untested.** It needs 2+ GPUs and multi-node KV
  transfer, outside a $28 budget.
- **One model, one size, one GPU.** Results should not be extrapolated to 70B models,
  MoE architectures, or H100/B200 without re-measuring. Modal's own roofline predicts MoE
  models behave qualitatively differently across batch size.
- **n=80 per config.** Accuracy differences smaller than roughly ±5 percentage points are
  within sampling noise at this size and are not claimed as real.
- **Single seed.** Greedy decoding makes runs deterministic given identical engine
  configuration, but engine-level nondeterminism (batch composition, kernel selection)
  is not controlled for.
- **Spider is not BIRD.** Spider databases are small (median 4 tables), which is why the
  schema-pruning arm was repointed at the system prompt. Results on a warehouse-scale
  schema would differ.
