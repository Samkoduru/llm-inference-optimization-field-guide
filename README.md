# A Field Guide to LLM Inference Optimization

**There are about twenty inference optimization techniques. They attack four different
bottlenecks. Most workloads only have one of them.**

A map of the field, with every claim backed by measurements on an agentic text-to-SQL
workload — and a deterministic verifier, so every speedup is paired with an accuracy
number rather than a vibe.

Every results chart is plotted from captured run data in `data/results/`. The explainer
diagrams are schematics, labelled as such, with their measured values injected from the
same run data.

**27 configurations measured. $3.67 of GPU. The stack delivered anywhere from 72% to
141% of what its parts promised.**

→ **[Read the blog post](blog/post.md)** · **[Methodology](reports/METHODOLOGY.md)** · **[Plan](docs/PLAN.md)**

---

## The question

Every technique in this space is published with a speedup number measured in isolation.
Real deployments turn on six at once. Two things nobody reports:

1. **Do they compose?** If prefix caching is 1.5x and speculative decoding is 1.7x, is the
   stack 2.5x? (Measured here: it's 3.5x — and a different pair lands at 72% of its
   prediction. The error runs both ways.)
2. **What did the speed cost in correctness?** Tokens/sec has no accuracy term, so a
   technique that degrades the model into rambling scores *better* on it.

This project measures both, on a workload where correctness is decidable by executing SQL
rather than by asking another model.

---

## The mental model

Generation has two phases with completely different bottlenecks. Which one dominates your
workload decides which half of the field is even relevant to you.

![Prefill vs decode](blog/figures/09_prefill_vs_decode.png)

---

## Which technique do you need?

![Decision guide](blog/figures/08_decision_guide.png)

| Technique | Reach for it when | Don't bother when | Measured here |
|---|---|---|---|
| **Continuous batching** | Always — any concurrent traffic | Truly serial workloads | **3.3x** (serial → batch-8) |
| **Prefix caching** | Agents, multi-turn chat, RAG, big system prompts | Every request unique and short | **1.50x**, TTFT 281→76 ms |
| **Prompt compression** | High prompt:output ratio, long system prompts | Prompts already terse | **2.24x**, no accuracy cost |
| **FP8 (W8A8)** | Ada/Hopper+, want speed at no quality cost | Pre-Ada; or running a speculator | **2.23x**, 0.0pp accuracy |
| **INT4 (W4A16)** | Model doesn't fit; need capacity not speed | You have VRAM headroom | 1.38x, −3.7pp |
| **N-gram speculation** | Output echoes the prompt (SQL, code, JSON) | Freeform prose | **1.59x**, zero extra weights |
| **Trained speculator** | Low/medium concurrency, latency matters | Very high batch; no checkpoint | 1.66–1.89x |
| **CUDA graphs** | Small models, low batch | Large models | 1.05x |
| **Chunked prefill** | Mixed traffic with occasional huge prompts | Uniform prompt lengths | **1.00x — nothing** |
| **Reasoning budget** | Decide accuracy-vs-latency deliberately | You've never measured it | **+7.5pp for 3.1x cost** |

**Short version:** prefill-heavy (agents, RAG, long prompts) → prefix caching and prompt
compression. Decode-heavy (long generations) → quantization and speculative decoding.
Everyone gets continuous batching free, and almost nobody needs chunked prefill as much as
the defaults imply.

---

## Headline results

![Composition](blog/figures/01_composition.png)

| Stacked config | Predicted | Measured | Efficiency |
|---|---|---|---|
| Prefix caching + EAGLE-3 | 2.49x | **3.52x** | **141%** |
| Prefix caching + FP8 | 3.35x | 3.37x | 100% |
| Full stack (DFlash) | 6.67x | **6.00x** | 90% |
| **FP8 + EAGLE-3** | 3.71x | **2.66x** | **72%** |

Three mechanisms explain the spread:

- **Different bottlenecks → clean stacking (100%).** FP8 cuts compute, prefix caching cuts
  prefill; neither disturbs the other.
- **One creates headroom for the other → amplification (141%).** Prefix caching deletes
  prefill, leaving the workload decode-dominated — exactly where speculative decoding
  pays. Amdahl's law running backwards.
- **One breaks the other's assumptions → destruction (72%).** The EAGLE-3 draft was
  trained on the BF16 target; FP8 shifts the target's output distribution and acceptance
  length drops 11% (2.85 → 2.53).

The mechanistic finding worth stealing: **INT4 did *not* damage acceptance** (2.87 vs
2.85). FP8-dynamic is W8A8 and quantizes *activations*; w4a16 is weight-only. So it is
**activation quantization, not weight quantization, that breaks speculative decoding** —
the opposite of what "fewer bits is riskier" would predict.

Other results:

- **The best single technique used no GPU feature at all** — deleting few-shot examples
  from the system prompt: 2.24x, no measurable accuracy cost. Measurement showed the
  system prompt was 83% of the shared prefix; the schema pruning I originally built would
  have cut 0.6%.
- **Chunked prefill measured 1.00x** on a workload with a big repeated prefix, despite
  being on by default in vLLM.
- **N-gram speculation reached 96% of EAGLE-3's speedup** with zero extra weights.
- **Speculative decoding did not collapse under batching** — 1.91x → 1.72x from
  concurrency 1 to 32.
- **Prefix caching cut TTFT 3.7x** (281 ms → 76 ms) at a 93% hit rate.
- **$2.09 → $0.36 per 1,000 correct answers — 5.7x cheaper.**

![Pareto](blog/figures/02_pareto_cost_per_correct.png)

---

## The workload

Agentic text-to-SQL on Spider. Chosen because it is simultaneously:

- **Agentic** — a real tool loop (`list_tables` → `describe_table` → `execute_sql` →
  retry on the actual database error → `submit_answer`), which is the shape inference
  workloads took in 2026.
- **Deterministically verifiable** — a prediction is correct iff it returns the same
  result set as the gold query against the real SQLite database. No LLM judge, no
  perplexity proxy.
- **Long-shared-prefix** — a 2,158-token system prompt plus a schema card, replayed on
  every turn. This is the thing prefix caching and context compression exist to exploit.

---

## What's in here

| Path | What it is |
|------|------------|
| `src/harness/verify.py` | Execution-based verifier (result-set equality, read-only DBs) |
| `src/harness/spider.py` | Schema cards + the fixed, difficulty-stratified 80-task sample |
| `src/harness/agent.py` | The agent loop, instrumented for TTFT / TPOT / cached tokens |
| `src/harness/prompts.py` | Full and lean system prompts (the compression arm) |
| `src/harness/compress.py` | Application-layer context compression |
| `src/bench/configs.py` | The experiment matrix (31 configs defined, 27 measured) |
| `src/bench/analyze.py` | Derived metrics: speedup, composition efficiency, $/correct |
| `src/modal/app.py` | Modal app — vLLM server + agent + verifier in one container |
| `src/viz/make_charts.py` | Results figures, generated from captured run data |
| `src/viz/explain.py` | Explainer diagrams (schematics, measured values injected) |
| `data/results/` | Raw per-config result JSON (committed — it backs every figure) |
| `reports/METHODOLOGY.md` | Full methodology and limitations |

---

## The technique matrix

**Solo arms:** prefix caching · chunked prefill · CUDA graphs · FP8 W8A8 · INT4 W4A16 ·
FP8 KV cache · EAGLE-3 · DFlash · n-gram speculation · reasoning on/off · prompt
compression · batch size 1/4/16/32

**Interaction arms:** each pair below was chosen because it is *predicted to conflict*,
not to confirm additivity — prefix caching × EAGLE-3 · FP8 × EAGLE-3 · FP8 KV × EAGLE-3 ·
INT4 × EAGLE-3 · prefix caching × chunked prefill · FP8 × FP8 KV · prefix caching × FP8 ·
EAGLE-3 × concurrency · and the full stack.

---

## Stack

| Layer | Tool |
|-------|------|
| Serving | [vLLM](https://github.com/vllm-project/vllm) 0.26.0, V1 engine |
| Model | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| Quantized / draft checkpoints | [RedHatAI](https://huggingface.co/RedHatAI) — FP8-dynamic, w4a16, EAGLE-3, DFlash |
| Cloud GPU | [Modal](https://modal.com) L40S 48GB @ $1.95/hr |
| Dataset | [Spider](https://yale-lily.github.io/spider) dev — 1034 examples, 166 SQLite DBs |
| Verification | SQLite execution match — deterministic, no judge |
| Visualization | matplotlib, CVD-safe indigo/teal/amber/rose palette |

All quantized and draft checkpoints come from a **single publisher** so calibration
lineage is controlled — mismatched draft/target calibration is documented to cost 10–15%
acceptance rate, which would otherwise confound every speculative-decoding arm.

---

## Reproducing

```bash
make setup      # venv + client deps
make data       # download Spider, push to Modal volume
make prefetch   # cache all 5 checkpoints on CPU (never burn GPU on downloads)
make smoke      # 3 configs x 4 tasks, ~$1 -- proves the loop
make sweep      # the full config matrix
make fetch      # pull results locally
make charts     # regenerate every figure
```

Requires a Modal account and a `llm-api-keys` Modal Secret containing `HF_TOKEN`.

---

## Honest limitations

- **FP8 KV cache untested — my bug, not the hardware's.** All four `--kv-cache-dtype fp8`
  arms failed. First diagnosis (an Ada limit) was wrong; the real cause was a missing
  `nvcc`, introduced by my own earlier fix for a CUDA-version mismatch. Adding an nvcc
  wheel got the JIT started but FlashInfer's kernel build then needed full CUDA toolkit
  headers. This also killed the original `full_stack`, hence "no FP8 KV" in the headline.
- **NVFP4 untested** — the checkpoint exists but needs Blackwell; the L40S is Ada.
- **Prefill/decode disaggregation untested** — needs 2+ GPUs and multi-node KV transfer.
- **One model, one size, one GPU.** Do not extrapolate to 70B, MoE, or H100/B200.
- **n=80 per config**, so accuracy differences under roughly ±5 percentage points are
  sampling noise and are not claimed as real.
- **Spider databases are small** (median 4 tables), which is why the schema-pruning arm
  was repointed at the system prompt after measurement showed it was 83% of the prefix.

See [reports/METHODOLOGY.md](reports/METHODOLOGY.md) for the full accounting.
