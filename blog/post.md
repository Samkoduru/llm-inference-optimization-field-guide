# A Field Guide to LLM Inference Optimization

### There are about twenty techniques. They attack four different bottlenecks. Most of your workload only has one of them — and picking the wrong one costs you nothing but time.

---

I set out to learn inference optimization properly, and immediately hit the problem
everyone hits: the field is a pile of acronyms. FP8, INT4, W4A16, EAGLE-3, Medusa, DFlash,
PagedAttention, RadixAttention, chunked prefill, continuous batching, prefill/decode
disaggregation, KV quantization, H2O, SnapKV, StreamingLLM. Every one has a blog post with
a speedup number. None of them tell you which one *you* need.

After building a benchmark and measuring 27 configurations, I think the confusion has a
single root cause: **these techniques are answers to four different questions, and the
literature presents them as one list.**

This post is the map I wish I'd had. The structure is:

1. Why LLM inference is slow — the one mental model everything else hangs off
2. The four bottlenecks, and which techniques attack which
3. What each technique actually does, when it works, and when it doesn't
4. The part nobody warns you about: they interact, sometimes badly
5. How to actually choose

Everything is backed by measurements I ran on an agentic text-to-SQL workload — Qwen3-8B
on a single Modal L40S, vLLM 0.26, 80 tasks held identical across all 27 configurations,
with correctness checked by *executing the SQL*, not by asking another model. Total cost
of the study: **$3.67**. The experiments are here as receipts, not as the point.

---

## 1. Why your LLM is slow

Text generation happens in two phases, and they are so different that they behave like
two separate programs sharing a GPU.

**Prefill** reads your prompt. Every token is processed at once, in parallel, in one big
matrix multiply. The GPU's arithmetic units are saturated. This phase is
**compute-bound** — it's limited by how many FLOPs your chip can do. It also scales
badly: attention is O(n²) in prompt length.

**Decode** writes the answer, one token at a time. Each new token requires reading the
*entire* model weights plus the whole KV cache out of GPU memory, doing a comparatively
tiny amount of math, and writing one token back. The arithmetic units sit mostly idle
waiting on memory. This phase is **memory-bandwidth-bound**.

That distinction is the single most useful thing to know in this field, because it
immediately tells you that **a technique that helps prefill will do nothing for decode,
and vice versa.** Quantization makes matrix multiplies cheaper — that's a prefill and
weight-loading win. Speculative decoding lets you emit several tokens per memory sweep —
that's a decode win. They are not substitutes.

### The ratio that decides everything

Here's the number that reframed the whole project for me. In my baseline run, the agent
processed:

> **744,594 prompt tokens → 27,044 output tokens.**
> **27.5 tokens in for every 1 token out.**

That is not a chat workload. That's an agent: a 2,158-token system prompt, plus a database
schema, plus the accumulated conversation, re-sent on *every* turn of a multi-step loop,
to produce a couple of lines of SQL.

If your ratio looks like mine, you are running a prefill-dominated workload, and
techniques that optimize decode are fighting for scraps. If you're doing long-form
generation — writing essays, generating code files — your ratio might be 1:10 the other
way, and the entire priority order inverts.

**Measure your own ratio before you read any further into any of these techniques.** It is
one line of logging and it determines which half of this post applies to you.

---

## 2. The four bottlenecks

Every technique in this space is an answer to one of four questions:

| # | Question | Bottleneck | Techniques |
|---|---|---|---|
| 1 | Can we avoid computing this at all? | Redundant work | Prefix caching, prompt caching, KV reuse, context compression |
| 2 | Can we make each computation cheaper? | Compute + memory | Quantization (weights, activations, KV), pruning, distillation |
| 3 | Can we get more out of each memory sweep? | Memory bandwidth | Speculative decoding, batching |
| 4 | Can we keep the GPU from idling? | Scheduling | Continuous batching, chunked prefill, CUDA graphs, PD disaggregation |

And there's a fifth question that isn't an inference technique at all but dominates
everything: **how much work should the model do in the first place?** (reasoning budgets,
model routing, cascades). More on that at the end, because it turned out to matter more
than most of the GPU tricks.

Here's what the four categories measured on my workload:

![Solo leaderboard](figures/06_solo_leaderboard.png)

---

## The cheat sheet

If you read nothing else, read this and the chart above it.

![Decision guide](figures/08_decision_guide.png)

Techniques below are ordered roughly by effort-to-value. "Measured" is my agentic
text-to-SQL workload — treat it as one data point, not a law.

| Technique | Reach for it when | Don't bother when | Measured | Effort |
|---|---|---|---|---|
| **Continuous batching** | Always. Any concurrent traffic. | Truly serial, one-user-at-a-time | **3.3x** (conc 1→8) | Free — on by default |
| **Prefix caching** | Agents, multi-turn chat, RAG on a fixed corpus, big system prompts | Every request is unique and short | **1.50x**, TTFT 281→76 ms | Free — on by default |
| **Prompt compression** | Your prompt-to-output ratio is high; long system prompts; many few-shot examples | Prompts already terse; output-dominated | **2.24x**, no accuracy cost | Low — just edit text |
| **FP8 (W8A8)** | Hopper/Ada or newer, want speed at no quality cost | Pre-Ada hardware; running a speculator (see §4) | **2.23x**, 0.0pp accuracy | Low — swap checkpoint |
| **INT4 (W4A16)** | Model doesn't fit; you need capacity more than speed | You have VRAM headroom | 1.38x, **−3.7pp** | Low — swap checkpoint |
| **N-gram speculation** | Output echoes the prompt: SQL, code edits, structured extraction, JSON | Freeform prose with little repetition | **1.59x**, no extra weights | Low — one config flag |
| **Trained speculator** (EAGLE-3, DFlash, Medusa, MTP) | Low-to-medium concurrency, latency matters, n-gram wasn't enough | Very high batch; no checkpoint for your model | 1.66–1.89x | Medium — +2–4 GB, must match model |
| **KV cache quantization** | Long contexts, KV cache is your memory ceiling | Short contexts; KV isn't the constraint | *untested (my bug)* | Medium |
| **CUDA graphs** | Small models, low batch, launch overhead is visible | Large models where kernels dominate | 1.05x | Free — on by default |
| **Chunked prefill** | Mixed traffic where occasional huge prompts stall everyone | Uniform prompt lengths | **1.00x — nothing** | Free — on by default |
| **KV eviction** (H2O, SnapKV, StreamingLLM) | Very long contexts you can't otherwise fit | Contexts under ~8k | *untested* | Medium — quality risk |
| **PD disaggregation** | Multi-GPU fleet, high volume, prefill and decode both saturated | Single GPU; low volume | *untested (needs 2+ GPUs)* | High — infra change |
| **Reasoning budget control** | Accuracy matters more than latency, or vice versa — decide deliberately | You've never measured the tradeoff | **+7.5pp accuracy for 3.1x cost** | Free — one flag |
| **Model routing / cascades** | Mixed difficulty traffic; most requests are easy | Uniformly hard requests | *untested* | Medium — highest leverage for most systems |

**The three-line version:** if you're prefill-heavy (agents, RAG, long prompts), your wins
are prefix caching and prompt compression. If you're decode-heavy (long generations), your
wins are quantization and speculative decoding. Everybody gets continuous batching for
free, and almost nobody needs chunked prefill as much as the defaults imply.

---

## 3. The techniques, one at a time

### Category 1: Don't compute it twice

**Prefix caching** (also called automatic prefix caching, or RadixAttention in SGLang) is
the simplest good idea in the field. If two requests start with the same tokens, the KV
cache for that shared prefix is identical. So compute it once and keep it.

For an agent replaying a 2,600-token system prompt on every turn, this is enormous:

| | Baseline | Prefix caching |
|---|---|---|
| Time to first token (p50) | 281 ms | **76 ms** |
| Throughput | 1.00x | **1.50x** |
| Cache hit rate | — | **93%** |

**3.7x faster TTFT.** In my run 93% of prefill tokens were served from cache — the agent
was re-deriving the same schema representation over and over, and simply stopped.

![Prefix caching](figures/05_prefix_cache.png)

*When it works:* multi-turn conversations, agents, RAG with a fixed corpus, anything with
templated prompts or a big system prompt.
*When it doesn't:* every request is unique. A one-shot classification API with short,
varied inputs will see near-zero hit rate.

This is the first thing you should turn on, and it's on by default in vLLM. If you're
using a hosted API, the equivalent is provider prompt caching, which you usually have to
opt into and structure your prompt for (static content first, variable content last).

**Prompt compression** is the same idea taken further: don't cache the tokens, *don't send
them*. And it was the biggest single win I measured.

| | Full prompt | Compressed |
|---|---|---|
| System prompt | 2,158 tokens | **211 tokens** |
| Prompt tokens processed | 744,594 | **300,368** |
| Throughput | 1.00x | **2.24x** |
| Accuracy | 58.8% | 63.7% |

**2.24x, faster than any GPU technique I tested, with no measurable accuracy cost.**

There's a lesson buried in how I got there. I originally built this arm to prune the
*database schema* — drop tables the question doesn't need. Then I measured where the
tokens actually were:

> System prompt: **83%** of the shared prefix. Schema: **17%**.

My schema pruner cut 0.6% of the prompt. I had built a perfectly reasonable optimization
and pointed it at the wrong sixth of the problem. **Profile before you optimize** is
ancient advice, and it applies here exactly as it applies everywhere else.

What got deleted, incidentally, was five worked few-shot examples. On this task they were
not earning their tokens. That's worth checking on yours.

### Category 2: Make each computation cheaper

**Quantization** stores numbers in fewer bits. Smaller weights mean less memory traffic
per decode step and cheaper matrix multiplies. The naming convention is the thing to
learn, because it tells you exactly what's being quantized:

- **W8A8** — 8-bit weights, 8-bit activations (e.g. FP8-dynamic)
- **W4A16** — 4-bit weights, 16-bit activations (e.g. GPTQ, AWQ)
- **KV cache quantization** — a separate axis; the cache, not the model

| | Speedup | Accuracy |
|---|---|---|
| FP8 (W8A8) | **2.23x** | 58.8% (no change) |
| INT4 (W4A16) | 1.38x | 55.0% (−3.7pp) |

FP8 was, for my workload, close to free money: 2.23x with accuracy identical to BF16 to
within measurement noise. On Ada-generation hardware and newer, FP8 is well-supported and
mature enough to reach for by default.

INT4 gave *less* speedup than FP8 despite being half the bit width. That surprised me
until I thought about what W4A16 means: activations stay at 16-bit, so the arithmetic is
still 16-bit arithmetic. You save memory bandwidth on weights, but you don't get faster
math. INT4's real advantage is *fitting a bigger model on a smaller card* — which is a
capacity win, not a speed win, and my model already fit comfortably.

*When to reach for FP8:* Ada-generation hardware or newer, and you want speed without a
quality conversation. This is close to a default.
*When to reach for INT4:* the model doesn't fit on your card, or you want to serve a
bigger model on the same hardware. It's a capacity technique that happens to be a bit
faster, not a speed technique.
*When to skip both:* pre-Ada hardware (no FP8 units), or you're running a speculator —
see section 4, where FP8 costs you 28% of the speculator's benefit.

**Hold on to the W8A8-vs-W4A16 distinction. It comes back in section 4 and it's the most
useful thing I learned.**

### Category 3: Get more out of each memory sweep

**Speculative decoding** is the cleverest idea in the field and worth understanding
properly, because the mechanism explains all of its failure modes.

Decode is memory-bound: you drag the entire model out of memory to produce one token, and
the arithmetic units loaf. But verifying *several* proposed tokens costs almost the same
memory traffic as generating one — you're re-using the same weight sweep.

So: have something cheap guess the next few tokens, then have the real model check all the
guesses in a single pass. Accepted guesses are free. Rejected ones cost you nothing but
the wasted guess. Critically, **the output is mathematically identical** to what the model
would have produced alone — this is a pure latency optimization, not a quality tradeoff.

The variants differ only in what does the guessing:

- **N-gram / lookahead** — no model at all; just copy repeated spans out of the context
- **EAGLE-3** — a small trained draft head that predicts the target's next hidden states
- **DFlash** — a newer trained speculator (Modal's), drafting more tokens per step
- **Medusa** — extra prediction heads bolted onto the target
- **MTP** — multi-token prediction trained into the model itself (DeepSeek)

The single metric that matters is **acceptance length**: how many tokens you get per
verification pass. Speedup is close to linear in it.

| Method | Acceptance length | Speedup | Extra weights |
|---|---|---|---|
| DFlash | **3.20** | **1.89x** | 3.6 GB |
| EAGLE-3 | 2.85 | 1.66x | 2.0 GB |
| N-gram | 2.71 | 1.59x | **none** |

Look at that last row. **N-gram speculation got 96% of EAGLE-3's speedup with no draft
model, no training, and no extra VRAM.** It works here because SQL generation echoes its
context — the table and column names the model is about to emit are already sitting in the
prompt. Any task with repetitive, context-echoing output (code editing, structured
extraction, JSON) should try free drafting before deploying a trained speculator.

**Does it die under batching?** The folklore says yes — once the GPU is busy serving many
requests, the arithmetic units aren't idle any more, so verification stops being free.
I measured it:

| Concurrency | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| EAGLE-3 speedup | 1.91x | 1.62x | 1.66x | 1.67x | **1.72x** |

It drops once and then holds. No collapse. Honest caveat: my concurrency is *agentic task*
concurrency — between turns, each task pauses while SQL executes — so the engine's real
batch is smaller than the nominal number. But that gap is a genuine property of agentic
serving, not an artifact. Agents spend real time waiting on tools, and that idle time
keeps speculation viable further up the batch curve than a pure text-generation benchmark
would suggest.

*When it works:* low-to-moderate concurrency, latency-sensitive serving, and output that
is predictable — either because it echoes the context (n-gram) or because you have a draft
trained on your model (EAGLE-3, DFlash). Check acceptance length first; it tells you the
answer in one run.
*When it doesn't:* very high batch with no think-time gaps, freeform prose with little
repetition, or no draft checkpoint available for your model. And be careful stacking it
with activation quantization.

![Speculative decoding](figures/04_speculative_decoding.png)

### Category 4: Don't let the GPU idle

**Continuous batching** was, measured honestly, the biggest single lever in the whole
study — and it's the one nobody writes blog posts about, because every serving framework
already does it.

| Concurrency | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| Throughput | 0.30x | 0.85x | 1.00x | 1.07x | 1.09x |
| TPOT | 20 ms | — | 40 ms | — | **106 ms** |

Going from serial to batch-8 is a **3.3x** throughput gain — bigger than any technique in
this post. Beyond 8 it saturates.

And notice the tradeoff in that second row: per-token latency gets **5x worse** from
concurrency 1 to 32 even as throughput rises. Batching trades individual request latency
for aggregate throughput.

*When to push batch size up:* offline pipelines, bulk processing, anything where
throughput is the goal and nobody is watching a cursor blink.
*When to hold it down:* interactive products, where a 5x worse per-token latency is
something users feel directly. Find your saturation point — mine was 8 — and don't go past
it without a reason, because beyond saturation you're paying latency for throughput you
aren't getting.

**Chunked prefill** breaks long prefills into pieces so they can interleave with decode
work, preventing one huge prompt from stalling everyone else's token stream.

Measured on my workload: **1.00x. Nothing.**

I want to flag this one because it's on by default and widely recommended. It's not a bad
technique — it's a *latency-fairness* technique for mixed traffic with occasional very
long prompts. My prompts were uniformly ~2.6k tokens, so there was no head-of-line
blocking to fix. It solves a problem I didn't have.

**CUDA graphs** pre-record the kernel launch sequence to cut per-step CPU overhead.
Measured: **1.05x**, and it added 45 seconds to startup. Worth having, not worth thinking
about.

**Prefill/decode disaggregation** deserves a mention as the big architectural idea of
2026: since prefill is compute-bound and decode is memory-bound, run them on *different
machines* with different hardware, and ship the KV cache between them. This has gone from
research to production default at several labs. I could not test it — it needs 2+ GPUs and
multi-node KV transfer, which was outside this budget. Flagging it as a real gap.

### Category 5: Should the model be thinking this hard?

Not an inference optimization at all, but it dominated everything:

| | Throughput | Accuracy |
|---|---|---|
| Reasoning off | 1.00x | 58.8% |
| Reasoning on | **0.32x** | **66.2%** |

Turning on reasoning made everything **3.1x slower** and produced the only accuracy gain
in my entire solo table that cleared the noise threshold: **+7.5 points.**

No GPU technique in this post moved accuracy at all. One config flag moved it 7.5 points
and cost 3x the compute. Which means **the decision "how hard should this model think" is
worth more than most of the kernel-level work** — and it's a product decision, not an
infrastructure one.

The generalization: model routing and cascades (cheap model first, escalate on low
confidence) are in this same category, and are probably the highest-leverage thing on this
entire list for most production systems. Nobody writes kernels for it, so it gets less
attention than it deserves.

---

## 4. The part nobody warns you about: they interact

Here's where I expected to write "and then you stack them and get the product of the
speedups." That is not what happens.

For every stacked configuration I computed the *predicted* speedup — the product of its
components measured solo — and compared it to what actually happened.

![Composition](figures/01_composition.png)

| Stack | Predicted | Measured | Delivered |
|---|---|---|---|
| Prefix caching + EAGLE-3 | 2.49x | **3.52x** | **141%** |
| Prefix caching + FP8 | 3.35x | 3.37x | 100% |
| INT4 + EAGLE-3 | 2.29x | 2.04x | 89% |
| **FP8 + EAGLE-3** | 3.71x | **2.66x** | **72%** |

Same eight techniques, and the outcome ranges from 72% to 141% of prediction. Three
mechanisms explain all of it, and once you see them you can predict the sign yourself.

### They attack different bottlenecks → clean stacking (100%)

Prefix caching + FP8 came in at 3.37x against a predicted 3.35x. Dead on. Prefix caching
removes redundant prefill; FP8 makes the remaining arithmetic cheaper. Different
bottlenecks, no interference. **This is the case the datasheet arithmetic assumes — and
it was the exception, not the rule.**

### One creates headroom for the other → amplification (141%)

Prefix caching + EAGLE-3 beat its prediction by a full 1.03x.

This is Amdahl's law running backwards. In the baseline, a large chunk of every turn is
prefill. Speculative decoding only speeds up decode, so most of its potential is diluted
by prefill it cannot touch. Turn on prefix caching and that prefill largely *disappears* —
now the workload is decode-dominated, which is exactly the regime where speculation pays
best.

The practical consequence is sharp: **the order in which you evaluate techniques changes
your conclusions about them.** Benchmark speculative decoding on an uncached workload and
you will underrate it, possibly enough to reject it.

### One breaks the other's assumptions → destruction (72%)

FP8 + EAGLE-3 lost a third of its promised speedup. The engine counters say exactly why:

| Config | Acceptance length |
|---|---|
| EAGLE-3 solo | 2.85 |
| INT4 + EAGLE-3 | 2.87 |
| **FP8 + EAGLE-3** | **2.53** |

Speculative decoding works only insofar as the draft correctly guesses what the target
would say. That EAGLE-3 draft head was trained against the **BF16** target. Quantize the
target and its output distribution shifts; the draft's guesses stop matching; acceptance
falls 11%; the speedup evaporates with it.

**But INT4 — twice as aggressive on weights — did no damage at all.**

Look back at section 2. FP8-dynamic is **W8A8**: it quantizes *activations*. INT4 w4a16 is
**weight-only**, leaving activations at 16-bit. The draft head cares about the target's
output distribution, and activation precision is what moves it.

> **It isn't quantization that breaks speculative decoding. It's activation
> quantization.** Weight-only quantization is safe.

That's the opposite of the intuition that fewer bits is riskier, and it's directly
actionable: if you're running a speculator and want quantization too, W4A16 is the safer
companion — or use a draft calibrated against the quantized target.

---

## 5. Keeping yourself honest: cost per correct answer

One more thing, and it's the one I'd most want a newcomer to internalize.

Almost every benchmark in this field reports **tokens per second**. That metric has no
correctness term. A technique that damages your model into producing longer, worse answers
scores *better* on it.

So I measured **dollars per correct answer** — GPU time divided by problems actually
solved, where "solved" means the generated SQL returned the same rows as the reference
query against a real database. No LLM judge, no perplexity proxy.

![Pareto](figures/02_pareto_cost_per_correct.png)

| Config | $/1k correct | Accuracy | Speedup |
|---|---|---|---|
| Full stack (DFlash) | **$0.36** | 56.2% | 6.00x |
| Full stack (EAGLE-3) | $0.42 | 60.0% | 4.84x |
| Prefix caching + EAGLE-3 | $0.58 | 60.0% | 3.52x |
| Prompt compression | $0.86 | 63.7% | 2.24x |
| Baseline | $2.09 | 58.8% | 1.00x |
| Reasoning enabled | $5.82 | 66.2% | 0.32x |

**$2.09 → $0.36 per thousand correct answers. 5.7x cheaper.** TTFT went 281 ms → 83 ms and
per-token latency 39.8 ms → 11.1 ms.

![Rank flip](figures/03_rank_flip.png)

The metric earns its keep in the disagreements. INT4 + EAGLE-3 produces a respectable 304
output tokens/sec — mid-table on throughput — while posting the **worst accuracy in the
matrix** at 52.5%. On tokens/sec it looks fine. On cost per correct answer it drops to
11th, because you're paying for tokens that are more often wrong.

And the top two rows are a genuine product decision, not a benchmarking one: DFlash is 24%
cheaper, EAGLE-3 is 3.8 points more accurate. Tokens/sec cannot even express that question.

---

## 6. So how do you actually choose?

A procedure, in order:

**Step 1 — measure your prompt-to-output token ratio.** Mine was 27.5:1. This single
number tells you whether you're prefill-bound (optimize categories 1 and 2) or
decode-bound (optimize categories 2 and 3). Skipping this step is how you end up
optimizing the wrong sixth of the problem, as I nearly did.

**Step 2 — turn on the free things.** Continuous batching and prefix caching are on by
default in any modern serving stack. They were worth 3.3x and 1.5x respectively — more
than most of what follows. Verify they're actually active rather than assuming.

**Step 3 — audit your prompt before you touch the GPU.** The best technique I measured was
deleting text. Find where your tokens actually are; check whether your few-shot examples
still earn their place.

**Step 4 — add quantization.** FP8 on Ada-or-newer was 2.23x at zero accuracy cost. Start
there, and go weight-only INT4 if you need the memory rather than the speed.

**Step 5 — add speculative decoding, and try the free version first.** N-gram got 96% of a
trained speculator's benefit on my workload. Measure acceptance length: it predicts the
speedup almost perfectly, and it tells you immediately whether the technique fits your
output distribution.

**Step 6 — re-measure the combination, not the parts.** This is the step everyone skips.
Interactions ran from 72% to 141% in my study. If you're stacking activation quantization
with a speculator, specifically check your acceptance length.

**Step 7 — measure quality alongside speed, on a task metric.** If you have a verifiable
task, use it. If you don't, build one before you start tuning — otherwise you have no way
to notice the day an optimization quietly costs you six points of accuracy.

---

## How this was measured

The vLLM server, the agent loop, the SQLite databases and the verifier all run inside a
single container. That matters: if the benchmark client sat on a laptop, home-to-datacentre
round trips would be baked into every time-to-first-token number and the latency results
would be measuring the internet.

![Architecture](figures/07_architecture.png)

Every configuration ran the *same* 80 tasks, drawn once with a fixed seed and stratified
across four difficulty bands. Latency and token counts are captured per turn on the client;
prefix-cache hit rates and speculative acceptance come from the engine's own Prometheus
counters, since those are invisible from outside. Configs ran strictly one at a time — two
GPU containers sharing a host would make every latency number depend on what else was
running.

---

## What I'd flag about my own numbers

- **n=80 per configuration.** Accuracy differences under about ±5pp are sampling noise and
  I don't claim them. Only reasoning mode's +7.5pp clears that bar.
- **The baseline is deliberately naive** — prefix caching, chunked prefill and CUDA graphs
  explicitly disabled, because otherwise those three would each measure 1.0x against a
  reference point that already included them. My multiples are therefore larger than a
  vs-stock-vLLM comparison would give.
- **FP8 KV cache is missing, and that's my bug.** All four configs using it failed. My
  first diagnosis (a hardware limit) was wrong; the real cause was a missing `nvcc`,
  introduced by my own earlier fix for a CUDA version mismatch. It also took down the
  original full-stack config.
- **NVFP4 untested** (needs Blackwell), **prefill/decode disaggregation untested** (needs
  2+ GPUs).
- **One model, one size, one GPU, one workload.** Do not extrapolate to 70B or MoE without
  re-measuring; MoE in particular is known to behave differently across batch sizes.

---

## The short version

Inference optimization looks like twenty competing techniques. It's really four questions:
*don't compute it twice, make each computation cheaper, get more per memory sweep, don't
let the GPU idle.* Figure out which bottleneck you actually have — one ratio tells you —
and most of the list becomes irrelevant.

Then measure the combination rather than the parts, because they interact in both
directions and the sign depends on mechanism: different bottlenecks stack cleanly, one
creating headroom for another amplifies, and one invalidating another's assumptions
destroys value.

And whatever you do, measure it against something that knows whether the answer was right.
Tokens per second will cheerfully tell you that a model which lost six points of accuracy
got faster.

---

*Harness, all 27 configurations, and every raw measurement: [GitHub](#). Qwen3-8B, vLLM
0.26, one Modal L40S, 80 Spider dev tasks, execution-match verification. Total GPU spend:
$3.67. Every chart is generated from captured run data; the architecture diagram is the
only schematic and is labelled as such.*

*Previously: [Reasoning Is a Setting, Not a Trait](#) — training a 1.5B model to reason
with RLVR, then metering every token of thinking at inference.*
