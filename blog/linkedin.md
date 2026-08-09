# LinkedIn post

> Three versions. **Version A is recommended** — it matches the field-guide framing of the
> post and leads with the mental model rather than a benchmark number, which is what makes
> it useful to people who don't already know the space.
>
> Attach `06_solo_leaderboard.png` with Version A (it shows speed *and* accuracy together),
> or `01_composition.png` with Version B.

---

## Version A — the field guide (recommended)

I spent a week learning LLM inference optimization and hit the problem everyone hits: it's
a pile of acronyms.

FP8. INT4. W4A16. EAGLE-3. Medusa. DFlash. PagedAttention. Chunked prefill. Continuous
batching. KV quantization. Prefill/decode disaggregation.

Every one has a blog post with a speedup number. None of them tell you which one YOU need.

After benchmarking 27 configurations, I think the confusion has one root cause: these are
answers to FOUR different questions, presented as one list.

𝗧𝗵𝗲 𝗺𝗲𝗻𝘁𝗮𝗹 𝗺𝗼𝗱𝗲𝗹 𝘁𝗵𝗮𝘁 𝗺𝗮𝗸𝗲𝘀 𝗶𝘁 𝘀𝗶𝗺𝗽𝗹𝗲

Generation has two phases that behave like different programs:

→ Prefill reads your prompt. All tokens at once. Compute-bound.
→ Decode writes the answer. One token at a time, dragging the whole model out of memory
for each one. Memory-bandwidth-bound.

That's it. That's the key. A technique that helps prefill does nothing for decode.
Quantization → cheaper math. Speculative decoding → more tokens per memory sweep. They're
not substitutes, they're different tools.

𝗧𝗵𝗲 𝗼𝗻𝗲 𝗻𝘂𝗺𝗯𝗲𝗿 𝘁𝗼 𝗺𝗲𝗮𝘀𝘂𝗿𝗲 𝗳𝗶𝗿𝘀𝘁

My agentic workload processed 744,594 prompt tokens to produce 27,044 output tokens.

𝟮𝟳.𝟱 𝘁𝗼𝗸𝗲𝗻𝘀 𝗶𝗻 𝗳𝗼𝗿 𝗲𝘃𝗲𝗿𝘆 𝟭 𝘁𝗼𝗸𝗲𝗻 𝗼𝘂𝘁.

That's an agent: a big system prompt + schema + history, re-sent every turn, to produce two
lines of SQL. Completely prefill-dominated — so decode optimizations were fighting for
scraps.

If you do long-form generation, your ratio inverts and so does your priority list. One line
of logging tells you which half of the field applies to you. Almost nobody measures it.

𝗪𝗵𝗮𝘁 𝗮𝗰𝘁𝘂𝗮𝗹𝗹𝘆 𝘄𝗼𝗻

The best single technique used no GPU feature at all: deleting few-shot examples from my
system prompt. 2.24x, no accuracy cost. Faster than FP8, faster than any speculator.

And I nearly aimed it at the wrong place — I'd built it to prune the database schema, then
measured that the system prompt was 83% of the prefix and the schema only 17%. My pruner
would have cut 0.6%.

Profile before you optimize. Still true in 2026.

Other things that surprised me:
• Continuous batching was the biggest lever of all (3.3x) — and nobody blogs about it,
because every framework already does it
• N-gram speculation hit 96% of a trained draft model's speedup with zero extra weights
• Chunked prefill — on by default, widely recommended — measured 1.00x on my workload. It
solves a problem I didn't have.
• Turning on reasoning cost 3.1x throughput and bought +7.5 points of accuracy. No GPU
technique I tested moved accuracy at all.

Full field guide in comments — including the part where stacking two techniques gave 141%
of predicted and another pair gave 72%.

Whole study cost $3.67 of GPU.

#LLM #MLOps #Inference #vLLM #AIEngineering

---

## Version B — the interaction finding

Everyone benchmarks inference optimizations one at a time.

Nobody runs them one at a time.

So I stacked 8 of them on an agentic workload and checked whether the speedups multiply
the way everyone assumes.

They don't — and not in the direction I expected:

→ Prefix caching + EAGLE-3: predicted 2.49x, measured 3.52x — 𝟭𝟰𝟭%
→ Prefix caching + FP8: predicted 3.35x, measured 3.37x — 𝟭𝟬𝟬%
→ FP8 + EAGLE-3: predicted 3.71x, measured 2.66x — 𝟳𝟮%

Same eight techniques. Three mechanisms:

𝟭. 𝗗𝗶𝗳𝗳𝗲𝗿𝗲𝗻𝘁 𝗯𝗼𝘁𝘁𝗹𝗲𝗻𝗲𝗰𝗸𝘀 → clean stacking. FP8 cuts compute, prefix caching cuts prefill.
Neither disturbs the other. This is the case the datasheet math assumes — and it was the
exception, not the rule.

𝟮. 𝗢𝗻𝗲 𝗰𝗿𝗲𝗮𝘁𝗲𝘀 𝗵𝗲𝗮𝗱𝗿𝗼𝗼𝗺 → amplification. Prefix caching deletes the prefill, leaving the
workload decode-dominated — exactly where speculation pays best. Amdahl's law running
backwards. Which means the ORDER you evaluate techniques in changes your conclusions about
them.

𝟯. 𝗢𝗻𝗲 𝗯𝗿𝗲𝗮𝗸𝘀 𝘁𝗵𝗲 𝗼𝘁𝗵𝗲𝗿'𝘀 𝗮𝘀𝘀𝘂𝗺𝗽𝘁𝗶𝗼𝗻𝘀 → destruction. That EAGLE-3 draft head was trained
against a BF16 target. Quantize the target, its output distribution shifts, the draft's
guesses stop matching. Acceptance length fell 11%.

The detail I didn't expect: 𝗜𝗡𝗧𝟰 𝗱𝗶𝗱 𝗻𝗼𝘁 𝗰𝗮𝘂𝘀𝗲 𝘁𝗵𝗶𝘀. Twice as aggressive on weights,
acceptance unchanged.

Because FP8-dynamic is W8A8 — it quantizes 𝘢𝘤𝘵𝘪𝘷𝘢𝘵𝘪𝘰𝘯𝘴. W4A16 is weight-only.

𝗔𝗰𝘁𝗶𝘃𝗮𝘁𝗶𝗼𝗻 𝗾𝘂𝗮𝗻𝘁𝗶𝘇𝗮𝘁𝗶𝗼𝗻 𝗯𝗿𝗲𝗮𝗸𝘀 𝘀𝗽𝗲𝗰𝘂𝗹𝗮𝘁𝗶𝘃𝗲 𝗱𝗲𝗰𝗼𝗱𝗶𝗻𝗴. 𝗪𝗲𝗶𝗴𝗵𝘁-𝗼𝗻𝗹𝘆 𝗱𝗼𝗲𝘀𝗻'𝘁.

Fewer bits was the safer choice. Opposite of the intuition.

If you're running a speculator alongside quantization, go check your acceptance length.

Full write-up in comments. $3.67 of GPU.

#LLM #Inference #MLOps #AIEngineering

---

## Version C — the metric

Tokens per second is a bad metric and it's the one everybody reports.

It has no correctness term. A technique that damages your model into producing longer,
worse answers scores 𝘣𝘦𝘵𝘵𝘦𝘳 on it.

So when I benchmarked 8 inference optimizations, I measured dollars per 𝗰𝗼𝗿𝗿𝗲𝗰𝘁 answer
instead — GPU time divided by problems actually solved, where "solved" means the generated
SQL returned the right rows from a real database. No LLM judge. No perplexity proxy.

The ranking changes.

INT4 + speculative decoding produces 304 output tokens/sec. Respectable. Mid-table.

It also has the worst accuracy of anything I tested — 52.5%, down 6 points from baseline.
On tokens/sec it looks like a reasonable engineering choice. On cost-per-correct-answer it
falls to 11th, because you're paying for tokens that are more often wrong.

Meanwhile the technique with the single biggest accuracy gain (+7.5 points, turning on
reasoning) is dead last on throughput at 0.32x. Ranked by speed it's the worst thing in the
study. Ranked by "can this thing answer the question" it's the best.

A metric without a correctness term cannot express that tradeoff. It can't even see it.

End to end I got $2.09 → $0.36 per 1,000 correct answers. 5.7x cheaper. But the number I
care about is that I 𝘬𝘯𝘰𝘸 what it cost in accuracy, because I measured it.

If you're tuning inference and don't have a task-level quality metric wired in, build one
before you start. Otherwise you won't notice the day an optimization quietly costs you six
points.

Full study in comments. $3.67 of GPU.

#LLM #Inference #MLOps #AIEngineering

---

## Comment to post underneath (all versions)

Field guide: [Medium link]
Code + all 27 raw result files: [GitHub link]

Setup, for anyone who wants to poke holes in it: Qwen3-8B, vLLM 0.26, single Modal L40S,
80 Spider dev tasks stratified by difficulty and held identical across every config, greedy
decoding, execution-match verification against real SQLite databases.

Two caveats I'd raise myself: the baseline deliberately disables prefix caching, chunked
prefill and CUDA graphs (all on by default in vLLM), so my multiples are larger than a
vs-defaults comparison would give. And at n=80, accuracy differences under ~5pp are noise
and I don't claim them.
