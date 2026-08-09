# LinkedIn

Three short options. No unicode bold, no arrow bullets, no emoji, no "here's what I
learned", no hashtag block. Pick one, paste it, put the Medium link in the post body
rather than the first comment — the reach penalty for external links is smaller than it
used to be, and burying it costs you clicks.

---

## Option A — the mistake (recommended)

> The best inference optimization I measured turned out to be deleting five examples from
> my system prompt. 2.24x throughput, no accuracy loss. Faster than FP8, faster than any
> speculative decoding setup I tried.
>
> I had already built a schema pruner for this, assuming the database schema was the bulk
> of the prompt. Then I checked: system prompt 83%, schema 17%. The pruner would have cut
> 0.6% of the tokens.
>
> Wrote up the whole thing — eleven techniques, measured on their own and stacked together,
> with a verifier that executes the SQL so every speedup has an accuracy number next to it.

*Why this one: it leads with you being wrong, which is the least AI-sounding thing you can
do, and the 83/17 detail is concrete enough that people remember it.*

---

## Option B — the technical finding

> Ran into something I didn't expect while benchmarking LLM inference optimizations.
>
> FP8 quantization broke speculative decoding. Draft acceptance fell 11% and about a third
> of the promised speedup went with it. INT4 did no damage at all, even though it is twice
> as aggressive on the weights.
>
> The difference is that FP8-dynamic quantizes activations and w4a16 doesn't. A draft model
> is trained to predict the target's output distribution, so it only notices the change
> that moves that distribution.
>
> If you are running a speculator alongside quantization, weight-only is the safer pick.
> Full write-up, code and raw numbers below.

*Why this one: most useful to people already deep in serving. Narrower audience, higher
credibility with the audience you actually want.*

---

## Option C — shortest

> Benchmarked eleven LLM inference optimizations, alone and then stacked, on a workload
> where I could check whether the answers were still correct.
>
> Stacked results landed anywhere between 72% and 141% of what the individual speedups
> predicted. Whether you gain or lose depends on whether the two techniques hit the same
> bottleneck, or one of them quietly changes something the other depends on.
>
> Field guide, code and all the raw measurements here.

*Why this one: 55 words. If you'd rather the post get out of the way of the link.*

---

## If you want a first comment

Keep it factual, not promotional:

> Setup for anyone who wants to check the numbers: Qwen3-8B on a single L40S, vLLM 0.26,
> 80 Spider dev tasks held identical across all 27 configs, greedy decoding, correctness by
> SQL execution match. Whole study cost $3.67 of GPU.

---

## Hashtags

Skip them, or use two. A block of eight reads as marketing. If you want any:
`#LLM #Inference`

---

# Which image to share

**The short answer: `12_interaction_mechanisms.png`.**

Most of the figures in this project were drawn for a blog, where the reader can zoom. On a
LinkedIn feed — where the majority of views are on a phone, and the image renders a few
hundred pixels wide — 9pt body text becomes an unreadable grey smudge. That rules out most
of them as standalone images.

| Figure | Works in feed? | Why |
|---|---|---|
| `12_interaction_mechanisms` | **Yes** | The three numbers (100% / 141% / 72%) are set huge. Legible at thumbnail size, and the whole argument is in those three numbers. |
| `06_solo_leaderboard` | Marginal | Two clean bar charts, but the technique labels are small. Fine on desktop, tight on mobile. |
| `09_prefill_vs_decode` | Not standalone | Genuinely the best teaching diagram, but it has too much small text for a feed image. Great as a carousel page. |
| `01_composition` | Not standalone | Bar labels too small; needs the surrounding explanation anyway. |
| `08_decision_guide` | No | Fourteen boxes of small text. Unreadable at feed size. |

**Pairings that work:**

- Option A (the mistake) → `06_solo_leaderboard`. It shows prompt compression sitting at
  the top of the speed chart with no accuracy penalty, which is exactly the claim.
- Option B (the finding) → `12_interaction_mechanisms`, or crop the acceptance-length bars
  out of `11_quantization_map`.
- Option C (short) → `12_interaction_mechanisms`.

**The better format, if you have ten more minutes:** LinkedIn document posts (upload a PDF)
render as a swipeable carousel, get more dwell time than single images, and — the part that
matters here — let people tap to zoom, which solves the small-text problem entirely. A
five-page deck would work well:

1. `09_prefill_vs_decode` — the mental model
2. `06_solo_leaderboard` — what each technique bought
3. `12_interaction_mechanisms` — the three ways they combine
4. `11_quantization_map` — the activation-quantization finding
5. `02_pareto_cost_per_correct` — cost per correct answer, plus the link

Say the word and I'll generate that PDF at the right page size.
