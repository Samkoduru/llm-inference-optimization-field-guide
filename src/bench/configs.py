"""The experiment matrix.

Every configuration differs from `baseline` by an explicitly named set of levers, so any
measured delta is attributable. The baseline deliberately turns *off* things vLLM v1
enables by default (prefix caching, chunked prefill, CUDA graphs) -- otherwise the
"speedup" of those techniques would be invisible, already baked into the reference point.

`predicts` lists the solo arms an interaction config is composed of. The headline chart
compares the product of those solo speedups against the interaction's measured speedup;
that gap is the thesis of the whole project.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- Checkpoints. One publisher, one calibration lineage. ----------------------------
BF16 = "Qwen/Qwen3-8B"
FP8 = "RedHatAI/Qwen3-8B-FP8-dynamic"
INT4 = "RedHatAI/Qwen3-8B-quantized.w4a16"
EAGLE3 = "RedHatAI/Qwen3-8B-speculator.eagle3"
DFLASH = "RedHatAI/Qwen3-8B-speculator.dflash"

ALL_MODELS = [BF16, FP8, INT4, EAGLE3, DFLASH]

MAX_MODEL_LEN = 16384
DEFAULT_CONCURRENCY = 8

# Greedy decoding everywhere. Sampling noise across arms would swamp the accuracy deltas
# we are trying to measure, and speculative decoding's correctness guarantee is cleanest
# under greedy. Any accuracy difference is therefore caused by the technique, not luck.
GREEDY = {"temperature": 0.0, "top_p": 1.0}


@dataclass
class Config:
    name: str
    family: str                              # baseline | solo | interaction
    label: str                               # human-readable, used in charts
    model: str = BF16
    prefix_caching: bool = False
    chunked_prefill: bool = False
    enforce_eager: bool = True               # eager == CUDA graphs OFF
    kv_cache_dtype: str = "auto"
    speculative: dict | None = None
    concurrency: int = DEFAULT_CONCURRENCY
    thinking: bool = False
    lean_prompt: bool = False
    predicts: list[str] = field(default_factory=list)
    note: str = ""

    # --- vLLM server arguments -------------------------------------------------------
    def server_args(self) -> list[str]:
        import json

        # Model is positional: vLLM 0.26 deprecates `--model` for `vllm serve`.
        # Request logging is off via --no-enable-log-requests (the old
        # --disable-log-requests was removed in 0.26).
        args = [
            self.model,
            "--max-model-len", str(MAX_MODEL_LEN),
            "--gpu-memory-utilization", "0.88",
            "--no-enable-log-requests",
            "--served-model-name", "target",
        ]
        args += ["--enable-prefix-caching"] if self.prefix_caching else ["--no-enable-prefix-caching"]
        args += ["--enable-chunked-prefill"] if self.chunked_prefill else ["--no-enable-chunked-prefill"]
        if self.enforce_eager:
            args += ["--enforce-eager"]
        if self.kv_cache_dtype != "auto":
            args += ["--kv-cache-dtype", self.kv_cache_dtype]
        if self.speculative:
            args += ["--speculative-config", json.dumps(self.speculative)]
        return args

    def sampling(self) -> dict:
        s = dict(GREEDY)
        # Qwen3 exposes a native thinking toggle through the chat template. Off by
        # default here: reasoning traces would add hundreds of tokens per turn and make
        # every latency number a measure of the reasoning budget rather than the serving
        # technique. The `think` arm turns it back on to price that choice explicitly.
        s["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.thinking}}
        return s


def _spec(model: str, n: int) -> dict:
    return {"model": model, "num_speculative_tokens": n}


NGRAM = {"method": "ngram", "num_speculative_tokens": 3,
         "prompt_lookup_min": 2, "prompt_lookup_max": 4}


# --- Solo arms -----------------------------------------------------------------------

SOLO: list[Config] = [
    Config("baseline", "baseline", "Baseline (BF16, all off)",
           note="Everything off: no prefix caching, no chunked prefill, eager mode."),

    Config("apc", "solo", "Prefix caching", prefix_caching=True,
           note="The lever for the repeated system prompt + schema card."),

    Config("chunked", "solo", "Chunked prefill", chunked_prefill=True,
           note="Interleaves prefill chunks with decode to cut head-of-line blocking."),

    Config("cudagraph", "solo", "CUDA graphs", enforce_eager=False,
           note="Removes per-step kernel launch overhead; pure decode win."),

    Config("fp8_w8a8", "solo", "FP8 W8A8", model=FP8,
           note="Ada supports FP8. Weights and activations both 8-bit."),

    Config("int4_w4a16", "solo", "INT4 W4A16", model=INT4,
           note="Weight-only 4-bit. Smallest memory, highest expected accuracy risk."),

    Config("fp8_kv", "solo", "FP8 KV cache", kv_cache_dtype="fp8",
           note="Halves KV bytes; decode is memory-bandwidth-bound so this should pay."),

    Config("eagle3", "solo", "EAGLE-3 spec decode", speculative=_spec(EAGLE3, 3),
           note="Draft head trained against Qwen3-8B BF16, 3 speculative tokens."),

    Config("dflash", "solo", "DFlash spec decode", speculative=_spec(DFLASH, 7),
           note="Modal's DFlash speculator, 7 speculative tokens."),

    Config("ngram", "solo", "N-gram spec decode", speculative=NGRAM,
           note="Free drafting from the prompt. Should shine on SQL, which echoes schema."),

    Config("think", "solo", "Reasoning enabled", thinking=True,
           note="Qwen3 thinking mode on. Prices test-time compute against accuracy."),

    Config("lean_prompt", "solo", "Prompt compression", lean_prompt=True,
           note="Strips few-shot examples and prunes the schema. Targets the system "
                "prompt, which measurement showed is ~83% of the shared prefix."),
]

# --- Concurrency sweep ---------------------------------------------------------------
# Modal's roofline (modal.com/blog/spec-is-all-u-need) predicts dense models improve
# monotonically with batch size while MoE models show a u-shaped curve. Qwen3-8B is
# dense, so this axis tests a published prediction on hardware they did not use.

CONCURRENCY_POINTS = [1, 4, 16, 32]

CONCURRENCY: list[Config] = [
    Config(f"conc{c}", "solo", f"Batch (concurrency {c})", concurrency=c,
           note="Continuous batching throughput/latency tradeoff.")
    for c in CONCURRENCY_POINTS
]

SPEC_VS_CONC: list[Config] = [
    Config(f"eagle3_conc{c}", "interaction", f"EAGLE-3 @ concurrency {c}",
           speculative=_spec(EAGLE3, 3), concurrency=c, predicts=["eagle3", f"conc{c}"],
           note="Does speculative decoding survive batching?")
    for c in CONCURRENCY_POINTS
]

# --- Interaction arms ----------------------------------------------------------------
# Each pair is here because it is *predicted to conflict*, not to confirm additivity.

INTERACTION: list[Config] = [
    Config("apc_eagle3", "interaction", "Prefix caching + EAGLE-3",
           prefix_caching=True, speculative=_spec(EAGLE3, 3), predicts=["apc", "eagle3"],
           note="APC removes prefill; spec decoding accelerates decode. Do gains overlap?"),

    Config("fp8_eagle3", "interaction", "FP8 + EAGLE-3",
           model=FP8, speculative=_spec(EAGLE3, 3), predicts=["fp8_w8a8", "eagle3"],
           note="Draft was trained on BF16 target. Documented acceptance-rate failure mode."),

    Config("fp8kv_eagle3", "interaction", "FP8 KV + EAGLE-3",
           kv_cache_dtype="fp8", speculative=_spec(EAGLE3, 3), predicts=["fp8_kv", "eagle3"],
           note="Lower KV precision should degrade draft acceptance."),

    Config("int4_eagle3", "interaction", "INT4 + EAGLE-3",
           model=INT4, speculative=_spec(EAGLE3, 3), predicts=["int4_w4a16", "eagle3"],
           note="Largest target/draft mismatch in the matrix."),

    Config("apc_chunked", "interaction", "Prefix caching + chunked prefill",
           prefix_caching=True, chunked_prefill=True, predicts=["apc", "chunked"],
           note="Both target prefill. Expect heavy overlap, not addition."),

    Config("fp8_fp8kv", "interaction", "FP8 weights + FP8 KV",
           model=FP8, kv_cache_dtype="fp8", predicts=["fp8_w8a8", "fp8_kv"],
           note="Compute-side and memory-side 8-bit, stacked."),

    Config("apc_fp8", "interaction", "Prefix caching + FP8",
           model=FP8, prefix_caching=True, predicts=["apc", "fp8_w8a8"],
           note="Orthogonal on paper: one cuts prefill, one cuts compute."),

    Config("full_stack", "interaction", "Full stack (everything on)",
           model=FP8, prefix_caching=True, chunked_prefill=True, enforce_eager=False,
           kv_cache_dtype="fp8", speculative=_spec(EAGLE3, 3),
           predicts=["apc", "chunked", "cudagraph", "fp8_w8a8", "fp8_kv", "eagle3"],
           note="The config a team would actually ship. FAILS on Ada -- FP8 KV cache is "
                "unsupported on this GPU. Kept in the matrix so the failure is on record."),

    # Ada cannot run an FP8 KV cache, which killed `full_stack` outright. This is the
    # same stack minus that one lever, so the headline "everything on" number is still
    # measurable on the hardware actually available.
    Config("full_stack_nokv", "interaction", "Full stack (no FP8 KV)",
           model=FP8, prefix_caching=True, chunked_prefill=True, enforce_eager=False,
           speculative=_spec(EAGLE3, 3),
           predicts=["apc", "chunked", "cudagraph", "fp8_w8a8", "eagle3"],
           note="The shippable stack on Ada: FP8 weights, prefix caching, chunked "
                "prefill, CUDA graphs, EAGLE-3. The headline number."),

    # The same stack with the drafting method swapped for the two that measured better
    # solo than EAGLE-3 did. Worth knowing whether the ranking survives stacking.
    Config("full_stack_dflash", "interaction", "Full stack (DFlash)",
           model=FP8, prefix_caching=True, chunked_prefill=True, enforce_eager=False,
           speculative=_spec(DFLASH, 7),
           predicts=["apc", "chunked", "cudagraph", "fp8_w8a8", "dflash"],
           note="Full stack using DFlash, which beat EAGLE-3 as a solo technique."),

    Config("full_stack_ngram", "interaction", "Full stack (n-gram)",
           model=FP8, prefix_caching=True, chunked_prefill=True, enforce_eager=False,
           speculative=NGRAM,
           predicts=["apc", "chunked", "cudagraph", "fp8_w8a8", "ngram"],
           note="Full stack with free drafting -- no extra weights at all."),
]


ALL_CONFIGS: list[Config] = SOLO + CONCURRENCY + SPEC_VS_CONC + INTERACTION

BY_NAME: dict[str, Config] = {c.name: c for c in ALL_CONFIGS}

# Configs sharing a model can run back-to-back without re-downloading weights; grouping
# the sweep this way is what keeps the whole thing inside a $28 budget.
def grouped_by_model(configs: list[Config] | None = None) -> dict[str, list[Config]]:
    out: dict[str, list[Config]] = {}
    for c in configs or ALL_CONFIGS:
        out.setdefault(c.model, []).append(c)
    return out


if __name__ == "__main__":
    print(f"{len(ALL_CONFIGS)} configs\n")
    for fam in ("baseline", "solo", "interaction"):
        cs = [c for c in ALL_CONFIGS if c.family == fam]
        print(f"--- {fam} ({len(cs)}) ---")
        for c in cs:
            print(f"  {c.name:20s} {c.label:34s} {c.model.split('/')[-1]}")
        print()
    for m, cs in grouped_by_model().items():
        print(f"{m:44s} {len(cs)} configs")
