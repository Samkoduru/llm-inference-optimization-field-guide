"""Modal app: run one vLLM configuration end-to-end and return its metrics.

Everything -- the vLLM server, the agent loop, the SQLite databases and the verifier --
lives inside a single container. That is deliberate: if the benchmark client ran on a
laptop, home-to-datacentre round trips would be baked into every TTFT number and the
latency results would measure the internet rather than the serving stack.

Cost control, given a $28 ceiling:
  * weights live on a persistent Volume, so 28 configs download the 5 checkpoints once
  * the SQLite fixtures live on a Volume too, not in the image
  * the container is torn down between configs so nothing idles on a GPU
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "inference-opt-bench"

VLLM_VERSION = "0.26.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

# --- Image ---------------------------------------------------------------------------
# No CUDA base image on purpose. The vLLM 0.26 wheels link against libcudart.so.13, so
# pinning a CUDA 12.x base produced "libcudart.so.13: cannot open shared object file" on
# every launch. Starting from debian_slim lets torch's own nvidia-*-cu13 pip wheels supply
# the runtime, which keeps the wheel and its CUDA libraries in lockstep by construction.

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .uv_pip_install(
        f"vllm=={VLLM_VERSION}",
        "huggingface_hub[hf_transfer]>=0.34.0",
        "openai>=1.60.0",
        "numpy",
        # nvcc, supplied as a wheel rather than by a CUDA devel base image. FP8 KV cache
        # JIT-compiles its kernels, so without a compiler every --kv-cache-dtype fp8 run
        # dies with "Could not find nvcc". Dropping the CUDA base image (to fix the
        # libcudart.so.13 mismatch) is what removed it; this puts it back without
        # reintroducing a second, conflicting CUDA runtime.
        "nvidia-cuda-nvcc",
    )
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        # FlashInfer's fused top-k/top-p sampler crashes on Ada (sm89): every config died
        # inside flashinfer.sampling.top_k_top_p_sampling_from_logits once the engine had
        # loaded. Fall back to vLLM's native PyTorch sampler. This is a correctness fix,
        # not a tuning knob -- and since it is set identically for all 28 configs it
        # cannot bias any comparison between them.
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "CUDA_HOME": "/usr/local/cuda",
        # The attention backend is deliberately NOT forced. Ada lacks some kernels the
        # newer backends assume, and a hard-coded choice that silently fails for one arm
        # would be a confound. vLLM's selection is logged per config instead.
    })
    .run_commands(
        "python -c \"import pathlib,sys;"
        "c=[p for p in pathlib.Path(sys.prefix,'lib','python3.12','site-packages','nvidia')"
        ".rglob('bin/nvcc')];"
        "print(c[0].parent.parent if c else 'NONE')\" > /tmp/cudadir",
        "test \"$(cat /tmp/cudadir)\" != NONE && ln -sfn \"$(cat /tmp/cudadir)\" /usr/local/cuda || true",
        "ls -l /usr/local/cuda/bin/nvcc && /usr/local/cuda/bin/nvcc --version | tail -2",
    )
    # Harness source is added last so editing it doesn't invalidate the heavy layers.
    .add_local_dir(REPO_ROOT / "src", "/root/src")
)

app = modal.App(APP_NAME, image=vllm_image)

hf_cache = modal.Volume.from_name("inference-opt-hf-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("inference-opt-data", create_if_missing=True)
results_vol = modal.Volume.from_name("inference-opt-results", create_if_missing=True)

HF_CACHE = "/hf-cache"
DATA_DIR = "/data"
RESULTS_DIR = "/results"

secrets = [modal.Secret.from_name("llm-api-keys")]

GPU = os.environ.get("BENCH_GPU", "L40S")


# --- Model prefetch ------------------------------------------------------------------

@app.function(
    volumes={HF_CACHE: hf_cache},
    secrets=secrets,
    timeout=60 * 60,
    cpu=8.0,
)
def prefetch_models(models: list[str]):
    """Download checkpoints once into the shared Volume.

    Runs CPU-only. Downloading on a GPU container would burn L40S-hours on network I/O,
    which at $1.95/hr is the single easiest way to waste this budget.
    """
    from huggingface_hub import snapshot_download

    os.environ["HF_HOME"] = HF_CACHE
    out = {}
    for m in models:
        t0 = time.time()
        p = snapshot_download(m, token=os.environ.get("HF_TOKEN"))
        size = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
        out[m] = {"path": p, "gb": round(size / 1e9, 2), "secs": round(time.time() - t0, 1)}
        print(f"[prefetch] {m}: {out[m]['gb']} GB in {out[m]['secs']}s")
    hf_cache.commit()
    return out


@app.function(volumes={DATA_DIR: data_vol}, timeout=60 * 30, cpu=4.0)
def upload_spider(payload: bytes):
    """Unpack the Spider archive (databases + dev.json + tables.json) into the Volume."""
    import io
    import zipfile

    target = Path(DATA_DIR)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        z.extractall(target)
    data_vol.commit()
    root = target / "spider_data"
    ndb = len(list((root / "database").glob("*/*.sqlite")))
    print(f"[spider] extracted to {root}, {ndb} sqlite files")
    return {"root": str(root), "n_sqlite": ndb}


# --- vLLM server lifecycle -----------------------------------------------------------

def _diagnose(log_path: str) -> str:
    """Pull the lines that actually name the failure out of a vLLM crash log.

    A raw tail is close to useless here: vLLM's EngineCore is a subprocess whose final
    buffered writes are often lost when it dies, so the tail regularly ends mid-traceback
    with the exception type missing. Grepping for error-shaped lines across the whole log
    surfaces the cause even when the last write never landed.
    """
    try:
        text = Path(log_path).read_text(errors="replace")
    except Exception as e:
        return f"(could not read log: {e})"

    keys = ("Error", "error:", "Exception", "Traceback", "assert", "Failed", "FAILED",
            "unrecognized", "not supported", "No module", "CUDA", "out of memory")
    hits = [ln.strip() for ln in text.splitlines() if any(k in ln for k in keys)]
    seen, uniq = set(), []
    for h in hits:
        if h not in seen:
            seen.add(h)
            uniq.append(h)

    return (f"--- error lines ({len(uniq)}) ---\n" + "\n".join(uniq[-25:])
            + f"\n--- last 2500 chars ---\n{text[-2500:]}")


def _start_server(args: list[str], port: int = 8000, log_path: str = "/tmp/vllm.log"):
    """Launch `vllm serve` and block until /health responds."""
    import subprocess
    import urllib.request

    cmd = ["vllm", "serve", *args, "--port", str(port), "--host", "127.0.0.1"]
    print("[server] " + " ".join(cmd), flush=True)

    logf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)

    t0 = time.time()
    deadline = t0 + 15 * 60
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            # The child writes straight to the fd; give it a moment to drain before
            # reading, otherwise the tail truncates mid-line and hides the actual
            # argparse error (which is exactly what happened the first time round).
            logf.flush()
            os.fsync(logf.fileno())
            time.sleep(1.0)
            raise RuntimeError(
                f"vLLM exited with code {proc.returncode}.\n{_diagnose(log_path)}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    boot = time.time() - t0
                    print(f"[server] healthy after {boot:.1f}s", flush=True)
                    return proc, logf, boot
        except Exception:
            time.sleep(3)

    proc.kill()
    raise TimeoutError(f"vLLM did not become healthy in 15 min.\n{_diagnose(log_path)}")


def _scrape_metrics(port: int = 8000) -> dict:
    """Pull vLLM's Prometheus counters.

    These are the only trustworthy source for prefix-cache hit rate and speculative
    decoding acceptance -- both are engine-internal and invisible from the client side.
    """
    import urllib.request

    want_prefixes = (
        "vllm:prefix_cache_queries", "vllm:prefix_cache_hits",
        "vllm:spec_decode_num_accepted_tokens", "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_drafts", "vllm:num_preemptions",
        "vllm:gpu_cache_usage_perc", "vllm:gpu_prefix_cache_hit_rate",
    )
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                if not line.startswith(want_prefixes):
                    continue
                name, _, val = line.rpartition(" ")
                base = name.split("{")[0]
                try:
                    out[base] = out.get(base, 0.0) + float(val)
                except ValueError:
                    pass
    except Exception as e:
        out["scrape_error"] = str(e)
    return out


class _VramSampler:
    """Poll nvidia-smi on a thread and keep the maximum.

    torch.cuda.max_memory_allocated() reports 0 here: vLLM runs as a *subprocess*, so the
    benchmark process holds no CUDA allocations of its own and has no visibility into the
    engine's allocator. nvidia-smi is the only source that sees the real device usage.
    """

    def __init__(self, interval_s: float = 2.0):
        self.interval_s = interval_s
        self.peak_mib = 0
        self._stop = None
        self._thread = None

    @staticmethod
    def _used_mib() -> int:
        import subprocess

        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            )
            return int(r.stdout.strip().splitlines()[0])
        except Exception:
            return 0

    def start(self):
        import threading

        self._stop = threading.Event()

        def loop():
            while not self._stop.is_set():
                self.peak_mib = max(self.peak_mib, self._used_mib())
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self.snapshot()

    def snapshot(self) -> dict:
        import subprocess

        name, total = "", 0
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            )
            parts = r.stdout.strip().splitlines()[0].split(",")
            name, total = parts[0].strip(), int(parts[1])
        except Exception:
            pass
        return {
            "device": name,
            "peak_used_gb": round(self.peak_mib / 1024, 2),
            "total_gb": round(total / 1024, 2),
        }


# --- The benchmark function ----------------------------------------------------------

@app.function(
    gpu=GPU,
    volumes={HF_CACHE: hf_cache, DATA_DIR: data_vol, RESULTS_DIR: results_vol},
    secrets=secrets,
    timeout=60 * 90,
    cpu=8.0,
    memory=32768,
)
def run_config(config_name: str, n_tasks: int = 80, max_turns: int = 6, tag: str = "main") -> dict:
    """Serve one configuration, run the fixed task set against it, return metrics."""
    import asyncio
    import sys

    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = HF_CACHE

    from openai import AsyncOpenAI
    from src.bench.configs import BY_NAME
    from src.harness import spider as sp
    from src.harness.agent import run_all

    cfg = BY_NAME[config_name]
    spider_root = Path(DATA_DIR) / "spider_data"

    schemas = sp.load_schemas(spider_root)
    tasks = sp.subsample(sp.load_tasks(spider_root), n=n_tasks, spider_root=spider_root)
    db_ids = sorted({t.db_id for t in tasks})
    print(f"[bench] {config_name}: {len(tasks)} tasks across {len(db_ids)} databases", flush=True)

    schema_cards = {
        d: sp.render_schema_card(schemas[d], spider_root=spider_root) for d in db_ids
    }
    system_prompt = None
    if cfg.lean_prompt:
        # Application-layer compression: strip the few-shot examples (83% of the shared
        # prefix by measurement) and prune the schema to plausibly-relevant tables.
        from src.harness.compress import prune_schema_cards
        from src.harness.prompts import SYSTEM_PROMPT_LEAN

        system_prompt = SYSTEM_PROMPT_LEAN
        schema_cards = prune_schema_cards(schemas, schema_cards, tasks, spider_root)

    proc = logf = None
    gpu_snapshot: dict = {}
    try:
        proc, logf, boot_s = _start_server(cfg.server_args())

        client = AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=600.0)

        # Warm up so the first measured task doesn't absorb one-off CUDA graph capture
        # and autotuning. Uses a throwaway prompt, never a benchmark task.
        try:
            asyncio.run(client.chat.completions.create(
                model="target", messages=[{"role": "user", "content": "SELECT 1"}],
                max_tokens=8, temperature=0.0,
            ))
        except Exception as e:
            print(f"[warmup] ignored: {e}", flush=True)

        vram = _VramSampler().start()
        m_before = _scrape_metrics()
        t0 = time.perf_counter()
        results = asyncio.run(run_all(
            client, "target", tasks, schemas, schema_cards, spider_root,
            cfg.sampling(), concurrency=cfg.concurrency, max_turns=max_turns,
            system_prompt=system_prompt,
        ))
        wall_s = time.perf_counter() - t0
        m_after = _scrape_metrics()
        gpu_snapshot = vram.stop()

    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except Exception:
                proc.kill()
        if logf is not None:
            logf.close()

    payload = {
        "config": config_name,
        "label": cfg.label,
        "family": cfg.family,
        "model": cfg.model,
        "gpu": GPU,
        "concurrency": cfg.concurrency,
        "predicts": cfg.predicts,
        "note": cfg.note,
        "n_tasks": len(tasks),
        "max_turns": max_turns,
        "boot_s": round(boot_s, 1),
        "wall_s": round(wall_s, 2),
        "server_args": cfg.server_args(),
        "metrics_before": m_before,
        "metrics_after": m_after,
        "gpu_snapshot": gpu_snapshot,
        "vllm_version": VLLM_VERSION,
        "results": [r.to_dict() for r in results],
    }

    out_dir = Path(RESULTS_DIR) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{config_name}.json").write_text(json.dumps(payload, indent=2))
    results_vol.commit()

    acc = sum(r.correct for r in results) / max(len(results), 1)
    print(f"[bench] {config_name}: acc={acc:.1%} wall={wall_s:.1f}s boot={boot_s:.1f}s", flush=True)
    return {k: v for k, v in payload.items() if k != "results"} | {"accuracy": acc}


@app.function(volumes={RESULTS_DIR: results_vol}, timeout=60 * 10)
def fetch_results(tag: str = "main") -> dict[str, str]:
    """Return every result JSON for a run tag so it can be written to the local repo."""
    out = {}
    d = Path(RESULTS_DIR) / tag
    if d.exists():
        for f in sorted(d.glob("*.json")):
            out[f.name] = f.read_text()
    return out
