## solo

| Technique | Speedup | Accuracy | Δ acc (pp) | Tasks/hr | TTFT p50 | TPOT | $/1k correct |
|---|---|---|---|---|---|---|---|
| Prompt compression | 2.24x | 63.7% | +5.0 | 3,569 | 133 ms | 28.0 ms | $0.86 |
| FP8 W8A8 | 2.23x | 58.8% | +0.0 | 3,555 | 235 ms | 31.2 ms | $0.93 |
| DFlash spec decode | 1.89x | 60.0% | +1.2 | 3,002 | 474 ms | 29.8 ms | $1.08 |
| EAGLE-3 spec decode | 1.66x | 56.2% | -2.5 | 2,643 | 451 ms | 27.4 ms | $1.31 |
| N-gram spec decode | 1.59x | 58.8% | +0.0 | 2,528 | 280 ms | 35.8 ms | $1.31 |
| Prefix caching | 1.50x | 61.3% | +2.5 | 2,388 | 76 ms | 24.3 ms | $1.33 |
| INT4 W4A16 | 1.38x | 55.0% | -3.7 | 2,189 | 269 ms | 29.7 ms | $1.62 |
| CUDA graphs | 1.05x | 58.8% | +0.0 | 1,668 | 277 ms | 38.7 ms | $1.99 |
| Chunked prefill | 1.00x | 63.7% | +5.0 | 1,598 | 322 ms | 37.9 ms | $1.92 |
| Baseline (BF16, all off) | 1.00x | 58.8% | +0.0 | 1,591 | 281 ms | 39.8 ms | $2.09 |
| Reasoning enabled | 0.32x | 66.2% | +7.5 | 506 | 333 ms | 28.7 ms | $5.82 |

## composition

| Stacked config | Predicted | Measured | Efficiency | Lost | Accuracy |
|---|---|---|---|---|---|
| Full stack (n-gram) | 5.61x | 3.97x | 71% | 1.64x | 57.5% |
| FP8 + EAGLE-3 | 3.71x | 2.66x | 72% | 1.05x | 57.5% |
| Full stack (no FP8 KV) | 5.87x | 4.84x | 82% | 1.03x | 60.0% |
| INT4 + EAGLE-3 | 2.29x | 2.04x | 89% | 0.24x | 52.5% |
| Full stack (DFlash) | 6.67x | 6.00x | 90% | 0.67x | 56.2% |
| EAGLE-3 @ concurrency 4 | 1.41x | 1.38x | 97% | 0.04x | 57.5% |
| Prefix caching + FP8 | 3.35x | 3.37x | 100% | -0.02x | 58.8% |
| EAGLE-3 @ concurrency 16 | 1.77x | 1.78x | 101% | -0.01x | 60.0% |
| Prefix caching + chunked prefill | 1.51x | 1.54x | 102% | -0.03x | 58.8% |
| EAGLE-3 @ concurrency 32 | 1.81x | 1.87x | 103% | -0.06x | 62.5% |
| EAGLE-3 @ concurrency 1 | 0.50x | 0.58x | 115% | -0.08x | 61.3% |
| Prefix caching + EAGLE-3 | 2.49x | 3.52x | 141% | -1.02x | 60.0% |

## spec

| Config | Accept. rate | Accept. length | Speedup | Output tok/s | Accuracy |
|---|---|---|---|---|---|
| DFlash spec decode | 31% | 3.20 | 1.89x | 262 | 60.0% |
| INT4 + EAGLE-3 | 62% | 2.87 | 2.04x | 304 | 52.5% |
| EAGLE-3 spec decode | 62% | 2.85 | 1.66x | 253 | 56.2% |
| EAGLE-3 @ concurrency 16 | 61% | 2.84 | 1.78x | 270 | 60.0% |
| EAGLE-3 @ concurrency 1 | 61% | 2.83 | 0.58x | 84 | 61.3% |
| EAGLE-3 @ concurrency 4 | 61% | 2.82 | 1.38x | 200 | 57.5% |
| Prefix caching + EAGLE-3 | 60% | 2.79 | 3.52x | 500 | 60.0% |
| EAGLE-3 @ concurrency 32 | 58% | 2.75 | 1.87x | 244 | 62.5% |
| Full stack (no FP8 KV) | 58% | 2.73 | 4.84x | 598 | 60.0% |
| N-gram spec decode | 57% | 2.71 | 1.59x | 229 | 58.8% |
| Full stack (DFlash) | 24% | 2.67 | 6.00x | 639 | 56.2% |
| Full stack (n-gram) | 51% | 2.54 | 3.97x | 484 | 57.5% |
| FP8 + EAGLE-3 | 51% | 2.53 | 2.66x | 265 | 57.5% |

## full

| Rank | Config | $/1k correct | Accuracy | Speedup | Output tok/s | Accept. len | Cache hit |
|---|---|---|---|---|---|---|---|
| 1 | Full stack (DFlash) | $0.36 | 56.2% | 6.00x | 639 | 2.67 | 93% |
| 2 | Full stack (no FP8 KV) | $0.42 | 60.0% | 4.84x | 598 | 2.73 | 93% |
| 3 | Full stack (n-gram) | $0.54 | 57.5% | 3.97x | 484 | 2.54 | 94% |
| 4 | Prefix caching + EAGLE-3 | $0.58 | 60.0% | 3.52x | 500 | 2.79 | 93% |
| 5 | Prefix caching + FP8 | $0.62 | 58.8% | 3.37x | 326 | — | 94% |
| 6 | FP8 + EAGLE-3 | $0.80 | 57.5% | 2.66x | 265 | 2.53 | — |
| 7 | Prompt compression | $0.86 | 63.7% | 2.24x | 257 | — | — |
| 8 | FP8 W8A8 | $0.93 | 58.8% | 2.23x | 218 | — | — |
| 9 | EAGLE-3 @ concurrency 32 | $1.05 | 62.5% | 1.87x | 244 | 2.75 | — |
| 10 | DFlash spec decode | $1.08 | 60.0% | 1.89x | 262 | 3.20 | — |
| 11 | INT4 + EAGLE-3 | $1.14 | 52.5% | 2.04x | 304 | 2.87 | — |
| 12 | EAGLE-3 @ concurrency 16 | $1.15 | 60.0% | 1.78x | 270 | 2.84 | — |
| 13 | EAGLE-3 spec decode | $1.31 | 56.2% | 1.66x | 253 | 2.85 | — |
| 14 | N-gram spec decode | $1.31 | 58.8% | 1.59x | 229 | 2.71 | — |
| 15 | Prefix caching | $1.33 | 61.3% | 1.50x | 222 | — | 93% |
| 16 | Prefix caching + chunked prefill | $1.36 | 58.8% | 1.54x | 217 | — | 93% |
| 17 | EAGLE-3 @ concurrency 4 | $1.55 | 57.5% | 1.38x | 200 | 2.82 | — |
| 18 | INT4 W4A16 | $1.62 | 55.0% | 1.38x | 173 | — | — |
| 19 | Batch (concurrency 32) | $1.84 | 61.3% | 1.09x | 151 | — | — |
| 20 | Batch (concurrency 16) | $1.88 | 61.3% | 1.07x | 152 | — | — |
| 21 | Chunked prefill | $1.92 | 63.7% | 1.00x | 162 | — | — |
| 22 | CUDA graphs | $1.99 | 58.8% | 1.05x | 150 | — | — |
| 23 | Baseline (BF16, all off) | $2.09 | 58.8% | 1.00x | 149 | — | — |
| 24 | Batch (concurrency 4) | $2.40 | 60.0% | 0.85x | 120 | — | — |
| 25 | EAGLE-3 @ concurrency 1 | $3.47 | 61.3% | 0.58x | 84 | 2.83 | — |
| 26 | Reasoning enabled | $5.82 | 66.2% | 0.32x | 247 | — | — |
| 27 | Batch (concurrency 1) | $6.51 | 62.5% | 0.30x | 44 | — | — |
