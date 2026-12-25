# Single-Layer Falsification Before TP=2 Integration: Provenance of `TCQ8` (2.375 bpp), Bit-Exact `XBT1`, and `XPv4` Chunk-AABB Attention on DGX Spark (`GB10 sm_121`)

**Author:** Romain Abdel-Aal (`bahira`)  
**Date:** December 2026  
**Repository:** `https://github.com/bahira/xeno-serve-bench` (`MIT`)  
**Status:** Technical specification + measured CPU reference + VRAM-guarded (`< 256 MiB`) CUDA dry-run harness for co-resident `TP=2` servers (live `:8888` GB10 run pending quiet slot)

---

## Abstract

Integrating compressed GEMV kernels (`TCQ8`, `XBT1`) and exact branch-and-bound attention (`XPv4`) into a live streaming Tensor-Parallel (`TP=2`) inference backend requires separating headline BF16-relative speedups from real end-to-end gains against quantized serving baselines. This paper traces the complete clean-room provenance of `TCQ8` (`432.9 eff-GB/s`, `2.66×` vs BF16 on NVIDIA DGX Spark `GB10 sm_121`), applies a strict bandwidth-and-accuracy falsification model comparing `16.0 bpp` (BF16), `2.90 bpw` (Mode C `TP=2` EXL3), `2.375 bpp` (`TCQ8`), and `1.55 bpw` (One-Spark EXL3), and specifies a zero-dependency `< 256 MiB` VRAM-guarded single-layer micro-benchmark (`cuda/serve_layer_bench.cu` + dual AVX2/scalar `src/serve_bench_cpu.c`) plus the `TP=2` serving bridge ABI. On measured CPU reference runs (`results/cpu_avx2_sample.json`), `TCQ8` reaches `1.69×–1.87×` pure (`1.67×–1.70×` e2e incl. `FWHT-128`) vs BF16 with `cos = 0.9463–0.9500` (`rel_l2 = 0.312–0.323`), while `XPv4` attention (`D=128, C=16`) achieves `15.93×–31.56×` speedup on peaked attention (`99.61%–99.98%` chunks pruned, `max_err = 0.00e+00`) and honest `0.67×–1.02×` fallback on uniform adversarial KV (`0.00%` pruned, `max_err ≤ 3.91e-08`).

---

## 1. Motivation & The Serving Gap

Across the `bahira/*` XENO ecosystem, every individual systems primitive exists and is CI-verified:
- Lossless BF16 containers and decoders (`bahira/xeno`, `XNT1` mode 3 `v7e4` at `38.586 GB/s` on `GB10 sm_121`)
- Compressed virtual memory & zero-unpack GEMV (`bahira/xeno-osfs`, `XVM v6`: `XBT1` + `TCQ8`)
- Exact out-of-core / KV-cache branch-and-bound pruning (`bahira/xeno`, `XPv4` chunk-AABB)
- Lossless `ggml`/GGUF sidecars (`bahira/xeno-llamacpp`)
- Certified `DGX Spark` model stacks (`Levier-IA`)

However, **none of the core repositories is a full streaming `TP=2` serving backend** comparable to `TensorFold` (note: `bahira/TensorFold` is an Apple Silicon / MLX Zig fork of `ashhart/TensorFold`, whereas the DGX Spark `GB10` `:8888` serving stack hosts a resident `TP=2` `DeepSeek-V4.1` checkpoint consuming `~115 GB / 121 GiB` unified LPDDR5X). When the GPU sits at `~96%` memory occupancy, blindly launching an integration or even a naive benchmark risks OOMing the live server.

Before chaining any kernel into a `TP=2` backend, two questions must be answered honestly:
1. **Where does the quoted `TCQ8 (2.66×)` figure actually come from?**
2. **What is its real ceiling against the already-quantized baseline running on `:8888`, and how do we measure a single real layer safely under `< 256 MiB` VRAM?**

---

## 2. Exact Clean-Room Provenance of `TCQ8`

`TCQ8` combines three classical signal-processing ideas in a clean-room C/CUDA implementation:
1. **Trellis-Coded Quantization** (Marcellin & Fischer, 1990) with an **8-state Ungerboeck bitshift trellis** and Viterbi encoder over 64-weight blocks.
2. **Hadamard-128 incoherence rotation (`FWHT-128`)** to spread outlier weight energy before quantization (QTIP-family design, zero third-party code copied).
3. **8-level Gaussian Lloyd-Max `NF3` centroids**: `[-1.7479, -1.0500, -0.5006, -0.1748, 0.1748, 0.5006, 1.0500, 1.7479]` with closed-form OLS BF16 scale refinement.

Exact byte-aligned storage rate:
- `16 B` packed 2-bit trellis symbols (`64` weights)
- `1 B` initial trellis state (`s0 ∈ [0..7]`)
- `2 B` BF16 block scale
- Total = **`19 B / 64 weights = 2.375 bpp`** (`2.297 bpp` logical before byte alignment; **`6.737×`** smaller than BF16, **`13.474×`** smaller than FP32).

Repository lineage inside `bahira/*`:

| Stage | Repository / File | Commit | Key Milestone |
| :--- | :--- | :--- | :--- |
| 1. CPU prototype | `bahira/xeno-arch` (`native/xeno_soma_quant.c`) | — | 8-state Ungerboeck trellis + `NF3` + `Had128` + `8×256` Super-LUT + OLS scale |
| 2. AVX-512F `B5` | `bahira/xeno-arch` (`native/xib4_fused_quant.c`) | — | `TCQ8-AVX512-Direct`, register-only `VPERMPS` (zero L1 LUT), `22.85×` vs scalar (`2048²`) |
| 3. `XVM v6` CPU | `bahira/xeno-osfs` (`osfs/vm/xvm_v6_cert.h`) | `94d49a8` | `XVM_CODEC_TCQ8`, zero-unpack virtual execution inside `2 MiB` window |
| 4. `GB10` CUDA | `bahira/xeno-osfs` (`cuda/xvm_v6_dgx_spark.cu`) | `4dcaf96` | `k_tcq8_gemv`: 1 warp/row, `uint4` loads, L1-cached `__ldg` `float4` LUTs |
| 5. `2.66×` log | `bahira/xeno-osfs/README.md`, `bahira/xeno/recipes/dgx-spark/RESULTS_DGX_SPARK_GB10.md` | `b38b0cc`, `988ccb2` | `sparks-1` (`GB10 sm_121`, CUDA `13.0.88`): **`432.9 eff-GB/s` (`2.66×` vs BF16)** at `8192²` |

---

## 3. Analytical Falsification: Four Traps in Quoting `2.66×`

Let $b_{\text{base}}$ be the effective bits-per-weight of the *current* serving baseline and $b_{\text{TCQ8}} = 2.375\text{ bpp}$. Assuming pure memory-bandwidth-bound GEMV, the hard upper bound on speedup from weight compression alone is:

$$\text{Ceil}_{\text{BW}} = \frac{b_{\text{base}}}{b_{\text{TCQ8}}}$$

| Baseline Regime | $b_{\text{base}}$ | $\text{Ceil}_{\text{BW}}$ for `TCQ8` (`2.375 bpp`) | Verdict |
| :--- | ---: | ---: | :--- |
| Unquantized BF16 | `16.00 bpp` | **`6.737×`** | Huge headroom (theoretical) |
| Mode C `TP=2` EXL3 | `2.90 bpw` | **`1.221×`** | Modest ceiling; decode overhead eats margin |
| One-Spark EXL3 | `1.55 bpw` | **`0.653×`** | **Byte regression** (`TCQ8` reads `1.53×` more bytes) |

Four concrete failure modes must be checked by measurement before integrating `TCQ8`:
1. **Lossy quality gap:** `TCQ8` without Hessian/GPTQ calibration yields `cos = 0.9463–0.9500` (`rel_l2 = 0.312–0.323`), unlike `XBT1` (`err ≤ 9.54e-07`, bit-exact). Uncalibrated `TCQ8` risks perplexity drift.
2. **Baseline mismatch:** `2.66×` is measured against a naive 1-warp/row BF16 GEMV (`k_bf16_gemv_ref`), *not* against EXL3 `2.9/1.55 bpw` or batched cuBLAS/CUTLASS (`M > 1`).
3. **Small-matrix L2 regression:** On archived `GB10` runs (`b38b0cc`), `TCQ8` drops to **`0.60×` vs BF16** on `1024²` (`204.4` vs `340.1 GB/s`) because L2-hot BF16 beats trellis decode latency. It only wins once matrices turn LPDDR5X-bound (`≥ 4096²`).
4. **Excluded input rotation cost:** `k_tcq8_gemv` in `xvm_v6_dgx_spark.cu` assumes pre-rotated `xh = FWHT-128(x)`. Our harness measures **both** `ms_pure` and `ms_e2e` (including `k_fwht128_vec`).

By contrast, **`XPv4` chunk-AABB attention** (`D=128, C=16`) is **mathematically exact** up to the chosen tail threshold $\tau = m - 18$ ($\exp(-18) \approx 1.5 \times 10^{-8}$): for any chunk with axis-aligned bounds $[\mathbf{l}_c, \mathbf{u}_c]$,

$$\max_{\mathbf{k} \in \text{chunk } c} \mathbf{q}^\top \mathbf{k} \;\le\; \sum_{d=0}^{D-1} \max(q_d l_{c,d},\; q_d u_{c,d}) \;=\; \text{UB}_c.$$

If $\text{UB}_c < m - 18$, the entire chunk of $C=16$ tokens is skipped without touching $K_c$ or $V_c$. When attention is uniform/flat (adversarial control), `UB_c >= tau` for all chunks and the kernel falls back cleanly to an exact scan with `0%` silent corruption.

---

## 4. Measured Reference Results (Local CPU, This Session)

Exact outputs recorded by `src/serve_bench_cpu.c` (`gcc -std=c99 -O3 -DNDEBUG -Wall -Wextra -Werror`, `reps=3`, synthetic Gaussian weights / peaked & uniform KV controls). Receipts stored in [`results/cpu_avx2_sample.json`](results/cpu_avx2_sample.json) and [`results/cpu_scalar_sample.json`](results/cpu_scalar_sample.json).

### 4.1 CPU GEMV Shootout (`AVX2-FMA` / `scalar`)

| Shape | ISA | `BF16` (`16.0 bpp`) | `XBT1` (`12.01 bpp`, bit-exact) | `TCQ8` pure (`2.375 bpp`) | `TCQ8` e2e (`+FWHT-128`) | `TCQ8` `cos` / `rel_l2` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `1024×1024` | `avx2-fma` | `1.6318 ms` (`1.285 GB/s`) | `2.0983 ms` (`0.78×`, `err=1.19e-07`) | `0.8733 ms` (`1.87×`) | `0.9756 ms` (`1.67×`) | `0.9463` / `0.3234` |
| `4096×4096` | `avx2-fma` | `27.1421 ms` (`1.236 GB/s`) | `36.3138 ms` (`0.75×`, `err=9.54e-07`) | `16.1053 ms` (`1.69×`) | `15.9785 ms` (`1.70×`) | `0.9500` / `0.3122` |
| `1024×1024` | `scalar` | `1.6574 ms` (`1.265 GB/s`) | `2.3229 ms` (`0.71×`, `err=1.19e-07`) | `1.0261 ms` (`1.62×`) | `1.0367 ms` (`1.60×`) | `0.9463` / `0.3234` |
| `4096×4096` | `scalar` | `30.0557 ms` (`1.116 GB/s`) | `35.0623 ms` (`0.86×`, `err=9.54e-07`) | `15.4897 ms` (`1.94×`) | `15.4116 ms` (`1.95×`) | `0.9500` / `0.3122` |

*Parity note:* `AVX2-FMA` and `scalar` produce identical `TCQ8` cosines (`0.946252`, `0.950041`) and identical `XBT1` `max_err` (`1.192e-07`, `9.537e-07`).

### 4.2 CPU `XPv4` Attention Shootout (`D=128`, `C=16`, `AVX2-FMA`)

| `T` | Mode | Full Exact | `XPv4` Pruned | Speedup | Chunks Pruned | `max_err` |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `4096` | `peaked` | `0.2497 ms` | `0.0157 ms` | **`15.93×`** | `99.61%` | `0.000e+00` |
| `4096` | `uniform` (control) | `0.2204 ms` | `0.3265 ms` | `0.67×` | `0.00%` | `8.382e-09` |
| `16384` | `peaked` | `1.7432 ms` | `0.0552 ms` | **`31.56×`** | `99.90%` | `0.000e+00` |
| `16384` | `uniform` (control) | `1.6885 ms` | `1.6587 ms` | `1.02×` | `0.00%` | `6.752e-09` |
| `65536` | `peaked` | `7.3173 ms` | `0.3224 ms` | **`22.69×`** | `99.98%` | `0.000e+00` |
| `65536` | `uniform` (control) | `7.3880 ms` | `8.0890 ms` | `0.91×` | `0.00%` | `3.912e-08` |

### 4.3 Archived DGX Spark `GB10 sm_121` Baseline (from `xeno-osfs` `b38b0cc`)

These figures are **not** re-measured in this CPU-only VM; they are cited verbatim from `bahira/xeno-osfs/README.md` (`b38b0cc`) and `bahira/xeno/recipes/dgx-spark/RESULTS_DGX_SPARK_GB10.md` (`988ccb2`):
- `1024²`: `BF16 340.1 GB/s` | `XBT1 208.2 eff-GB/s` (`0.61×`, `err 5.96e-08`) | `TCQ8 204.4 eff-GB/s` (`0.60×`, `cos 0.9501`)
- `4096²`: `XBT1 199.8 eff-GB/s` (**`1.26×`**) | `TCQ8 425.8 eff-GB/s` (**`2.68×`**, `cos 0.9482`)
- `8192²`: `XBT1 209.4 eff-GB/s` (**`1.29×`**) | `TCQ8 432.9 eff-GB/s` (**`2.66×`**, `cos 0.9466`)

---

## 5. Safe Dry-Run Protocol (`< 256 MiB` VRAM) & TP=2 Bridge Plan

See [`docs/BRIDGE_SPEC_TP2.md`](docs/BRIDGE_SPEC_TP2.md) for the full ABI specification. Summary of recommended rollout order once `scripts/run_gb10_dryrun.sh` produces a live `GB10` receipt:

1. **`XPv4` KV-page pruning (`GO` candidate):** Zero weight-quality risk, exact tail bound (`exp(-18)`), highest payoff on long-context (`512K–1M`) streaming decode where KV bandwidth dominates.
2. **`XBT1` (`1.29×` bit-exact):** Drop-in replacement *only* for unquantized BF16 matrices (`lm_head`, MoE routers, embeddings) where `max_err < 1e-5` and shape `≥ 4096²`.
3. **`TCQ8` (`2.375 bpp`):** `CONDITIONAL` — **do not integrate** against `1.55 bpw` One-Spark; against `2.90 bpw` Mode C `TP=2`, gate strictly on (a) matrix `≥ 4096²`, (b) `ms_e2e` beating the actual EXL3 kernel, and (c) Hessian/GPTQ-calibrated perplexity parity.

---

## 6. Honest Limits

- **Live `:8888` `GB10` throughput unverified in this repo yet:** `cuda/serve_layer_bench.cu` is compiled in CI (`nvcc` `sm_75/80/90` + PTX `compute_90`) and ready to execute on `sparks-1` via `scripts/run_gb10_dryrun.sh`, but this environment has no GPU attached.
- **Single-head, batch-1 attention micro-bench:** `k_attn_xpv4_fp16` uses 1 block of 128 threads (`B=1, H=1, FP16`). Production GQA FlashDecoding overlaps multiple heads/splits across SMs; treat the micro-bench as a pruning-ratio and bound-overhead gate before writing a multi-head kernel.
- **Synthetic vs real weights:** Default shapes use Gaussian weights (`σ=0.02`); pass `--bf16-file <layer.bin> --shape R,C` on `sparks-1` to test real `DeepSeek-V4.1` / `Qwen4-35B` weight distributions and exception rates.
- **Single-threaded CPU reference:** `src/serve_bench_cpu.c` is intentionally single-threaded C99 to isolate per-core algorithm ratios and dual AVX2/scalar parity.

---

## References

- Marcellin, M. W. & Fischer, T. R. (1990). *Trellis Coded Quantization of Memoryless and Gauss-Markov Sources.* IEEE Trans. Communications, 38(1), 82–93.
- `bahira/xeno-arch`: `native/xeno_soma_quant.c`, `native/xib4_fused_quant.c` (`B5 TCQ8-AVX512-Direct`).
- `bahira/xeno-osfs`: `osfs/vm/xvm_v6_cert.h` (`94d49a8`), `cuda/xvm_v6_dgx_spark.cu` (`4dcaf96`), `README.md` (`b38b0cc`).
- `bahira/xeno`: `recipes/dgx-spark/RESULTS_DGX_SPARK_GB10.md` (`988ccb2`), `benchmarks/kv_attention_prune.c`.
