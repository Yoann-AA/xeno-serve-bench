# `xeno-serve-bench`

[![CI](https://github.com/bahira/xeno-serve-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-serve-bench/actions/workflows/ci.yml)
[![CUDA Compile](https://github.com/bahira/xeno-serve-bench/actions/workflows/cuda-compile.yml/badge.svg)](https://github.com/bahira/xeno-serve-bench/actions/workflows/cuda-compile.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0d5c54.svg)](LICENSE)

> **VRAM-guarded (`< 256 MiB`) single-layer GEMV (`BF16` / `XBT1` / `TCQ8`) & `XPv4` attention micro-benchmark + technical paper + `TP=2` streaming serving bridge spec for NVIDIA DGX Spark (`GB10 sm_121`).**

Answers a concrete engineering question *before* building or patching a live `TP=2` serving backend (e.g., `:8888` running at `~96%` VRAM):
1. **Where does `TCQ8 (2.66× / 432.9 eff-GB/s)` come from?** Clean-room lineage from `xeno-arch` (`xeno_soma_quant.c` → `B5 TCQ8-AVX512-Direct`) through `xeno-osfs` (`XVM v6` `94d49a8`, vectorized CUDA `4dcaf96`, GB10 `b38b0cc`).
2. **Does it actually pay off against the serving baseline?** Evaluates `TCQ8` (`2.375 bpp`, lossy `cos ≈ 0.947`) against `16.0 bpp` BF16 (`6.737×` BW ceiling), `2.90 bpw` Mode C `TP=2` (`1.221×` ceiling), and `1.55 bpw` One-Spark (`0.653×` — **byte regression**), plus `XBT1` bit-exact and `XPv4` chunk-AABB attention (peaked vs uniform adversarial control).

---

## Architecture & Provenance Flow

```mermaid
flowchart LR
    A["xeno-arch<br/>xeno_soma_quant.c → B5 AVX-512F<br/>(2.375 bpp TCQ8, Had128+NF3)"] --> B["xeno-osfs<br/>XVM v6 (94d49a8) + CUDA (4dcaf96)<br/>GB10 432.9 eff-GB/s (2.66× BF16)"]
    C["xeno<br/>XPv4 chunk-AABB (C=16, τ=m-18)<br/>XNT1 mode 3 (38.59 GB/s)"] --> D["xeno-serve-bench<br/>&lt;256 MiB VRAM dry-run"]
    B --> D
    D --> E["scripts/go_nogo_eval.py<br/>GO / CONDITIONAL / NO-GO"]
    E --> F["docs/BRIDGE_SPEC_TP2.md<br/>NCCL TP=2 + SSE bridge ABI"]
```

---

## Quick Start

### 1. Safe DGX Spark (`GB10`) Dry-Run (`≤ 256 MiB` VRAM, safe alongside `:8888`)

```bash
git clone https://github.com/bahira/xeno-serve-bench && cd xeno-serve-bench
bash scripts/run_gb10_dryrun.sh
```

Override guard/baseline or point to a real dumped BF16 layer:

```bash
MAX_VRAM_MIB=256 HEADROOM_MIB=128 BASELINE_BPW=2.9 bash scripts/run_gb10_dryrun.sh
# Or directly on a real layer dump:
/tmp/serve_layer_bench --json --bf16-file /path/to/layer_bf16.bin --shape 4096x4096 --max-vram-mib 256
```

### 2. Local CPU Reference (`AVX2-FMA` + portable `scalar`)

```bash
gcc -std=c99 -O3 -mavx2 -mfma -DNDEBUG -Wall -Wextra -Werror src/serve_bench_cpu.c -lm -o /tmp/serve_bench_cpu_avx2
gcc -std=c99 -O3 -DXSB_SCALAR_ONLY -DNDEBUG -Wall -Wextra -Werror src/serve_bench_cpu.c -lm -o /tmp/serve_bench_cpu_scalar
/tmp/serve_bench_cpu_avx2 --json > results/cpu_avx2.json
python3 scripts/go_nogo_eval.py results/cpu_avx2.json --baseline-bpw 2.9
```

---

## Measured Results

### Local CPU (`src/serve_bench_cpu.c`, `AVX2-FMA`, [`results/cpu_avx2_sample.json`](results/cpu_avx2_sample.json))

| Test | Shape / `T` | Baseline | `XBT1` (`12.01 bpp`) | `TCQ8` (`2.375 bpp`) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| GEMV | `1024×1024` | `1.6318 ms` | `2.0983 ms` (`0.78×`, `err=1.19e-07`) | `0.8733 ms` pure / `0.9756 ms` e2e (`1.87×` / `1.67×`) | `cos=0.9463`, `rel_l2=0.3234` |
| GEMV | `4096×4096` | `27.1421 ms` | `36.3138 ms` (`0.75×`, `err=9.54e-07`) | `16.1053 ms` pure / `15.9785 ms` e2e (`1.69×` / `1.70×`) | `cos=0.9500`, `rel_l2=0.3122` |
| `XPv4` Attn | `T=4096` peaked | `0.2497 ms` | — | `0.0157 ms` (**`15.93×`**) | `99.61%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=16384` peaked | `1.7432 ms` | — | `0.0552 ms` (**`31.56×`**) | `99.90%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=65536` peaked | `7.3173 ms` | — | `0.3224 ms` (**`22.69×`**) | `99.98%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=65536` uniform | `7.3880 ms` | — | `8.0890 ms` (`0.91×`) | `0.00%` pruned, `max_err=3.91e-08` (negative control) |

### Archived DGX Spark `GB10 sm_121` Baseline (source: [`xeno-osfs` `b38b0cc`](https://github.com/bahira/xeno-osfs))

- `1024²`: BF16 `340.1 GB/s` | XBT1 `208.2 eff-GB/s` (`0.61×`, `err 5.96e-08`) | TCQ8 `204.4 eff-GB/s` (`0.60×`, `cos 0.9501`)
- `4096²`: XBT1 `199.8 eff-GB/s` (**`1.26×`**) | TCQ8 `425.8 eff-GB/s` (**`2.68×`**, `cos 0.9482`)
- `8192²`: XBT1 `209.4 eff-GB/s` (**`1.29×`**) | TCQ8 `432.9 eff-GB/s` (**`2.66×`**, `cos 0.9466`)

---

## Go/No-Go Summary (`baseline = 2.90 bpw` Mode C `TP=2`)

| Candidate | BW Ceiling vs `2.90 bpw` | BW Ceiling vs `1.55 bpw` | Recommendation |
| :--- | ---: | ---: | :--- |
| **`XPv4` Attention** | Exact (KV-bound) | Exact (KV-bound) | **GO** at `T ≥ 16K` (exact `τ=m-18`, safe uniform fallback) |
| **`XBT1` (`12.01 bpp`)** | n/a (BF16 only) | n/a (BF16 only) | **GO** only for unquantized BF16 layers (`lm_head`, routers, `≥ 4096²`) |
| **`TCQ8` (`2.375 bpp`)** | **`1.221×`** | **`0.653×`** | **CONDITIONAL** vs `2.90 bpw` (needs Hessian/GPTQ, `≥ 4096²`); **NO-GO** vs `1.55 bpw` |

---

## Documents

- **[`PAPER.md`](PAPER.md)** — Full technical paper: provenance, analytical falsification model, CPU results, GB10 baseline, honest limits.
- **[`docs/BRIDGE_SPEC_TP2.md`](docs/BRIDGE_SPEC_TP2.md)** — C/CUDA ABI & memory overhead for chaining `XNT1`/`XBT1`/`TCQ8`/`XPv4` + `NCCL` `TP=2`.
- **[`docs/index.html`](docs/index.html)** — Zero-CDN Swiss Monograph landing page.

## License

Released under the **[MIT License](LICENSE)** · Part of [`bahira/xeno`](https://github.com/bahira/xeno).
