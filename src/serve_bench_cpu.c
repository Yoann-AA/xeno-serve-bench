/* serve_bench_cpu.c — Zero-dependency C99 single-layer GEMV & XPv4 attention shootout
 *
 * Benchmarks (dual AVX2 / scalar via -DXSB_SCALAR_ONLY):
 *   A. GEMV Shootout (BF16 16.0 bpp vs XBT1 bit-exact vs TCQ8 2.375 bpp pure & e2e FWHT-128)
 *   B. XPv4 Attention Shootout (D=128, C=16 chunk-AABB pruning on peaked & uniform control)
 *
 * Build (AVX2):   gcc -std=c99 -O3 -mavx2 -mfma -DNDEBUG -Wall -Wextra src/serve_bench_cpu.c -lm -o build/serve_bench_cpu_avx2
 * Build (scalar): gcc -std=c99 -O3 -DXSB_SCALAR_ONLY -DNDEBUG -Wall -Wextra src/serve_bench_cpu.c -lm -o build/serve_bench_cpu_scalar
 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX2__) && !defined(XSB_SCALAR_ONLY)
#include <immintrin.h>
#define XSB_USE_AVX2 1
#else
#define XSB_USE_AVX2 0
#endif

#define XSB_MAX_SHAPES 8
#define XSB_MAX_SEQS   8
#define XSB_ATTN_D     128
#define XSB_CHUNK_C    16

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t g_rng = 0xD1B54A32D192ED03ULL;
static uint64_t rng_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float rng_u(void) { return (float)((rng_u64() >> 40) * (1.0 / 16777216.0)); }
static float rng_n(void) {
    float u = rng_u();
    if (u < 1e-6f) u = 1e-6f;
    return (float)(sqrt(-2.0 * log((double)u)) * cos(6.283185307179586 * (double)rng_u()));
}

static inline float u32_to_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f32_to_u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float bf16_to_f32(uint16_t b) { return u32_to_f32(((uint32_t)b) << 16); }
static inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = f32_to_u32(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline void wr32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
static inline uint32_t rd32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline float dot_f32(const float *a, const float *b, int n) {
#if XSB_USE_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    v = _mm_hadd_ps(v, v);
    v = _mm_hadd_ps(v, v);
    float s = _mm_cvtss_f32(v);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

static void vec_metrics(const float *ref, const float *got, int n,
                        double *out_cos, double *out_rel_l2, double *out_max_err) {
    double dot = 0.0, nr = 0.0, ng = 0.0, se = 0.0, mx = 0.0;
    for (int i = 0; i < n; ++i) {
        double r = (double)ref[i], g = (double)got[i], d = fabs(r - g);
        dot += r * g;
        nr += r * r;
        ng += g * g;
        se += d * d;
        if (d > mx) mx = d;
    }
    *out_cos = (nr > 0.0 && ng > 0.0) ? (dot / sqrt(nr * ng)) : 0.0;
    *out_rel_l2 = (nr > 0.0) ? sqrt(se / nr) : 0.0;
    *out_max_err = mx;
}

/* ---------- XBT1 (B1) bit-exact exponent-LUT codec ---------- */

typedef struct {
    int rows, cols;
    uint8_t *sm;        /* sign (bit 7) | mantissa (bits 6..0), 1 B/weight */
    uint8_t *nib;       /* 4-bit exponent slot (0..14 LUT, 15 exception), 0.5 B/weight */
    uint8_t *exc;       /* sorted (uint32 idx, uint8 exp) pairs, 5 B/exc */
    uint32_t n_exc;
    uint8_t lut[16];
    size_t packed_bytes;
} Xbt1Mat;

static void xbt1_free(Xbt1Mat *m) {
    free(m->sm); free(m->nib); free(m->exc);
    memset(m, 0, sizeof(*m));
}

static int xbt1_pack(const uint16_t *w, int rows, int cols, Xbt1Mat *out) {
    size_t n = (size_t)rows * (size_t)cols;
    memset(out, 0, sizeof(*out));
    out->rows = rows;
    out->cols = cols;

    uint64_t hist[256] = {0};
    for (size_t i = 0; i < n; ++i) hist[(w[i] >> 7) & 0xFFu]++;

    uint8_t used[256] = {0};
    int e2slot[256];
    for (int e = 0; e < 256; ++e) e2slot[e] = 15;
    for (int s = 0; s < 15; ++s) {
        int best = -1;
        uint64_t bh = 0;
        for (int e = 0; e < 256; ++e) {
            if (!used[e] && hist[e] > bh) { bh = hist[e]; best = e; }
        }
        if (best < 0) break;
        used[best] = 1;
        out->lut[s] = (uint8_t)best;
        e2slot[best] = s;
    }

    uint32_t n_exc = 0;
    for (size_t i = 0; i < n; ++i) {
        if (e2slot[(w[i] >> 7) & 0xFFu] == 15) n_exc++;
    }

    out->sm = (uint8_t *)malloc(n);
    out->nib = (uint8_t *)calloc((n + 1u) >> 1, 1);
    out->exc = (n_exc > 0u) ? (uint8_t *)malloc((size_t)n_exc * 5u) : NULL;
    if (!out->sm || !out->nib || (n_exc > 0u && !out->exc)) { xbt1_free(out); return -1; }
    out->n_exc = n_exc;

    uint32_t ei = 0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t b = w[i];
        uint8_t sign = (uint8_t)((b >> 15) & 1u);
        uint8_t exp  = (uint8_t)((b >> 7) & 0xFFu);
        uint8_t mant = (uint8_t)(b & 0x7Fu);
        out->sm[i] = (uint8_t)((sign << 7) | mant);
        uint8_t slot = (uint8_t)e2slot[exp];
        if ((i & 1u) == 0u) out->nib[i >> 1] |= slot;
        else                out->nib[i >> 1] |= (uint8_t)(slot << 4);
        if (slot == 15u) {
            wr32_le(out->exc + (size_t)ei * 5u, (uint32_t)i);
            out->exc[(size_t)ei * 5u + 4u] = exp;
            ei++;
        }
    }
    out->packed_bytes = n + ((n + 1u) >> 1) + (size_t)n_exc * 5u + 16u;
    return 0;
}

static uint32_t xbt1_exc_lb(const uint8_t *exc, uint32_t n_exc, uint32_t target) {
    uint32_t lo = 0u, hi = n_exc;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (rd32_le(exc + (size_t)mid * 5u) < target) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static void xbt1_gemv(float *out, const Xbt1Mat *m, const float *x) {
    uint32_t lut32[16];
    for (int s = 0; s < 16; ++s) lut32[s] = ((uint32_t)m->lut[s]) << 23;
    for (int r = 0; r < m->rows; ++r) {
        size_t base = (size_t)r * (size_t)m->cols;
        const uint8_t *sm_row = m->sm + base;
        const uint8_t *nib_row = m->nib + (base >> 1);
        float acc = 0.0f;
        int c = 0;
        for (; c + 1 < m->cols; c += 2) {
            uint8_t nb = nib_row[c >> 1];
            uint32_t s0 = nb & 0x0Fu;
            uint32_t s1 = (nb >> 4) & 0x0Fu;
            if (s0 != 15u) {
                uint8_t sm0 = sm_row[c];
                uint32_t b0 = (((uint32_t)(sm0 & 0x80u)) << 24) | lut32[s0] | (((uint32_t)(sm0 & 0x7Fu)) << 16);
                acc += u32_to_f32(b0) * x[c];
            }
            if (s1 != 15u) {
                uint8_t sm1 = sm_row[c + 1];
                uint32_t b1 = (((uint32_t)(sm1 & 0x80u)) << 24) | lut32[s1] | (((uint32_t)(sm1 & 0x7Fu)) << 16);
                acc += u32_to_f32(b1) * x[c + 1];
            }
        }
        for (; c < m->cols; ++c) {
            size_t idx = base + (size_t)c;
            uint32_t slot = ((idx & 1u) == 0u) ? (m->nib[idx >> 1] & 0x0Fu) : ((m->nib[idx >> 1] >> 4) & 0x0Fu);
            if (slot != 15u) {
                uint8_t smv = m->sm[idx];
                uint32_t bits = (((uint32_t)(smv & 0x80u)) << 24) | lut32[slot] | (((uint32_t)(smv & 0x7Fu)) << 16);
                acc += u32_to_f32(bits) * x[c];
            }
        }
        if (m->n_exc > 0u) {
            uint32_t e0 = xbt1_exc_lb(m->exc, m->n_exc, (uint32_t)base);
            uint32_t e1 = xbt1_exc_lb(m->exc, m->n_exc, (uint32_t)(base + (size_t)m->cols));
            for (uint32_t k = e0; k < e1; ++k) {
                uint32_t idx = rd32_le(m->exc + (size_t)k * 5u);
                uint8_t exp = m->exc[(size_t)k * 5u + 4u];
                uint8_t smv = m->sm[idx];
                uint32_t bits = (((uint32_t)(smv & 0x80u)) << 24) | (((uint32_t)exp) << 23) | (((uint32_t)(smv & 0x7Fu)) << 16);
                acc += u32_to_f32(bits) * x[idx - (uint32_t)base];
            }
        }
        out[r] = acc;
    }
}

/* ---------- TCQ8 (B5) 8-state Ungerboeck NF3 trellis + FWHT-128 ---------- */

static const float NF3_CENT[8] = {
    -1.7479f, -1.0500f, -0.5006f, -0.1748f, 0.1748f, 0.5006f, 1.0500f, 1.7479f
};
static float g_tcq8_vals[8][256][4];
static uint8_t g_tcq8_next[8][256];
static int g_tcq8_ready = 0;

static void tcq8_init(void) {
    if (g_tcq8_ready) return;
    for (int s0 = 0; s0 < 8; ++s0) {
        for (int b = 0; b < 256; ++b) {
            int s = s0;
            for (int k = 0; k < 4; ++k) {
                int u = (b >> (2 * k)) & 3;
                int sub = (s >> 2) & 1;
                g_tcq8_vals[s0][b][k] = NF3_CENT[(u << 1) | sub];
                s = ((s << 1) | (u & 1)) & 7;
            }
            g_tcq8_next[s0][b] = (uint8_t)s;
        }
    }
    g_tcq8_ready = 1;
}

static void fwht128(float *b) {
    const float inv = 0.08838834764831845f; /* 1 / sqrt(128) */
    for (int h = 1; h < 128; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = i; j < i + h; ++j) {
                float u = b[j], v = b[j + h];
                b[j] = u + v;
                b[j + h] = u - v;
            }
        }
    }
    for (int i = 0; i < 128; ++i) b[i] *= inv;
}

static void fwht128_vec(const float *in, float *out, int n) {
    for (int c = 0; c < n; c += 128) {
        memcpy(out + c, in + c, 128u * sizeof(float));
        fwht128(out + c);
    }
}

static void tcq8_viterbi64(const float *w, float scale, uint8_t *out_b, uint8_t *out_s0) {
    float inv_s = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    float dp_p[8] = {0}, dp_c[8];
    uint8_t bps[64][8], bpy[64][8];
    for (int t = 0; t < 64; ++t) {
        float tgt = w[t] * inv_s;
        for (int ns = 0; ns < 8; ++ns) dp_c[ns] = 1e30f;
        for (int s = 0; s < 8; ++s) {
            int sub = (s >> 2) & 1;
            int ns0 = (s << 1) & 7, ns1 = ns0 | 1;
            float d0 = tgt - NF3_CENT[sub], d2 = tgt - NF3_CENT[4 | sub];
            float e0 = d0 * d0, e2 = d2 * d2;
            float b0 = (e2 < e0) ? e2 : e0;
            uint8_t u0 = (e2 < e0) ? 2u : 0u;
            if (dp_p[s] + b0 < dp_c[ns0]) { dp_c[ns0] = dp_p[s] + b0; bps[t][ns0] = (uint8_t)s; bpy[t][ns0] = u0; }
            float d1 = tgt - NF3_CENT[2 | sub], d3 = tgt - NF3_CENT[6 | sub];
            float e1 = d1 * d1, e3 = d3 * d3;
            float b1 = (e3 < e1) ? e3 : e1;
            uint8_t u1 = (e3 < e1) ? 3u : 1u;
            if (dp_p[s] + b1 < dp_c[ns1]) { dp_c[ns1] = dp_p[s] + b1; bps[t][ns1] = (uint8_t)s; bpy[t][ns1] = u1; }
        }
        memcpy(dp_p, dp_c, sizeof(dp_p));
    }
    int best = 0;
    for (int s = 1; s < 8; ++s) if (dp_p[s] < dp_p[best]) best = s;
    uint8_t syms[64];
    int cur = best;
    for (int t = 63; t >= 0; --t) { syms[t] = bpy[t][cur]; cur = bps[t][cur]; }
    *out_s0 = (uint8_t)cur;
    for (int i = 0; i < 16; ++i) {
        out_b[i] = (uint8_t)(syms[4*i] | (syms[4*i+1] << 2) | (syms[4*i+2] << 4) | (syms[4*i+3] << 6));
    }
}

typedef struct {
    int rows, cols, bpr;
    uint8_t *sym;
    uint8_t *init_st;
    uint16_t *scales;
    size_t packed_bytes;
} Tcq8Mat;

static void tcq8_free(Tcq8Mat *m) {
    free(m->sym); free(m->init_st); free(m->scales);
    memset(m, 0, sizeof(*m));
}

static int tcq8_pack(const uint16_t *in_bf16, int rows, int cols, Tcq8Mat *out) {
    tcq8_init();
    memset(out, 0, sizeof(*out));
    out->rows = rows;
    out->cols = cols;
    out->bpr = cols >> 6;
    size_t n_blk = (size_t)rows * (size_t)out->bpr;
    out->sym = (uint8_t *)malloc(n_blk * 16u);
    out->init_st = (uint8_t *)malloc(n_blk);
    out->scales = (uint16_t *)malloc(n_blk * sizeof(uint16_t));
    if (!out->sym || !out->init_st || !out->scales) { tcq8_free(out); return -1; }

    float buf[128];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += 128) {
            for (int k = 0; k < 128; ++k) buf[k] = bf16_to_f32(in_bf16[(size_t)r * (size_t)cols + (size_t)(c + k)]);
            fwht128(buf);
            for (int sb = 0; sb < 2; ++sb) {
                const float *blk = buf + sb * 64;
                size_t bi = (size_t)r * (size_t)out->bpr + (size_t)(c >> 6) + (size_t)sb;
                uint8_t *ob = out->sym + bi * 16u;
                double ss = 0.0;
                for (int t = 0; t < 64; ++t) ss += (double)blk[t] * (double)blk[t];
                float rms = (float)sqrt(ss / 64.0);
                if (rms < 1e-12f) { memset(ob, 0, 16); out->init_st[bi] = 0; out->scales[bi] = 0; continue; }
                uint8_t s0 = 0;
                tcq8_viterbi64(blk, rms, ob, &s0);
                int s = s0;
                double dwq = 0.0, dqq = 0.0;
                for (int i = 0; i < 16; ++i) {
                    const float *v = g_tcq8_vals[s][ob[i]];
                    for (int k = 0; k < 4; ++k) { dwq += (double)blk[4*i+k] * (double)v[k]; dqq += (double)v[k] * (double)v[k]; }
                    s = g_tcq8_next[s][ob[i]];
                }
                uint16_t sc16 = f32_to_bf16_rn((dqq > 1e-12 && dwq > 0.0) ? (float)(dwq / dqq) : rms);
                float scq = bf16_to_f32(sc16);
                if (scq < 1e-12f) scq = rms;
                tcq8_viterbi64(blk, scq, ob, &s0);
                out->init_st[bi] = s0;
                out->scales[bi] = sc16;
            }
        }
    }
    out->packed_bytes = n_blk * 19u; /* 16 B sym + 1 B state + 2 B BF16 scale = 2.375 bpp */
    return 0;
}

static void tcq8_gemv(float *out, const Tcq8Mat *m, const float *xh) {
    for (int r = 0; r < m->rows; ++r) {
        float acc = 0.0f;
        for (int b = 0; b < m->bpr; ++b) {
            size_t bi = (size_t)r * (size_t)m->bpr + (size_t)b;
            float sc = bf16_to_f32(m->scales[bi]);
            if (sc == 0.0f) continue;
            int s = m->init_st[bi] & 7;
            const uint8_t *sym = m->sym + bi * 16u;
            const float *xp = xh + (size_t)b * 64u;
            float bacc = 0.0f;
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = sym[i];
                const float *v = g_tcq8_vals[s][byte];
                bacc += v[0] * xp[4*i] + v[1] * xp[4*i+1] + v[2] * xp[4*i+2] + v[3] * xp[4*i+3];
                s = g_tcq8_next[s][byte];
            }
            acc += sc * bacc;
        }
        out[r] = acc;
    }
}

static void bf16_gemv(float *out, const uint16_t *w, const float *x, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t *row = w + (size_t)r * (size_t)cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += bf16_to_f32(row[c]) * x[c];
        out[r] = acc;
    }
}

/* ---------- XPv4 Attention (D=128, C=16 chunk AABB bounds) ---------- */

static void attn_full(const float *q, const float *K, const float *V, int T, float *out) {
    float *scores = (float *)malloc((size_t)T * sizeof(float));
    float m = -1e30f;
    for (int t = 0; t < T; ++t) {
        float s = dot_f32(q, K + (size_t)t * XSB_ATTN_D, XSB_ATTN_D);
        scores[t] = s;
        if (s > m) m = s;
    }
    float se = 0.0f;
    for (int d = 0; d < XSB_ATTN_D; ++d) out[d] = 0.0f;
    for (int t = 0; t < T; ++t) {
        float w = expf(scores[t] - m);
        se += w;
        const float *vt = V + (size_t)t * XSB_ATTN_D;
        for (int d = 0; d < XSB_ATTN_D; ++d) out[d] += w * vt[d];
    }
    float inv = (se > 0.0f) ? (1.0f / se) : 0.0f;
    for (int d = 0; d < XSB_ATTN_D; ++d) out[d] *= inv;
    free(scores);
}

static inline float chunk_aabb_ub(const float *q, const float *lo, const float *hi) {
#if XSB_USE_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (int d = 0; d < XSB_ATTN_D; d += 8) {
        __m256 qv = _mm256_loadu_ps(q + d);
        __m256 a = _mm256_mul_ps(qv, _mm256_loadu_ps(lo + d));
        __m256 b = _mm256_mul_ps(qv, _mm256_loadu_ps(hi + d));
        acc = _mm256_add_ps(acc, _mm256_max_ps(a, b));
    }
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    v = _mm_hadd_ps(v, v);
    v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(v);
#else
    float ub = 0.0f;
    for (int d = 0; d < XSB_ATTN_D; ++d) {
        float a = q[d] * lo[d];
        float b = q[d] * hi[d];
        ub += (a > b) ? a : b;
    }
    return ub;
#endif
}

/* Online-softmax branch-and-bound: exact within exp(-18) ~ 1.5e-8 of true maximum. */
static void attn_xpv4(const float *q, const float *K, const float *V,
                      const float *lo, const float *hi, int T,
                      float *out, int *out_chunks_pruned) {
    int nch = T / XSB_CHUNK_C;
    float m = -1e30f;
    float se = 0.0f;
    int pruned = 0;
    for (int d = 0; d < XSB_ATTN_D; ++d) out[d] = 0.0f;

    /* Seed lower bound on global max using token 0 (attention sink) */
    float s0 = dot_f32(q, K, XSB_ATTN_D);
    m = s0;
    float tau = m - 18.0f;

    for (int c = 0; c < nch; ++c) {
        float ub = chunk_aabb_ub(q, lo + (size_t)c * XSB_ATTN_D, hi + (size_t)c * XSB_ATTN_D);
        if (ub < tau) {
            pruned++;
            continue;
        }
        int base = c * XSB_CHUNK_C;
        for (int t = base; t < base + XSB_CHUNK_C; ++t) {
            float s = dot_f32(q, K + (size_t)t * XSB_ATTN_D, XSB_ATTN_D);
            if (s > m) {
                float scale = expf(m - s);
                se = se * scale + 1.0f;
                const float *vt = V + (size_t)t * XSB_ATTN_D;
                for (int d = 0; d < XSB_ATTN_D; ++d) out[d] = out[d] * scale + vt[d];
                m = s;
                tau = m - 18.0f;
            } else if (s >= tau) {
                float w = expf(s - m);
                se += w;
                const float *vt = V + (size_t)t * XSB_ATTN_D;
                for (int d = 0; d < XSB_ATTN_D; ++d) out[d] += w * vt[d];
            }
        }
    }
    float inv = (se > 0.0f) ? (1.0f / se) : 0.0f;
    for (int d = 0; d < XSB_ATTN_D; ++d) out[d] *= inv;
    *out_chunks_pruned = pruned;
}

static uint16_t *load_bf16_file(const char *path, int rows, int cols) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return NULL; }
    size_t n = (size_t)rows * (size_t)cols;
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, sizeof(uint16_t), n, f);
    fclose(f);
    if (got != n) {
        fprintf(stderr, "ERROR: expected %zu BF16 elems, got %zu from %s\n", n, got, path);
        free(buf);
        return NULL;
    }
    return buf;
}

static int parse_shape(const char *s, int *r, int *c) {
    if (sscanf(s, "%dx%d", r, c) != 2 && sscanf(s, "%d,%d", r, c) != 2) return -1;
    if (*r <= 0 || *c <= 0 || (*c % 128) != 0) {
        fprintf(stderr, "ERROR: invalid shape '%s' (cols must be multiple of 128)\n", s);
        return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    int json_mode = 0;
    int reps = 3;
    double baseline_bpw = 2.9;
    const char *bf16_file = NULL;
    int shapes_r[XSB_MAX_SHAPES], shapes_c[XSB_MAX_SHAPES], n_shapes = 0;
    int seqs[XSB_MAX_SEQS], n_seqs = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--json")) json_mode = 1;
        else if (!strcmp(argv[i], "--baseline-bpw") && i + 1 < argc) baseline_bpw = atof(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bf16-file") && i + 1 < argc) bf16_file = argv[++i];
        else if (!strcmp(argv[i], "--shape") && i + 1 < argc) {
            if (n_shapes >= XSB_MAX_SHAPES || parse_shape(argv[++i], &shapes_r[n_shapes], &shapes_c[n_shapes]) != 0) return 2;
            n_shapes++;
        } else if (!strcmp(argv[i], "--seq") && i + 1 < argc) {
            if (n_seqs >= XSB_MAX_SEQS) return 2;
            int t = atoi(argv[++i]);
            if (t <= 0 || (t % XSB_CHUNK_C) != 0) { fprintf(stderr, "ERROR: seq must be multiple of %d\n", XSB_CHUNK_C); return 2; }
            seqs[n_seqs++] = t;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: %s [--json] [--baseline-bpw F] [--reps N] [--shape RxC] [--seq T] [--bf16-file path]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "ERROR: unknown arg %s\n", argv[i]);
            return 2;
        }
    }
    if (reps < 1) reps = 1;
    if (n_shapes == 0) {
        shapes_r[0] = 1024; shapes_c[0] = 1024;
        shapes_r[1] = 4096; shapes_c[1] = 4096;
        n_shapes = 2;
    }
    if (n_seqs == 0) {
        seqs[0] = 4096;
        seqs[1] = 16384;
        seqs[2] = 65536;
        n_seqs = 3;
    }

    int failed = 0;
    const char *isa = XSB_USE_AVX2 ? "avx2-fma" : "scalar";

    if (json_mode) {
        printf("{\"backend\":\"cpu\",\"isa\":\"%s\",\"baseline_bpw\":%.4f,\"reps\":%d,\"gemv\":[",
               isa, baseline_bpw, reps);
    } else {
        printf("=== xeno-serve-bench CPU (%s) | baseline=%.2f bpw | reps=%d ===\n", isa, baseline_bpw, reps);
    }

    for (int si = 0; si < n_shapes; ++si) {
        int R = shapes_r[si], C = shapes_c[si];
        size_t n = (size_t)R * (size_t)C;
        uint16_t *w_bf16 = NULL;
        const char *src = "synthetic_gauss";
        if (bf16_file && si == 0) {
            w_bf16 = load_bf16_file(bf16_file, R, C);
            if (!w_bf16) return 1;
            src = bf16_file;
        } else {
            w_bf16 = (uint16_t *)malloc(n * sizeof(uint16_t));
            if (!w_bf16) return 1;
            for (size_t i = 0; i < n; ++i) w_bf16[i] = f32_to_bf16_rn(rng_n() * 0.02f);
        }

        float *x = (float *)malloc((size_t)C * sizeof(float));
        float *xh = (float *)malloc((size_t)C * sizeof(float));
        float *y_bf16 = (float *)malloc((size_t)R * sizeof(float));
        float *y_xbt1 = (float *)malloc((size_t)R * sizeof(float));
        float *y_tcq8 = (float *)malloc((size_t)R * sizeof(float));
        if (!x || !xh || !y_bf16 || !y_xbt1 || !y_tcq8) return 1;
        for (int c = 0; c < C; ++c) x[c] = rng_n();
        fwht128_vec(x, xh, C);

        Xbt1Mat xbt;
        Tcq8Mat tcq;
        if (xbt1_pack(w_bf16, R, C, &xbt) != 0) return 1;
        if (tcq8_pack(w_bf16, R, C, &tcq) != 0) return 1;

        /* Warmup */
        bf16_gemv(y_bf16, w_bf16, x, R, C);
        xbt1_gemv(y_xbt1, &xbt, x);
        tcq8_gemv(y_tcq8, &tcq, xh);

        double t0 = now_s();
        for (int k = 0; k < reps; ++k) bf16_gemv(y_bf16, w_bf16, x, R, C);
        double ms_bf16 = (now_s() - t0) * 1000.0 / (double)reps;

        t0 = now_s();
        for (int k = 0; k < reps; ++k) xbt1_gemv(y_xbt1, &xbt, x);
        double ms_xbt1 = (now_s() - t0) * 1000.0 / (double)reps;

        t0 = now_s();
        for (int k = 0; k < reps; ++k) tcq8_gemv(y_tcq8, &tcq, xh);
        double ms_tcq8_pure = (now_s() - t0) * 1000.0 / (double)reps;

        t0 = now_s();
        for (int k = 0; k < reps; ++k) { fwht128_vec(x, xh, C); tcq8_gemv(y_tcq8, &tcq, xh); }
        double ms_tcq8_e2e = (now_s() - t0) * 1000.0 / (double)reps;

        double xbt_cos, xbt_rel, xbt_max;
        double tcq_cos, tcq_rel, tcq_max;
        vec_metrics(y_bf16, y_xbt1, R, &xbt_cos, &xbt_rel, &xbt_max);
        vec_metrics(y_bf16, y_tcq8, R, &tcq_cos, &tcq_rel, &tcq_max);

        double bf16_bytes = (double)n * 2.0;
        double xbt_bpp = (double)xbt.packed_bytes * 8.0 / (double)n;
        double tcq_bpp = (double)tcq.packed_bytes * 8.0 / (double)n;

        double gbs_bf16 = (bf16_bytes / 1e9) / (ms_bf16 / 1e3);
        double gbs_xbt1 = (bf16_bytes / 1e9) / (ms_xbt1 / 1e3);
        double gbs_tcq8 = (bf16_bytes / 1e9) / (ms_tcq8_pure / 1e3);
        double gbs_tcq8_e2e = (bf16_bytes / 1e9) / (ms_tcq8_e2e / 1e3);

        if (xbt_max >= 1e-5) failed = 1;
        if (fabs(tcq_bpp - 2.375) > 1e-6 || tcq_cos < 0.85) failed = 1;

        if (json_mode) {
            printf("%s{\"rows\":%d,\"cols\":%d,\"source\":\"%s\",\"status\":\"OK\","
                   "\"bf16\":{\"bpp\":16.0,\"ms\":%.4f,\"eff_gbs\":%.3f},"
                   "\"xbt1\":{\"bpp\":%.4f,\"ms\":%.4f,\"eff_gbs\":%.3f,\"speedup_vs_bf16\":%.4f,\"cos\":%.6f,\"rel_l2\":%.3e,\"max_err\":%.3e},"
                   "\"tcq8\":{\"bpp\":%.4f,\"ms_pure\":%.4f,\"ms_e2e\":%.4f,\"eff_gbs_pure\":%.3f,\"eff_gbs_e2e\":%.3f,"
                   "\"speedup_vs_bf16\":%.4f,\"speedup_e2e_vs_bf16\":%.4f,\"cos\":%.6f,\"rel_l2\":%.3e,\"max_err\":%.3e}}",
                   (si > 0) ? "," : "", R, C, src,
                   ms_bf16, gbs_bf16,
                   xbt_bpp, ms_xbt1, gbs_xbt1, ms_bf16 / ms_xbt1, xbt_cos, xbt_rel, xbt_max,
                   tcq_bpp, ms_tcq8_pure, ms_tcq8_e2e, gbs_tcq8, gbs_tcq8_e2e,
                   ms_bf16 / ms_tcq8_pure, ms_bf16 / ms_tcq8_e2e, tcq_cos, tcq_rel, tcq_max);
        } else {
            printf("[GEMV %dx%d] BF16 %.3f ms (%.2f GB/s) | XBT1 %.3f ms (%.2f bpp, %.2fx, max_err=%.2e) | "
                   "TCQ8 pure %.3f ms / e2e %.3f ms (%.3f bpp, %.2fx pure / %.2fx e2e, cos=%.4f, rel_l2=%.4f)\n",
                   R, C, ms_bf16, gbs_bf16,
                   ms_xbt1, xbt_bpp, ms_bf16 / ms_xbt1, xbt_max,
                   ms_tcq8_pure, ms_tcq8_e2e, tcq_bpp, ms_bf16 / ms_tcq8_pure, ms_bf16 / ms_tcq8_e2e,
                   tcq_cos, tcq_rel);
        }

        xbt1_free(&xbt);
        tcq8_free(&tcq);
        free(w_bf16); free(x); free(xh); free(y_bf16); free(y_xbt1); free(y_tcq8);
    }

    if (json_mode) printf("],\"attention\":[");

    int attn_idx = 0;
    for (int ti = 0; ti < n_seqs; ++ti) {
        int T = seqs[ti];
        int nch = T / XSB_CHUNK_C;
        float *K = (float *)malloc((size_t)T * XSB_ATTN_D * sizeof(float));
        float *V = (float *)malloc((size_t)T * XSB_ATTN_D * sizeof(float));
        float *lo = (float *)malloc((size_t)nch * XSB_ATTN_D * sizeof(float));
        float *hi = (float *)malloc((size_t)nch * XSB_ATTN_D * sizeof(float));
        float q[XSB_ATTN_D], o_full[XSB_ATTN_D], o_pr[XSB_ATTN_D];
        if (!K || !V || !lo || !hi) return 1;

        for (int mode = 0; mode < 2; ++mode) {
            const char *mname = (mode == 0) ? "peaked" : "uniform";
            for (int d = 0; d < XSB_ATTN_D; ++d) q[d] = rng_u() * 2.0f - 1.0f;
            for (size_t i = 0; i < (size_t)T * XSB_ATTN_D; ++i) {
                K[i] = (rng_u() * 2.0f - 1.0f) * (mode == 0 ? 0.35f : 0.25f);
                V[i] = (rng_u() * 2.0f - 1.0f);
            }
            if (mode == 0) {
                int spikes[5] = {0, 17, T / 4, T / 2, T - 3};
                for (int k = 0; k < 5; ++k) {
                    float amp = (k == 0) ? 4.0f : 3.0f;
                    for (int d = 0; d < XSB_ATTN_D; ++d) {
                        K[(size_t)spikes[k] * XSB_ATTN_D + (size_t)d] = q[d] * amp;
                    }
                }
            }
            for (int c = 0; c < nch; ++c) {
                float *lcp = lo + (size_t)c * XSB_ATTN_D;
                float *hcp = hi + (size_t)c * XSB_ATTN_D;
                for (int d = 0; d < XSB_ATTN_D; ++d) { lcp[d] = 1e30f; hcp[d] = -1e30f; }
                for (int t = c * XSB_CHUNK_C; t < (c + 1) * XSB_CHUNK_C; ++t) {
                    const float *kt = K + (size_t)t * XSB_ATTN_D;
                    for (int d = 0; d < XSB_ATTN_D; ++d) {
                        if (kt[d] < lcp[d]) lcp[d] = kt[d];
                        if (kt[d] > hcp[d]) hcp[d] = kt[d];
                    }
                }
            }

            int pruned = 0;
            attn_full(q, K, V, T, o_full);
            attn_xpv4(q, K, V, lo, hi, T, o_pr, &pruned);

            double t0 = now_s();
            for (int k = 0; k < reps; ++k) attn_full(q, K, V, T, o_full);
            double ms_full = (now_s() - t0) * 1000.0 / (double)reps;

            t0 = now_s();
            for (int k = 0; k < reps; ++k) attn_xpv4(q, K, V, lo, hi, T, o_pr, &pruned);
            double ms_pr = (now_s() - t0) * 1000.0 / (double)reps;

            double a_cos, a_rel, a_max;
            vec_metrics(o_full, o_pr, XSB_ATTN_D, &a_cos, &a_rel, &a_max);
            double pruned_pct = 100.0 * (double)pruned / (double)nch;

            if (a_max >= 1e-5) failed = 1;

            if (json_mode) {
                printf("%s{\"T\":%d,\"D\":%d,\"C\":%d,\"mode\":\"%s\",\"status\":\"OK\","
                       "\"ms_full\":%.4f,\"ms_pruned\":%.4f,\"speedup\":%.4f,"
                       "\"chunks_pruned_pct\":%.2f,\"max_err\":%.3e,\"cos\":%.8f}",
                       (attn_idx > 0) ? "," : "", T, XSB_ATTN_D, XSB_CHUNK_C, mname,
                       ms_full, ms_pr, ms_full / ms_pr, pruned_pct, a_max, a_cos);
            } else {
                printf("[ATTN T=%6d %-7s] full %.3f ms | XPv4 %.3f ms (%.2fx, pruned=%.2f%%, max_err=%.2e)\n",
                       T, mname, ms_full, ms_pr, ms_full / ms_pr, pruned_pct, a_max);
            }
            attn_idx++;
        }
        free(K); free(V); free(lo); free(hi);
    }

    if (json_mode) printf("],\"pass\":%s}\n", failed ? "false" : "true");
    else printf("RESULT: %s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
