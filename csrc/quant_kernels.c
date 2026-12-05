/* SPDX-License-Identifier: Apache-2.0 */
#include "sili_vertical.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static pthread_once_t g_lut_once = PTHREAD_ONCE_INIT;
static float g_fp8_lut[256];
static float g_d4_shift256[256][4];
static float g_d4_shift256_sq[256];
static float g_d4_4d4star[64][4];
static float g_u_e5m3_lut[256];
static float g_ue8m0_lut[256];

static const float g_e2m1_pos[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};
static const float g_e2m1_signed[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
static const float g_e8_shift_f32[8] = {
    (float)(0.5 + 1.37e-6 * (0.31 + (0.66 * 0.0) / 7.0)),
    (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 1.0) / 7.0)),
    (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 2.0) / 7.0)),
    (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 3.0) / 7.0)),
    (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 4.0) / 7.0)),
    (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 5.0) / 7.0)),
    (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 6.0) / 7.0)),
    (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 7.0) / 7.0))
};
static const int32_t g_e8_tie_w[8] = {
    217, 283, 349, 415, 481, 547, 613, 679
};

static void init_luts_once(void) {
    /* 1. Exact FP8 E4M3FN byte -> float LUT */
    for (int b = 0; b < 256; ++b) {
        double sign = ((b >> 7) & 1) ? -1.0 : 1.0;
        int exp = (b >> 3) & 0x0F;
        int mant = b & 0x07;
        if (exp == 0) {
            g_fp8_lut[b] = (float)(sign * ((double)mant / 8.0) * ldexp(1.0, -6));
        } else if (exp == 15 && mant == 7) {
            g_fp8_lut[b] = NAN;
        } else {
            g_fp8_lut[b] = (float)(sign * (1.0 + (double)mant / 8.0) * ldexp(1.0, exp - 7));
        }
    }

    /* 2. Exact 256-point D4_SHIFT256 codebook in exact lexicographical order */
    static const double cb_vals[6] = {-2.5, -1.5, -0.5, 0.5, 1.5, 2.5};
    int idx = 0;
    for (int ia = 0; ia < 6; ++ia) {
        double a = cb_vals[ia];
        for (int ib = 0; ib < 6; ++ib) {
            double b = cb_vals[ib];
            for (int ic = 0; ic < 6; ++ic) {
                double c = cb_vals[ic];
                for (int id = 0; id < 6; ++id) {
                    double d = cb_vals[id];
                    int s = (int)llround(a + b + c + d);
                    double n2 = a * a + b * b + c * c + d * d;
                    if (((s & 1) == 0) && n2 <= 9.0 + 1e-9 && idx < 256) {
                        g_d4_shift256[idx][0] = (float)a;
                        g_d4_shift256[idx][1] = (float)b;
                        g_d4_shift256[idx][2] = (float)c;
                        g_d4_shift256[idx][3] = (float)d;
                        g_d4_shift256_sq[idx] = (float)n2;
                        ++idx;
                    }
                }
            }
        }
    }

    /* 3. Exact unsigned E5M3 block-16 scale LUT [0..254]; code 255 = NaN sentinel */
    g_u_e5m3_lut[0] = 0.0f;
    for (int code = 1; code < 255; ++code) {
        int e = code >> 3;
        int m = code & 7;
        if (e == 0) {
            g_u_e5m3_lut[code] = (float)(((double)m / 8.0) * ldexp(1.0, -14));
        } else {
            g_u_e5m3_lut[code] = (float)((1.0 + (double)m / 8.0) * ldexp(1.0, e - 15));
        }
    }
    g_u_e5m3_lut[255] = NAN;

    /* 4. Exact UE8M0 power-of-two scale LUT [0..254], byte 255 = OCP NaN sentinel */
    for (int e = 0; e < 255; ++e) {
        g_ue8m0_lut[e] = (float)ldexp(1.0, e - 127);
    }
    g_ue8m0_lut[255] = NAN;

    /* 5. Exact 64-point D4 U D4* 3-shell codebook (D^1 = D^3 = 0, 1.5625 bpw) */
    int sidx = 0;
    for (int s0 = -1; s0 <= 1; s0 += 2) {
        for (int s1 = -1; s1 <= 1; s1 += 2) {
            for (int s2 = -1; s2 <= 1; s2 += 2) {
                for (int s3 = -1; s3 <= 1; s3 += 2) {
                    g_d4_4d4star[sidx][0] = 0.5f * (float)s0;
                    g_d4_4d4star[sidx][1] = 0.5f * (float)s1;
                    g_d4_4d4star[sidx][2] = 0.5f * (float)s2;
                    g_d4_4d4star[sidx][3] = 0.5f * (float)s3;
                    ++sidx;
                    g_d4_4d4star[sidx][0] = (float)s0;
                    g_d4_4d4star[sidx][1] = (float)s1;
                    g_d4_4d4star[sidx][2] = (float)s2;
                    g_d4_4d4star[sidx][3] = (float)s3;
                    ++sidx;
                }
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int s = -2; s <= 2; s += 4) {
            for (int k = 0; k < 4; ++k) g_d4_4d4star[sidx][k] = 0.0f;
            g_d4_4d4star[sidx][i] = (float)s;
            ++sidx;
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            for (int si = -1; si <= 1; si += 2) {
                for (int sj = -1; sj <= 1; sj += 2) {
                    for (int k = 0; k < 4; ++k) g_d4_4d4star[sidx][k] = 0.0f;
                    g_d4_4d4star[sidx][i] = (float)si;
                    g_d4_4d4star[sidx][j] = (float)sj;
                    ++sidx;
                }
            }
        }
    }
}

int sv_cpu_features(void) {
#if defined(__x86_64__) || defined(_M_X64)
    int feat = 0;
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) {
        feat |= SV_CPU_FEAT_AVX2;
    }
    if (__builtin_cpu_supports("fma")) {
        feat |= SV_CPU_FEAT_FMA;
    }
    if (__builtin_cpu_supports("avx512f")) {
        feat |= SV_CPU_FEAT_AVX512;
    }
    return feat;
#else
#if defined(__AVX2__)
    feat |= SV_CPU_FEAT_AVX2;
#endif
#if defined(__FMA__)
    feat |= SV_CPU_FEAT_FMA;
#endif
#if defined(__AVX512F__)
    feat |= SV_CPU_FEAT_AVX512;
#endif
    return feat;
#endif
#else
    return -1; /* Explicit -1 ISA sentinel on unknown/unsupported architecture */
#endif
}

/* Exact orthogonal Sylvester FWHT-64 (H64^T = H64, H64^2 = I) */
void sv_fwht64_f32_cpu(const float *x_in, float *x_out, size_t n_blocks) {
    if (x_in == NULL || x_out == NULL || n_blocks == 0) {
        return;
    }
    const float inv_sqrt64 = 0.125f;
    for (size_t b = 0; b < n_blocks; ++b) {
        float buf[64];
        memcpy(buf, x_in + b * 64, 64 * sizeof(float));
        for (size_t h = 1; h < 64; h *= 2) {
            size_t step = h * 2;
            for (size_t i = 0; i < 64; i += step) {
                for (size_t j = 0; j < h; ++j) {
                    float u = buf[i + j];
                    float v = buf[i + j + h];
                    buf[i + j] = u + v;
                    buf[i + j + h] = u - v;
                }
            }
        }
        float *dst = x_out + b * 64;
        for (size_t i = 0; i < 64; ++i) {
            dst[i] = buf[i] * inv_sqrt64;
        }
    }
}

/* Block-diagonal GL(128)^H vector gauge transform: x_out[h] = gl_mats[h] @ x_in[h] */
int sv_gl128_transform_f32_cpu(const float *gl_mats, const float *x_in, float *x_out, size_t n_heads) {
    if (gl_mats == NULL || x_in == NULL || x_out == NULL || n_heads == 0) {
        return SV_ERR_INVALID_ARG;
    }
    for (size_t h = 0; h < n_heads; ++h) {
        const float *mh = gl_mats + h * (128U * 128U);
        const float *xh = x_in + h * 128U;
        float *yh = x_out + h * 128U;
        for (size_t r = 0; r < 128; ++r) {
            const float *mrow = mh + r * 128U;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (size_t c = 0; c < 128; c += 16) {
                __m256 a0 = _mm256_loadu_ps(mrow + c);
                __m256 b0 = _mm256_loadu_ps(xh + c);
                __m256 a1 = _mm256_loadu_ps(mrow + c + 8);
                __m256 b1 = _mm256_loadu_ps(xh + c + 8);
                acc0 = _mm256_fmadd_ps(a0, b0, acc0);
                acc1 = _mm256_fmadd_ps(a1, b1, acc1);
            }
            __m256 sum8 = _mm256_add_ps(acc0, acc1);
            __m128 lo = _mm256_castps256_ps128(sum8);
            __m128 hi = _mm256_extractf128_ps(sum8, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            yh[r] = _mm_cvtss_f32(s4);
#else
            float sum = 0.0f;
            for (size_t c = 0; c < 128; ++c) {
                sum += mrow[c] * xh[c];
            }
            yh[r] = sum;
#endif
        }
    }
    return SV_OK;
}

/* UB-free exact integer floor division by 32 */
static inline int32_t floor_div32_i32(int32_t x) {
    int32_t q = x / 32;
    int32_t r = x % 32;
    if (r < 0) {
        q -= 1;
    }
    return q;
}

/* UB-free exact integer D8 nearest-point decoder matching FP64 Conway-Sloane to 0.0 error */
static inline void decode_d8_exact_int(const int32_t u[8], int32_t f_out[8]) {
    int32_t sum_f = 0;
    for (int i = 0; i < 8; ++i) {
        f_out[i] = floor_div32_i32(u[i] + 15);
        sum_f += f_out[i];
    }
    if ((sum_f & 1) != 0) {
        int worst_i = 0;
        int32_t worst_key = -1;
        for (int i = 0; i < 8; ++i) {
            int32_t r = u[i] - f_out[i] * 32;
            int32_t ar = (r < 0) ? -r : r;
            int32_t key = ar * 4096 + ((r <= 0) ? g_e8_tie_w[i] : -g_e8_tie_w[i]);
            if (key > worst_key) {
                worst_key = key;
                worst_i = i;
            }
        }
        int32_t rw = u[worst_i] - f_out[worst_i] * 32;
        f_out[worst_i] += (rw > 0) ? 1 : -1;
    }
}

/* Exact 0-UB, 0-FP64 E8/16E8 modulo-16 Voronoi decoder for 4 packed nibble bytes -> 8 floats */
static inline void decode_e8_block8_exact(const uint8_t b4[4], float out8[8]) {
    int32_t k0 = (int32_t)(b4[0] & 15U);
    int32_t k1 = (int32_t)((b4[0] >> 4) & 15U);
    int32_t k2 = (int32_t)(b4[1] & 15U);
    int32_t k3 = (int32_t)((b4[1] >> 4) & 15U);
    int32_t k4 = (int32_t)(b4[2] & 15U);
    int32_t k5 = (int32_t)((b4[2] >> 4) & 15U);
    int32_t k6 = (int32_t)(b4[3] & 15U);
    int32_t k7 = (int32_t)((b4[3] >> 4) & 15U);

    int32_t m[8];
    m[0] = 4 * k0 - 2 * k1 + k7;
    m[1] = 2 * k1 - 2 * k2 + k7;
    m[2] = 2 * k2 - 2 * k3 + k7;
    m[3] = 2 * k3 - 2 * k4 + k7;
    m[4] = 2 * k4 - 2 * k5 + k7;
    m[5] = 2 * k5 - 2 * k6 + k7;
    m[6] = 2 * k6 + k7;
    m[7] = k7;

    int32_t u1[8], u2[8], f1[8], f2[8];
    for (int i = 0; i < 8; ++i) {
        u1[i] = m[i] - ((i == 0) ? 1 : 0);
        u2[i] = u1[i] - 16;
    }
    decode_d8_exact_int(u1, f1);
    decode_d8_exact_int(u2, f2);

    int32_t sq1 = 0, sq2 = 0, lin1 = 0, lin2 = 0;
    for (int i = 0; i < 8; ++i) {
        int32_t e1 = u1[i] - f1[i] * 32;
        int32_t e2 = u1[i] - (f2[i] * 32 + 16);
        sq1 += e1 * e1;
        sq2 += e2 * e2;
        lin1 += e1 * g_e8_tie_w[i];
        lin2 += e2 * g_e8_tie_w[i];
    }

    int use_c2 = (sq2 < sq1) || (sq2 == sq1 && lin2 > lin1);
    if (use_c2) {
        for (int i = 0; i < 8; ++i) {
            float c_dec = 0.5f * (float)(m[i] - 16 * (2 * f2[i] + 1));
            out8[i] = c_dec - g_e8_shift_f32[i];
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            float c_dec = 0.5f * (float)(m[i] - 32 * f1[i]);
            out8[i] = c_dec - g_e8_shift_f32[i];
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

/* Fused D4_SHIFT256 + H64 dequant-GEMV (2.125 bpw, 17 B / 64 weights).
 * Applies H64 ONCE to input x via <H64 w, x> = <w, H64 x> (zero W materialization!). */
static int gemv_d4_shift256_on_xrot_cpu(
    const uint8_t *w_packed, const float *x_rot, float *y, size_t M, size_t K) {
    pthread_once(&g_lut_once, init_luts_once);
    const size_t n_grp = K / 64U;
    const size_t row_bytes = n_grp * 17U;
    int nan_found = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:nan_found) if (M >= 128)
#endif
    for (size_t r = 0; r < M; ++r) {
        const uint8_t *row_ptr = w_packed + r * row_bytes;
        float row_acc = 0.0f;
        for (size_t g = 0; g < n_grp; ++g) {
            const uint8_t *gp = row_ptr + g * 17U;
            if ((gp[0] & 0x7FU) == 0x7FU) {
                nan_found = 1;
                continue;
            }
            const float sc = g_fp8_lut[gp[0]];
            const float *xg = x_rot + g * 64U;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 vsum0 = _mm256_setzero_ps();
            __m256 vsum1 = _mm256_setzero_ps();
            for (size_t p = 0; p < 16; p += 4) {
                const float *c0 = g_d4_shift256[gp[1U + p + 0U]];
                const float *c1 = g_d4_shift256[gp[1U + p + 1U]];
                const float *c2 = g_d4_shift256[gp[1U + p + 2U]];
                const float *c3 = g_d4_shift256[gp[1U + p + 3U]];
                __m256 w01 = _mm256_set_m128(_mm_loadu_ps(c1), _mm_loadu_ps(c0));
                __m256 w23 = _mm256_set_m128(_mm_loadu_ps(c3), _mm_loadu_ps(c2));
                __m256 x01 = _mm256_loadu_ps(xg + p * 4U);
                __m256 x23 = _mm256_loadu_ps(xg + p * 4U + 8U);
                vsum0 = _mm256_fmadd_ps(w01, x01, vsum0);
                vsum1 = _mm256_fmadd_ps(w23, x23, vsum1);
            }
            row_acc += sc * hsum256_ps(_mm256_add_ps(vsum0, vsum1));
#else
            float gsum = 0.0f;
            for (size_t p = 0; p < 16; ++p) {
                const float *c = g_d4_shift256[gp[1U + p]];
                const float *xp = xg + p * 4U;
                gsum += c[0] * xp[0] + c[1] * xp[1] + c[2] * xp[2] + c[3] * xp[3];
            }
            row_acc += sc * gsum;
#endif
        }
        y[r] = row_acc;
    }
    return nan_found ? SV_ERR_NAN_SCALE : SV_OK;
}

int sv_gemv_d4_shift256_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K) {
    if (w_packed == NULL || x == NULL || y == NULL || M == 0 || K == 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    float *x_rot = (float *)malloc(K * sizeof(float));
    if (x_rot == NULL) {
        return SV_ERR_ALLOC_FAILED;
    }
    sv_fwht64_f32_cpu(x, x_rot, K / 64U);
    int rc = gemv_d4_shift256_on_xrot_cpu(w_packed, x_rot, y, M, K);
    free(x_rot);
    return rc;
}

/* Fused E8 + H64 (or E8_PLE_OFFLINE without H64) dequant-GEMV (4.125 bpw, 33 B / 64 weights). */
static int gemv_e8_on_xvec_cpu(
    const uint8_t *w_packed, const float *x_vec, float *y, size_t M, size_t K) {
    pthread_once(&g_lut_once, init_luts_once);
    const size_t n_grp = K / 64U;
    const size_t row_bytes = n_grp * 33U;
    int nan_found = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:nan_found) if (M >= 64)
#endif
    for (size_t r = 0; r < M; ++r) {
        const uint8_t *row_ptr = w_packed + r * row_bytes;
        float row_acc = 0.0f;
        for (size_t g = 0; g < n_grp; ++g) {
            const uint8_t *gp = row_ptr + g * 33U;
            if ((gp[0] & 0x7FU) == 0x7FU) {
                nan_found = 1;
                continue;
            }
            const float sc = g_fp8_lut[gp[0]];
            const float *xg = x_vec + g * 64U;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 vsum = _mm256_setzero_ps();
            for (size_t blk = 0; blk < 8; ++blk) {
                float w8[8];
                decode_e8_block8_exact(gp + 1U + blk * 4U, w8);
                __m256 vw = _mm256_loadu_ps(w8);
                __m256 vx = _mm256_loadu_ps(xg + blk * 8U);
                vsum = _mm256_fmadd_ps(vw, vx, vsum);
            }
            row_acc += sc * hsum256_ps(vsum);
#else
            float gsum = 0.0f;
            for (size_t blk = 0; blk < 8; ++blk) {
                float w8[8];
                decode_e8_block8_exact(gp + 1U + blk * 4U, w8);
                const float *xb = xg + blk * 8U;
                for (int k = 0; k < 8; ++k) {
                    gsum += w8[k] * xb[k];
                }
            }
            row_acc += sc * gsum;
#endif
        }
        y[r] = row_acc;
    }
    return nan_found ? SV_ERR_NAN_SCALE : SV_OK;
}

int sv_gemv_e8_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K, int apply_h64) {
    if (w_packed == NULL || x == NULL || y == NULL || M == 0 || K == 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (!apply_h64) {
        return gemv_e8_on_xvec_cpu(w_packed, x, y, M, K);
    }
    float *x_rot = (float *)malloc(K * sizeof(float));
    if (x_rot == NULL) {
        return SV_ERR_ALLOC_FAILED;
    }
    sv_fwht64_f32_cpu(x, x_rot, K / 64U);
    int rc = gemv_e8_on_xvec_cpu(w_packed, x_rot, y, M, K);
    free(x_rot);
    return rc;
}

/* Fused E8_PLE_OFFLINE + GL(128)^H dequant-GEMV: y = W_e8_ple @ (block_diag(GL128) @ x) */
int sv_gemv_e8_ple_gl128_cpu(
    const uint8_t *w_packed, const float *gl_mats, const float *x, float *y, size_t M, size_t K) {
    if (w_packed == NULL || gl_mats == NULL || x == NULL || y == NULL || M == 0 || K == 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 128U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    float *x_gl = (float *)malloc(K * sizeof(float));
    if (x_gl == NULL) {
        return SV_ERR_ALLOC_FAILED;
    }
    int rc = sv_gl128_transform_f32_cpu(gl_mats, x, x_gl, K / 128U);
    if (rc == SV_OK) {
        rc = gemv_e8_on_xvec_cpu(w_packed, x_gl, y, M, K);
    }
    free(x_gl);
    return rc;
}

/* Tiled lm_head (default 8192 rows/tile) fused dequant-GEMV with tiny scratch */
int sv_tiled_lm_head_cpu(
    const uint8_t *w_packed, uint32_t codec_id, const float *x,
    float *y_logits, size_t V, size_t K, size_t tile_rows,
    int32_t *out_argmax, float *out_max_logit) {
    if (w_packed == NULL || x == NULL || V == 0 || K == 0 || tile_rows == 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (codec_id != SV_CODEC_E8_H64 && codec_id != SV_CODEC_E8_PLE_OFFLINE &&
        codec_id != SV_CODEC_D4_SHIFT256_H64) {
        return SV_ERR_INVALID_ARG;
    }

    float *x_rot = (float *)malloc(K * sizeof(float));
    float *tile_buf = (float *)malloc(tile_rows * sizeof(float));
    if (x_rot == NULL || tile_buf == NULL) {
        free(x_rot);
        free(tile_buf);
        return SV_ERR_ALLOC_FAILED;
    }
    if (codec_id == SV_CODEC_E8_PLE_OFFLINE) {
        memcpy(x_rot, x, K * sizeof(float));
    } else {
        sv_fwht64_f32_cpu(x, x_rot, K / 64U);
    }

    size_t bpg = (codec_id == SV_CODEC_D4_SHIFT256_H64) ? 17U : 33U;
    size_t row_bytes = (K / 64U) * bpg;

    int32_t best_idx = 0;
    float best_val = -FLT_MAX;
    int rc = SV_OK;

    for (size_t r0 = 0; r0 < V; r0 += tile_rows) {
        size_t rows = (V - r0 < tile_rows) ? (V - r0) : tile_rows;
        float *dst = (y_logits != NULL) ? (y_logits + r0) : tile_buf;
        const uint8_t *tile_w = w_packed + r0 * row_bytes;
        if (codec_id == SV_CODEC_D4_SHIFT256_H64) {
            rc = gemv_d4_shift256_on_xrot_cpu(tile_w, x_rot, dst, rows, K);
        } else {
            rc = gemv_e8_on_xvec_cpu(tile_w, x_rot, dst, rows, K);
        }
        if (rc != SV_OK) {
            break;
        }
        for (size_t i = 0; i < rows; ++i) {
            if (dst[i] > best_val) {
                best_val = dst[i];
                best_idx = (int32_t)(r0 + i);
            }
        }
    }

    if (rc == SV_OK) {
        if (out_argmax != NULL) {
            *out_argmax = best_idx;
        }
        if (out_max_logit != NULL) {
            *out_max_logit = best_val;
        }
    }
    free(x_rot);
    free(tile_buf);
    return rc;
}

/* --- packed_q5 (5,845 B/tok) NVFP4 KV & Block-4 D4_SHIFT256+H64 Indexer Kernels --- */

static inline uint8_t find_nearest_lut_u8(const float *lut, int lo_idx, int hi_idx, float target) {
    int lo = lo_idx;
    int hi = hi_idx;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (lut[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int idx_hi = lo;
    int idx_lo = (idx_hi > lo_idx) ? (idx_hi - 1) : lo_idx;
    float d_lo = target - lut[idx_lo];
    float d_hi = lut[idx_hi] - target;
    return (uint8_t)((d_hi < d_lo) ? idx_hi : idx_lo);
}

int sv_nvfp4_pack_cpu(const float *x, uint8_t *q_u8, uint8_t *sc_u8, size_t n_vecs, size_t hd) {
    if (x == NULL || q_u8 == NULL || sc_u8 == NULL || n_vecs == 0 || hd == 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((hd % 16U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (n_vecs > SIZE_MAX / hd) {
        return SV_ERR_OVERFLOW;
    }
    const size_t total_elems = n_vecs * hd;
    for (size_t i = 0; i < total_elems; ++i) {
        if (!isfinite(x[i])) {
            return SV_ERR_NAN_INPUT;
        }
    }
    pthread_once(&g_lut_once, init_luts_once);
    const size_t n_blk = hd / 16U;
    const float max_sc = g_u_e5m3_lut[254];

    for (size_t v = 0; v < n_vecs; ++v) {
        const float *xv = x + v * hd;
        uint8_t *qv = q_u8 + v * (hd / 2U);
        uint8_t *sv = sc_u8 + v * n_blk;
        for (size_t b = 0; b < n_blk; ++b) {
            const float *xb = xv + b * 16U;
            float amax = 0.0f;
            for (int k = 0; k < 16; ++k) {
                float a = fabsf(xb[k]);
                if (a > amax) {
                    amax = a;
                }
            }
            float target = amax / 6.0f;
            if (target > max_sc) {
                target = max_sc;
            }
            if (target < 0.0f) {
                target = 0.0f;
            }
            uint8_t sc_code = find_nearest_lut_u8(g_u_e5m3_lut, 0, 254, target);
            if (amax > 0.0f && sc_code == 0U) {
                sc_code = 1U;
            }
            sv[b] = sc_code;
            float sc_val = g_u_e5m3_lut[sc_code];
            if (sc_val < 1e-12f) {
                sc_val = 1e-12f;
            }
            for (int k = 0; k < 16; k += 2) {
                uint8_t nibs[2];
                for (int pair = 0; pair < 2; ++pair) {
                    float val = xb[k + pair];
                    float au = fabsf(val / sc_val);
                    if (au > 6.0f) {
                        au = 6.0f;
                    }
                    uint8_t best_m = 0U;
                    float best_d = fabsf(au - g_e2m1_pos[0]);
                    for (uint8_t m = 1U; m < 8U; ++m) {
                        float d = fabsf(au - g_e2m1_pos[m]);
                        if (d < best_d) {
                            best_d = d;
                            best_m = m;
                        }
                    }
                    uint8_t sign_bit = (val < 0.0f && best_m > 0U) ? 8U : 0U;
                    nibs[pair] = (uint8_t)(sign_bit | best_m);
                }
                qv[b * 8U + (size_t)(k / 2)] = (uint8_t)(nibs[0] | (nibs[1] << 4));
            }
        }
    }
    return SV_OK;
}

int sv_nvfp4_unpack_cpu(const uint8_t *q_u8, const uint8_t *sc_u8, float *out, size_t n_vecs, size_t hd) {
    if (q_u8 == NULL || sc_u8 == NULL || out == NULL || n_vecs == 0 || hd == 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((hd % 16U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    pthread_once(&g_lut_once, init_luts_once);
    const size_t n_blk = hd / 16U;

    for (size_t v = 0; v < n_vecs; ++v) {
        const uint8_t *qv = q_u8 + v * (hd / 2U);
        const uint8_t *sv = sc_u8 + v * n_blk;
        float *ov = out + v * hd;
        for (size_t b = 0; b < n_blk; ++b) {
            if (sv[b] == 255U) {
                return SV_ERR_NAN_SCALE;
            }
            float sc = g_u_e5m3_lut[sv[b]];
            const uint8_t *qb = qv + b * 8U;
            float *ob = ov + b * 16U;
            for (int j = 0; j < 8; ++j) {
                uint8_t byte_v = qb[j];
                ob[2 * j]     = g_e2m1_signed[byte_v & 0x0FU] * sc;
                ob[2 * j + 1] = g_e2m1_signed[(byte_v >> 4) & 0x0FU] * sc;
            }
        }
    }
    return SV_OK;
}

int sv_d4_shift256_pack_cpu(const float *x, uint8_t *out_packed, size_t n_groups64) {
    if (x == NULL || out_packed == NULL || n_groups64 == 0) {
        return SV_ERR_INVALID_ARG;
    }
    pthread_once(&g_lut_once, init_luts_once);
    static const float mults[3] = {0.55f, 0.75f, 1.00f};
    const float sc_min = g_fp8_lut[1];
    const float sc_max = g_fp8_lut[126];

    for (size_t g = 0; g < n_groups64; ++g) {
        float rot[64];
        sv_fwht64_f32_cpu(x + g * 64U, rot, 1U);
        float sq = 0.0f;
        for (int i = 0; i < 64; ++i) {
            sq += rot[i] * rot[i];
        }
        float rms = sqrtf(sq / 64.0f);
        if (rms < 1e-8f) {
            rms = 1e-8f;
        }
        float best_mse = FLT_MAX;
        uint8_t best_sb = 1U;
        uint8_t best_codes[16];
        memset(best_codes, 0, sizeof(best_codes));

        for (int mi = 0; mi < 3; ++mi) {
            float target = rms * mults[mi];
            if (target < sc_min) {
                target = sc_min;
            }
            if (target > sc_max) {
                target = sc_max;
            }
            uint8_t sb = find_nearest_lut_u8(g_fp8_lut, 1, 126, target);
            float sc = g_fp8_lut[sb];
            float inv_sc = 1.0f / sc;
            uint8_t codes[16];
            float mse = 0.0f;

            for (int p = 0; p < 16; ++p) {
                float y0 = rot[4 * p + 0] * inv_sc;
                float y1 = rot[4 * p + 1] * inv_sc;
                float y2 = rot[4 * p + 2] * inv_sc;
                float y3 = rot[4 * p + 3] * inv_sc;
                uint8_t best_c = 0U;
                float best_d2 = FLT_MAX;
                for (int c = 0; c < 256; ++c) {
                    const float *pt = g_d4_shift256[c];
                    float d0 = y0 - pt[0];
                    float d1 = y1 - pt[1];
                    float d2 = y2 - pt[2];
                    float d3 = y3 - pt[3];
                    float dist2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                    if (dist2 < best_d2) {
                        best_d2 = dist2;
                        best_c = (uint8_t)c;
                    }
                }
                codes[p] = best_c;
                const float *bpt = g_d4_shift256[best_c];
                for (int k = 0; k < 4; ++k) {
                    float diff = rot[4 * p + k] - bpt[k] * sc;
                    mse += diff * diff;
                }
            }
            if (mse < best_mse) {
                best_mse = mse;
                best_sb = sb;
                memcpy(best_codes, codes, 16);
            }
        }
        uint8_t *dst = out_packed + g * 17U;
        dst[0] = best_sb;
        memcpy(dst + 1, best_codes, 16);
    }
    return SV_OK;
}

typedef struct blk_score_t {
    float   score;
    int32_t idx;
} blk_score_t;

static int cmp_blk_score_desc(const void *a, const void *b) {
    const blk_score_t *ba = (const blk_score_t *)a;
    const blk_score_t *bb = (const blk_score_t *)b;
    if (ba->score > bb->score) return -1;
    if (ba->score < bb->score) return 1;
    return (ba->idx < bb->idx) ? -1 : ((ba->idx > bb->idx) ? 1 : 0);
}

static int cmp_i32_asc(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
}

/* Fused packed_q5 (5,845 B/tok) sparse QSA attention directly from packed Block-4 D4_SHIFT256
 * indexer + packed NVFP4 K/V (zero BF16/FP32 full-KV cache materialization!). */
int sv_packed_q5_sparse_attn_cpu(
    const float *q,
    const float *q_idx,
    const uint8_t *idx_k_blk4,
    const uint8_t *k_q,
    const uint8_t *k_sc,
    const uint8_t *v_q,
    const uint8_t *v_sc,
    float *out,
    int32_t *selected_blocks,
    size_t T,
    size_t n_q_heads,
    size_t n_kv_heads,
    size_t hd,
    size_t idx_hd,
    size_t top_k_blocks) {
    if (q == NULL || q_idx == NULL || idx_k_blk4 == NULL ||
        k_q == NULL || k_sc == NULL || v_q == NULL || v_sc == NULL || out == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    if (T == 0 || (T % 4U) != 0U || n_q_heads == 0 || n_kv_heads == 0 ||
        (n_q_heads % n_kv_heads) != 0U || (hd % 16U) != 0U || (idx_hd % 64U) != 0U ||
        top_k_blocks == 0) {
        return SV_ERR_DIM_MISMATCH;
    }
    pthread_once(&g_lut_once, init_luts_once);

    const size_t n_blk = T / 4U;
    const size_t k_sel = (top_k_blocks < n_blk) ? top_k_blocks : n_blk;

    /* Stage 1: Score all Block-4 packed D4_SHIFT256+H64 indexer keys via fused GEMV */
    float *idx_scores = (float *)malloc(n_blk * sizeof(float));
    blk_score_t *ranked = (blk_score_t *)malloc(n_blk * sizeof(blk_score_t));
    int32_t *sel_idx = (int32_t *)malloc(k_sel * sizeof(int32_t));
    if (idx_scores == NULL || ranked == NULL || sel_idx == NULL) {
        free(idx_scores);
        free(ranked);
        free(sel_idx);
        return SV_ERR_ALLOC_FAILED;
    }

    int rc = sv_gemv_d4_shift256_h64_cpu(idx_k_blk4, q_idx, idx_scores, n_blk, idx_hd);
    if (rc != SV_OK) {
        free(idx_scores);
        free(ranked);
        free(sel_idx);
        return rc;
    }
    for (size_t b = 0; b < n_blk; ++b) {
        ranked[b].score = idx_scores[b];
        ranked[b].idx = (int32_t)b;
    }
    qsort(ranked, n_blk, sizeof(blk_score_t), cmp_blk_score_desc);
    for (size_t i = 0; i < k_sel; ++i) {
        sel_idx[i] = ranked[i].idx;
    }
    /* Sort selected blocks ascending for deterministic accumulation & cache locality */
    qsort(sel_idx, k_sel, sizeof(int32_t), cmp_i32_asc);
    if (selected_blocks != NULL) {
        memcpy(selected_blocks, sel_idx, k_sel * sizeof(int32_t));
    }

    /* Stage 2: Online softmax GQA attention directly over selected packed NVFP4 KV tokens */
    const size_t q_per_kv = n_q_heads / n_kv_heads;
    const size_t k_tok_stride_q = n_kv_heads * (hd / 2U);
    const size_t k_tok_stride_sc = n_kv_heads * (hd / 16U);
    const size_t n_sc_blk = hd / 16U;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)hd);

    for (size_t qh = 0; qh < n_q_heads; ++qh) {
        const size_t kvh = qh / q_per_kv;
        const float *qh_ptr = q + qh * hd;
        float *oh_ptr = out + qh * hd;
        for (size_t d = 0; d < hd; ++d) {
            oh_ptr[d] = 0.0f;
        }
        float running_max = -FLT_MAX;
        float running_sum = 0.0f;

        for (size_t bi = 0; bi < k_sel; ++bi) {
            const size_t t_base = (size_t)sel_idx[bi] * 4U;
            for (size_t dt = 0; dt < 4U; ++dt) {
                const size_t t = t_base + dt;
                const uint8_t *kq_t = k_q + t * k_tok_stride_q + kvh * (hd / 2U);
                const uint8_t *ksc_t = k_sc + t * k_tok_stride_sc + kvh * n_sc_blk;
                const uint8_t *vq_t = v_q + t * k_tok_stride_q + kvh * (hd / 2U);
                const uint8_t *vsc_t = v_sc + t * k_tok_stride_sc + kvh * n_sc_blk;

                /* Direct packed NVFP4 dot product Q . K_t */
                float dot = 0.0f;
                for (size_t sb = 0; sb < n_sc_blk; ++sb) {
                    if (ksc_t[sb] == 255U || vsc_t[sb] == 255U) {
                        free(idx_scores);
                        free(ranked);
                        free(sel_idx);
                        return SV_ERR_NAN_SCALE;
                    }
                    const float sc = g_u_e5m3_lut[ksc_t[sb]];
                    const uint8_t *qb = kq_t + sb * 8U;
                    const float *qp = qh_ptr + sb * 16U;
                    float bdot = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t bv = qb[j];
                        bdot += qp[2 * j] * g_e2m1_signed[bv & 0x0FU]
                              + qp[2 * j + 1] * g_e2m1_signed[(bv >> 4) & 0x0FU];
                    }
                    dot += sc * bdot;
                }
                float logit = dot * inv_sqrt_hd;

                /* Online numerically-stable softmax update + fused NVFP4 V accumulate */
                float new_max = (logit > running_max) ? logit : running_max;
                float exp_old = (running_sum > 0.0f) ? expf(running_max - new_max) : 0.0f;
                float exp_cur = expf(logit - new_max);
                running_sum = running_sum * exp_old + exp_cur;
                running_max = new_max;

                for (size_t sb = 0; sb < n_sc_blk; ++sb) {
                    const float sc_w = exp_cur * g_u_e5m3_lut[vsc_t[sb]];
                    const uint8_t *vb = vq_t + sb * 8U;
                    float *op = oh_ptr + sb * 16U;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t bv = vb[j];
                        op[2 * j]     = op[2 * j] * exp_old + sc_w * g_e2m1_signed[bv & 0x0FU];
                        op[2 * j + 1] = op[2 * j + 1] * exp_old + sc_w * g_e2m1_signed[(bv >> 4) & 0x0FU];
                    }
                }
            }
        }
        float inv_den = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        for (size_t d = 0; d < hd; ++d) {
            oh_ptr[d] *= inv_den;
        }
    }

    free(idx_scores);
    free(ranked);
    free(sel_idx);
    return SV_OK;
}

/* --- Branchless Lean-Extracted Center-2 CausalEndocrineGate (18/18 [] axioms, Q=1024) --- */
void sv_causal_endocrine_step_c11(
    const sv_endocrine_params_t *p,
    const sv_endocrine_state_t *st,
    const sv_telemetry_input_t *inp,
    sv_endocrine_step_out_t *out) {
    if (p == NULL || st == NULL || inp == NULL || out == NULL) {
        return;
    }
    /* Explicitly ignore inp->center1_reward (Theorem 4 causal_reward_feedback_isolation) */
    const uint64_t Q = 1024ULL;
    const uint64_t alpha = (p->decay_alpha <= 1024U) ? (uint64_t)p->decay_alpha : 1024ULL;

    /* clampedSurp = min(hMax, surprise) */
    const uint32_t clamped_surp = (inp->surprise < p->h_max) ? inp->surprise : p->h_max;
    /* nextTonic = floor((alpha * hTonic + (1024 - alpha) * clampedSurp) / 1024) */
    const uint64_t num_tonic = alpha * (uint64_t)st->h_tonic + (Q - alpha) * (uint64_t)clamped_surp;
    const uint32_t next_tonic = (uint32_t)(num_tonic / Q);

    /* somaticGate = 0 if headroom < bMin else 1 */
    const uint32_t g_som = (inp->headroom < p->b_min) ? 0U : 1U;
    /* safetyGate = 0 if alarm >= alarmTheta else 1 */
    const uint32_t g_safe = (inp->alarm >= p->alarm_theta) ? 0U : 1U;

    /* computePlasticityGate = min(1024, surprise) * g_som * g_safe */
    const uint32_t g_surp = (inp->surprise < 1024U) ? inp->surprise : 1024U;
    const uint32_t g_plast = g_surp * g_som * g_safe;
    /* computeRiskyGate = reqPathway * g_som * g_safe */
    const uint32_t g_risky = inp->req_pathway * g_som * g_safe;

    /* loraStepDelta = 0 if gPlast == 0 else min(rhoStep, floor((gPlast * clampedSurp) / 1024)) */
    uint32_t lora_delta = 0U;
    if (g_plast != 0U) {
        uint64_t raw_d = ((uint64_t)g_plast * (uint64_t)clamped_surp) / Q;
        lora_delta = (raw_d < (uint64_t)p->rho_step) ? (uint32_t)raw_d : p->rho_step;
    }

    /* loraNextNorm = min(rhoMax, curNorm + loraStepDelta) */
    uint64_t sum_norm = (uint64_t)st->lora_norm + (uint64_t)lora_delta;
    uint32_t next_norm = (sum_norm < (uint64_t)p->rho_max) ? (uint32_t)sum_norm : p->rho_max;

    out->next_state.h_tonic = next_tonic;
    out->next_state.h_phasic = clamped_surp;
    out->next_state.lora_norm = next_norm;
    out->g_somatic = g_som;
    out->g_safe = g_safe;
    out->g_plast = g_plast;
    out->g_risky = g_risky;
    out->lora_delta = lora_delta;
}

/* Two's-complement mod-2^64 DetReduce sum (0-bit permutation invariance across any ordering).
 * Accumulates in uint64_t (defined wrapping mod 2^64); matches exact mathematical Z whenever
 * the true sum lies in [INT64_MIN, INT64_MAX] (enforced fail-closed by the Python bridge). */
int64_t sv_detreduce_sum_i64_c11(const int64_t *vals, size_t n) {
    if (vals == NULL || n == 0) {
        return 0;
    }
    uint64_t acc = 0ULL;
    for (size_t i = 0; i < n; ++i) {
        acc += (uint64_t)vals[i];
    }
    return (int64_t)acc;
}

/* --- End-to-End .slqw v4 Transformer C11 CPU Kernels (AVX2/FMA + OpenMP) --- */

int sv_validate_mxfp8_scales_cpu(const uint8_t *w_packed, size_t n_groups) {
    if (w_packed == NULL && n_groups > 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if (n_groups > SIZE_MAX / 33U) {
        return SV_ERR_OVERFLOW;
    }
    for (size_t g = 0; g < n_groups; ++g) {
        if (w_packed[g * 33U] == 255U) {
            return SV_ERR_NAN_SCALE;
        }
    }
    return SV_OK;
}

int sv_validate_fp8_scales_cpu(const uint8_t *w_packed, size_t n_groups, size_t group_stride) {
    if ((w_packed == NULL && n_groups > 0U) || group_stride == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if (n_groups > 0U && group_stride > SIZE_MAX / n_groups) {
        return SV_ERR_OVERFLOW;
    }
    for (size_t g = 0; g < n_groups; ++g) {
        if ((w_packed[g * group_stride] & 0x7FU) == 0x7FU) {
            return SV_ERR_NAN_SCALE;
        }
    }
    return SV_OK;
}

int sv_gemv_mxfp8_g32_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K) {
    if (w_packed == NULL || x == NULL || y == NULL || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 32U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    pthread_once(&g_lut_once, init_luts_once);
    const size_t n_grp = K / 32U;
    const size_t row_bytes = n_grp * 33U;
    int nan_found = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:nan_found) if (M >= 128)
#endif
    for (size_t r = 0; r < M; ++r) {
        const uint8_t *row_ptr = w_packed + r * row_bytes;
        float row_acc = 0.0f;
        for (size_t g = 0; g < n_grp; ++g) {
            const uint8_t *gp = row_ptr + g * 33U;
            if (gp[0] == 255U) {
                nan_found = 1;
                continue;
            }
            const float sc = g_ue8m0_lut[gp[0]];
            const float *xg = x + g * 32U;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 vsum = _mm256_setzero_ps();
            for (size_t i = 0; i < 32U; i += 8U) {
                __m256 wv = _mm256_set_ps(
                    g_fp8_lut[gp[1U + i + 7U]], g_fp8_lut[gp[1U + i + 6U]],
                    g_fp8_lut[gp[1U + i + 5U]], g_fp8_lut[gp[1U + i + 4U]],
                    g_fp8_lut[gp[1U + i + 3U]], g_fp8_lut[gp[1U + i + 2U]],
                    g_fp8_lut[gp[1U + i + 1U]], g_fp8_lut[gp[1U + i + 0U]]);
                __m256 xv = _mm256_loadu_ps(xg + i);
                vsum = _mm256_fmadd_ps(wv, xv, vsum);
            }
            row_acc += sc * hsum256_ps(vsum);
#else
            float gsum = 0.0f;
            for (size_t i = 0; i < 32U; ++i) {
                gsum += g_fp8_lut[gp[1U + i]] * xg[i];
            }
            row_acc += sc * gsum;
#endif
        }
        y[r] = row_acc;
    }
    return nan_found ? SV_ERR_NAN_SCALE : SV_OK;
}

int sv_gemm_mxfp8_g32_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t B, size_t M, size_t K) {
    if (w_packed == NULL || x == NULL || y == NULL || B == 0U || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 32U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    for (size_t b = 0; b < B; ++b) {
        int rc = sv_gemv_mxfp8_g32_cpu(w_packed, x + b * K, y + b * M, M, K);
        if (rc != SV_OK) {
            return rc;
        }
    }
    return SV_OK;
}

int sv_gemm_e8_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t B, size_t M, size_t K, int apply_h64) {
    if (w_packed == NULL || x == NULL || y == NULL || B == 0U || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    for (size_t b = 0; b < B; ++b) {
        int rc = sv_gemv_e8_h64_cpu(w_packed, x + b * K, y + b * M, M, K, apply_h64);
        if (rc != SV_OK) {
            return rc;
        }
    }
    return SV_OK;
}

int sv_gemm_d4_shift256_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t B, size_t M, size_t K) {
    if (w_packed == NULL || x == NULL || y == NULL || B == 0U || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    float *x_rot = (float *)malloc(B * K * sizeof(float));
    if (x_rot == NULL) {
        return SV_ERR_ALLOC_FAILED;
    }
    sv_fwht64_f32_cpu(x, x_rot, B * (K / 64U));
    int rc = SV_OK;
    for (size_t b = 0; b < B; ++b) {
        rc = gemv_d4_shift256_on_xrot_cpu(w_packed, x_rot + b * K, y + b * M, M, K);
        if (rc != SV_OK) {
            break;
        }
    }
    free(x_rot);
    return rc;
}

int sv_dequant_mxfp8_g32_rows_cpu(
    const uint8_t *src, float *dst, size_t n_rows, size_t cols) {
    if (src == NULL || dst == NULL || n_rows == 0U || cols == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((cols % 32U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    pthread_once(&g_lut_once, init_luts_once);
    const size_t grps_per_row = cols / 32U;
    if (n_rows > SIZE_MAX / grps_per_row) {
        return SV_ERR_OVERFLOW;
    }
    const size_t n_grp = n_rows * grps_per_row;
    for (size_t g = 0; g < n_grp; ++g) {
        const uint8_t *gp = src + g * 33U;
        if (gp[0] == 255U) {
            return SV_ERR_NAN_SCALE;
        }
        const float sc = g_ue8m0_lut[gp[0]];
        float *out = dst + g * 32U;
        for (size_t i = 0; i < 32U; ++i) {
            out[i] = g_fp8_lut[gp[1U + i]] * sc;
        }
    }
    return SV_OK;
}

int sv_dequant_d4_shift256_h64_rows_cpu(
    const uint8_t *src, float *dst, size_t n_rows, size_t cols) {
    if (src == NULL || dst == NULL || n_rows == 0U || cols == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((cols % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    pthread_once(&g_lut_once, init_luts_once);
    const size_t grps_per_row = cols / 64U;
    if (n_rows > SIZE_MAX / grps_per_row) {
        return SV_ERR_OVERFLOW;
    }
    const size_t n_grp = n_rows * grps_per_row;
    for (size_t g = 0; g < n_grp; ++g) {
        const uint8_t *gp = src + g * 17U;
        if ((gp[0] & 0x7FU) == 0x7FU) {
            return SV_ERR_NAN_SCALE;
        }
        const float sc = g_fp8_lut[gp[0]];
        float tmp[64];
        for (size_t p = 0; p < 16U; ++p) {
            const float *pt = g_d4_shift256[gp[1U + p]];
            tmp[4U * p + 0U] = pt[0] * sc;
            tmp[4U * p + 1U] = pt[1] * sc;
            tmp[4U * p + 2U] = pt[2] * sc;
            tmp[4U * p + 3U] = pt[3] * sc;
        }
        sv_fwht64_f32_cpu(tmp, dst + g * 64U, 1U);
    }
    return SV_OK;
}

int sv_gather_embed_mxfp8_cpu(
    const sv_slqw_mmap_t *m, uint64_t table_offset, size_t vocab_size, size_t dim,
    const int64_t *token_ids, size_t n_tokens, float *out) {
    if (m == NULL || token_ids == NULL || out == NULL || vocab_size == 0U || dim == 0U || n_tokens == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((dim % 32U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    const uint64_t bpr = (uint64_t)(dim / 32U) * 33ULL;
    for (size_t i = 0; i < n_tokens; ++i) {
        int64_t tid = token_ids[i];
        if (tid < 0 || (uint64_t)tid >= (uint64_t)vocab_size) {
            return SV_ERR_BAD_BOUNDS;
        }
        if ((uint64_t)tid > (UINT64_MAX - table_offset) / bpr) {
            return SV_ERR_OVERFLOW;
        }
        uint64_t off = table_offset + (uint64_t)tid * bpr;
        const uint8_t *ptr = sv_slqw_slice_ptr(m, off, bpr);
        if (ptr == NULL) {
            return SV_ERR_BAD_BOUNDS;
        }
        int rc = sv_dequant_mxfp8_g32_rows_cpu(ptr, out + i * dim, 1U, dim);
        if (rc != SV_OK) {
            return rc;
        }
    }
    return SV_OK;
}

int sv_gather_ple_d4_cpu(
    const sv_slqw_mmap_t *m, const uint64_t *shard_offsets, size_t n_shards,
    size_t rows_per_shard, size_t total_rows, size_t head_dim,
    const int64_t *row_ids, size_t n_rows, float *out) {
    if (m == NULL || shard_offsets == NULL || row_ids == NULL || out == NULL ||
        n_shards == 0U || rows_per_shard == 0U || total_rows == 0U || head_dim == 0U || n_rows == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((head_dim % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    const uint64_t bpr = (uint64_t)(head_dim / 64U) * 17ULL;
    for (size_t i = 0; i < n_rows; ++i) {
        int64_t rid = row_ids[i];
        if (rid < 0 || (uint64_t)rid >= (uint64_t)total_rows) {
            return SV_ERR_BAD_BOUNDS;
        }
        size_t sh_i = (size_t)((uint64_t)rid / (uint64_t)rows_per_shard);
        if (sh_i >= n_shards) {
            return SV_ERR_BAD_BOUNDS;
        }
        uint64_t local_r = (uint64_t)rid - (uint64_t)sh_i * (uint64_t)rows_per_shard;
        if (local_r > (UINT64_MAX - shard_offsets[sh_i]) / bpr) {
            return SV_ERR_OVERFLOW;
        }
        uint64_t off = shard_offsets[sh_i] + local_r * bpr;
        const uint8_t *ptr = sv_slqw_slice_ptr(m, off, bpr);
        if (ptr == NULL) {
            return SV_ERR_BAD_BOUNDS;
        }
        int rc = sv_dequant_d4_shift256_h64_rows_cpu(ptr, out + i * head_dim, 1U, head_dim);
        if (rc != SV_OK) {
            return rc;
        }
    }
    return SV_OK;
}

int sv_rms_norm_cpu(
    const float *x, const float *weight, float *out,
    size_t n_rows, size_t dim, size_t group_size, float eps, int add_one) {
    if (x == NULL || weight == NULL || out == NULL || n_rows == 0U || dim == 0U || group_size == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((dim % group_size) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    const size_t n_grp = dim / group_size;
    const float w_off = add_one ? 1.0f : 0.0f;
    for (size_t r = 0; r < n_rows; ++r) {
        const float *xr = x + r * dim;
        float *orow = out + r * dim;
        for (size_t g = 0; g < n_grp; ++g) {
            const size_t base = g * group_size;
            double sq = 0.0;
            for (size_t i = 0; i < group_size; ++i) {
                double v = (double)xr[base + i];
                sq += v * v;
            }
            float inv_rms = 1.0f / sqrtf((float)(sq / (double)group_size) + eps);
            for (size_t i = 0; i < group_size; ++i) {
                orow[base + i] = xr[base + i] * inv_rms * (w_off + weight[base + i]);
            }
        }
    }
    return SV_OK;
}

int sv_silu_mul_cpu(const float *gate, const float *up, float *out, size_t n) {
    if (gate == NULL || up == NULL || out == NULL || n == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        out[i] = s * up[i];
    }
    return SV_OK;
}

int sv_silu_mul_chunked_cpu(const float *gate_up, float *out, size_t n_rows, size_t interm) {
    if (gate_up == NULL || out == NULL || n_rows == 0U || interm == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    for (size_t r = 0; r < n_rows; ++r) {
        const float *gp = gate_up + r * (2U * interm);
        const float *up = gp + interm;
        float *op = out + r * interm;
        for (size_t i = 0; i < interm; ++i) {
            float g = gp[i];
            float s = g / (1.0f + expf(-g));
            op[i] = s * up[i];
        }
    }
    return SV_OK;
}

int sv_rope_apply_bh_cpu(
    float *x, const float *cos_tab, const float *sin_tab,
    size_t B, size_t H, size_t S, size_t head_dim, size_t rot_dim) {
    if (x == NULL || B == 0U || H == 0U || S == 0U || head_dim == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if (rot_dim == 0U) {
        return SV_OK; /* Adapter A3 NoPE mode (rot_dim=0): explicit zero-op */
    }
    if (cos_tab == NULL || sin_tab == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    if ((rot_dim & 1U) != 0U || rot_dim > head_dim) {
        return SV_ERR_DIM_MISMATCH;
    }
    const size_t half = rot_dim / 2U;
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            for (size_t s = 0; s < S; ++s) {
                float *v = x + (((b * H + h) * S + s) * head_dim);
                const float *cs = cos_tab + (b * S + s) * rot_dim;
                const float *sn = sin_tab + (b * S + s) * rot_dim;
                for (size_t i = 0; i < half; ++i) {
                    float x0 = v[i];
                    float x1 = v[i + half];
                    v[i]        = x0 * cs[i]        - x1 * sn[i];
                    v[i + half] = x1 * cs[i + half] + x0 * sn[i + half];
                }
            }
        }
    }
    return SV_OK;
}

int sv_moe_cold_experts_d4_cpu(
    const sv_slqw_mmap_t *m,
    uint64_t gu_base_off, uint64_t gu_bpe,
    uint64_t dn_base_off, uint64_t dn_bpe,
    size_t num_experts_total,
    const int32_t *expert_ids, const float *expert_weights, size_t n_experts,
    const float *x_in, float *out_accum, size_t hdim, size_t interm) {
    if (m == NULL || expert_ids == NULL || expert_weights == NULL ||
        x_in == NULL || out_accum == NULL || hdim == 0U || interm == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((hdim % 64U) != 0U || (interm % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    memset(out_accum, 0, hdim * sizeof(float));
    if (n_experts == 0U) {
        return SV_OK;
    }
    if (interm > (size_t)(UINT64_MAX / 2ULL)) {
        return SV_ERR_OVERFLOW;
    }
    const uint64_t gu_rows = (uint64_t)interm * 2ULL;
    const uint64_t gu_row_bytes = (uint64_t)(hdim / 64U) * 17ULL;
    const uint64_t dn_row_bytes = (uint64_t)(interm / 64U) * 17ULL;
    if (gu_row_bytes == 0ULL || dn_row_bytes == 0ULL ||
        gu_rows > UINT64_MAX / gu_row_bytes || (uint64_t)hdim > UINT64_MAX / dn_row_bytes) {
        return SV_ERR_OVERFLOW;
    }
    const uint64_t req_gu_bpe = gu_rows * gu_row_bytes;
    const uint64_t req_dn_bpe = (uint64_t)hdim * dn_row_bytes;
    if (gu_bpe < req_gu_bpe || dn_bpe < req_dn_bpe) {
        return SV_ERR_BAD_BOUNDS;
    }
    float *x_rot = (float *)malloc(hdim * sizeof(float));
    float *gu_out = (float *)malloc(2U * interm * sizeof(float));
    float *h_buf = (float *)malloc(interm * sizeof(float));
    float *h_rot = (float *)malloc(interm * sizeof(float));
    float *dn_out = (float *)malloc(hdim * sizeof(float));
    if (x_rot == NULL || gu_out == NULL || h_buf == NULL || h_rot == NULL || dn_out == NULL) {
        free(x_rot); free(gu_out); free(h_buf); free(h_rot); free(dn_out);
        return SV_ERR_ALLOC_FAILED;
    }

    sv_fwht64_f32_cpu(x_in, x_rot, hdim / 64U);
    int rc = SV_OK;
    for (size_t ei = 0; ei < n_experts; ++ei) {
        int32_t eid = expert_ids[ei];
        if (eid < 0 || (size_t)eid >= num_experts_total) {
            rc = SV_ERR_BAD_BOUNDS;
            break;
        }
        if ((uint64_t)eid > (UINT64_MAX - gu_base_off) / gu_bpe ||
            (uint64_t)eid > (UINT64_MAX - dn_base_off) / dn_bpe) {
            rc = SV_ERR_OVERFLOW;
            break;
        }
        const uint8_t *w_gu = sv_slqw_slice_ptr(m, gu_base_off + (uint64_t)eid * gu_bpe, gu_bpe);
        const uint8_t *w_dn = sv_slqw_slice_ptr(m, dn_base_off + (uint64_t)eid * dn_bpe, dn_bpe);
        if (w_gu == NULL || w_dn == NULL) {
            rc = SV_ERR_BAD_BOUNDS;
            break;
        }
        rc = gemv_d4_shift256_on_xrot_cpu(w_gu, x_rot, gu_out, 2U * interm, hdim);
        if (rc != SV_OK) break;
        for (size_t i = 0; i < interm; ++i) {
            float g = gu_out[i];
            h_buf[i] = (g / (1.0f + expf(-g))) * gu_out[interm + i];
        }
        sv_fwht64_f32_cpu(h_buf, h_rot, interm / 64U);
        rc = gemv_d4_shift256_on_xrot_cpu(w_dn, h_rot, dn_out, hdim, interm);
        if (rc != SV_OK) break;
        const float w = expert_weights[ei];
        for (size_t j = 0; j < hdim; ++j) {
            out_accum[j] += w * dn_out[j];
        }
    }

    free(x_rot); free(gu_out); free(h_buf); free(h_rot); free(dn_out);
    return rc;
}

int sv_moe_single_expert_batch_d4_cpu(
    const sv_slqw_mmap_t *m,
    uint64_t gu_off, uint64_t gu_bpe,
    uint64_t dn_off, uint64_t dn_bpe,
    const float *x_batch, const float *weights_batch, float *out_batch,
    size_t n_tok, size_t hdim, size_t interm) {
    if (m == NULL || x_batch == NULL || weights_batch == NULL || out_batch == NULL ||
        n_tok == 0U || hdim == 0U || interm == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((hdim % 64U) != 0U || (interm % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (interm > (size_t)(UINT64_MAX / 2ULL)) {
        return SV_ERR_OVERFLOW;
    }
    const uint64_t gu_rows = (uint64_t)interm * 2ULL;
    const uint64_t gu_row_bytes = (uint64_t)(hdim / 64U) * 17ULL;
    const uint64_t dn_row_bytes = (uint64_t)(interm / 64U) * 17ULL;
    if (gu_row_bytes == 0ULL || dn_row_bytes == 0ULL ||
        gu_rows > UINT64_MAX / gu_row_bytes || (uint64_t)hdim > UINT64_MAX / dn_row_bytes) {
        return SV_ERR_OVERFLOW;
    }
    if (gu_bpe < gu_rows * gu_row_bytes || dn_bpe < (uint64_t)hdim * dn_row_bytes) {
        return SV_ERR_BAD_BOUNDS;
    }
    const uint8_t *w_gu = sv_slqw_slice_ptr(m, gu_off, gu_bpe);
    const uint8_t *w_dn = sv_slqw_slice_ptr(m, dn_off, dn_bpe);
    if (w_gu == NULL || w_dn == NULL) {
        return SV_ERR_BAD_BOUNDS;
    }
    float *x_rot = (float *)malloc(hdim * sizeof(float));
    float *gu_out = (float *)malloc(2U * interm * sizeof(float));
    float *h_buf = (float *)malloc(interm * sizeof(float));
    float *h_rot = (float *)malloc(interm * sizeof(float));
    float *dn_out = (float *)malloc(hdim * sizeof(float));
    if (x_rot == NULL || gu_out == NULL || h_buf == NULL || h_rot == NULL || dn_out == NULL) {
        free(x_rot); free(gu_out); free(h_buf); free(h_rot); free(dn_out);
        return SV_ERR_ALLOC_FAILED;
    }
    int rc = SV_OK;
    for (size_t t = 0; t < n_tok; ++t) {
        sv_fwht64_f32_cpu(x_batch + t * hdim, x_rot, hdim / 64U);
        rc = gemv_d4_shift256_on_xrot_cpu(w_gu, x_rot, gu_out, 2U * interm, hdim);
        if (rc != SV_OK) break;
        for (size_t i = 0; i < interm; ++i) {
            float g = gu_out[i];
            h_buf[i] = (g / (1.0f + expf(-g))) * gu_out[interm + i];
        }
        sv_fwht64_f32_cpu(h_buf, h_rot, interm / 64U);
        rc = gemv_d4_shift256_on_xrot_cpu(w_dn, h_rot, dn_out, hdim, interm);
        if (rc != SV_OK) break;
        const float w = weights_batch[t];
        float *dst = out_batch + t * hdim;
        for (size_t j = 0; j < hdim; ++j) {
            dst[j] = w * dn_out[j];
        }
    }
    free(x_rot); free(gu_out); free(h_buf); free(h_rot); free(dn_out);
    return rc;
}

/* ============================================================================
 * .slqw v5 Universal Adapters A1..A4 (C11 AVX2/FMA CPU Mirrors)
 * ============================================================================ */

int sv_geglu_mul_cpu(const float *gate, const float *up, float *out, size_t n) {
    if (gate == NULL || up == NULL || out == NULL || n == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    const float k_sqrt_2_pi = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float u = up[i];
        if (!isfinite(g) || !isfinite(u)) {
            return SV_ERR_NAN_INPUT;
        }
        float gelu = 0.5f * g * (1.0f + tanhf(k_sqrt_2_pi * (g + 0.044715f * g * g * g)));
        out[i] = gelu * u;
    }
    return SV_OK;
}

int sv_relu2_cpu(const float *x, float *out, size_t n) {
    if (x == NULL || out == NULL || n == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        if (!isfinite(v)) {
            return SV_ERR_NAN_INPUT;
        }
        float r = (v > 0.0f) ? v : 0.0f;
        out[i] = r * r;
    }
    return SV_OK;
}

int sv_clamped_swiglu_cpu(
    const float *gate, const float *up, const float *gate_bias, const float *up_bias,
    float *out, size_t n_rows, size_t interm, float alpha, float limit) {
    if (gate == NULL || up == NULL || out == NULL || n_rows == 0U || interm == 0U ||
        !isfinite(alpha) || !isfinite(limit) || limit <= 0.0f) {
        return SV_ERR_INVALID_ARG;
    }
    if (n_rows > SIZE_MAX / interm) {
        return SV_ERR_OVERFLOW;
    }
    for (size_t r = 0; r < n_rows; ++r) {
        const size_t base = r * interm;
        for (size_t c = 0; c < interm; ++c) {
            float g = gate[base + c] + ((gate_bias != NULL) ? gate_bias[c] : 0.0f);
            float u = up[base + c] + ((up_bias != NULL) ? up_bias[c] : 0.0f);
            if (!isfinite(g) || !isfinite(u)) {
                return SV_ERR_NAN_INPUT;
            }
            float gc = (g < limit) ? g : limit;
            float uc = (u > limit) ? limit : ((u < -limit) ? -limit : u);
            float z = alpha * gc;
            if (z > 60.0f) z = 60.0f;
            if (z < -60.0f) z = -60.0f;
            float sig = 1.0f / (1.0f + expf(-z));
            out[base + c] = (gc * sig) * (uc + 1.0f);
        }
    }
    return SV_OK;
}

int sv_logit_softcap_cpu(const float *x, float *out, size_t n, float cap) {
    if (x == NULL || out == NULL || n == 0U || !isfinite(cap) || cap <= 0.0f) {
        return SV_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        if (!isfinite(v)) {
            return SV_ERR_NAN_INPUT;
        }
        out[i] = cap * tanhf(v / cap);
    }
    return SV_OK;
}

int sv_mamba2_recurrent_step_cpu(
    const float *x, const float *b_in, const float *c_in,
    const float *dt, const float *a_diag, const float *d_skip,
    float *state, float *out,
    size_t B, size_t H, size_t ng, size_t D, size_t N) {
    if (x == NULL || b_in == NULL || c_in == NULL || dt == NULL || a_diag == NULL ||
        state == NULL || out == NULL || B == 0U || H == 0U || ng == 0U || D == 0U || N == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((H % ng) != 0U || N > 256U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (B > SIZE_MAX / H || (B * H) > SIZE_MAX / D || (B * H * D) > SIZE_MAX / N) {
        return SV_ERR_OVERFLOW;
    }
    const size_t BH = B * H;
    const size_t h_per_g = H / ng;

    /* Fail-closed pre-validation BEFORE mutating state (deterministic priority: -18 NaN before -19 decay) */
    for (size_t h = 0; h < H; ++h) {
        if (!isfinite(a_diag[h])) return SV_ERR_NAN_INPUT;
        if (d_skip != NULL && !isfinite(d_skip[h])) return SV_ERR_NAN_INPUT;
    }
    for (size_t bh = 0; bh < BH; ++bh) {
        if (!isfinite(dt[bh])) return SV_ERR_NAN_INPUT;
    }
    for (size_t i = 0; i < B * ng * N; ++i) {
        if (!isfinite(b_in[i]) || !isfinite(c_in[i])) return SV_ERR_NAN_INPUT;
    }
    for (size_t i = 0; i < BH * D; ++i) {
        if (!isfinite(x[i])) return SV_ERR_NAN_INPUT;
    }
    for (size_t i = 0; i < BH * D * N; ++i) {
        if (!isfinite(state[i])) return SV_ERR_NAN_INPUT;
    }
    for (size_t h = 0; h < H; ++h) {
        if (a_diag[h] > 0.0f) return SV_ERR_UNSTABLE_DECAY;
    }
    for (size_t bh = 0; bh < BH; ++bh) {
        if (dt[bh] < 0.0f) return SV_ERR_UNSTABLE_DECAY;
    }

    /* Pass 1 (dry-run): verify every next-state, accumulator, and output element is finite before any write */
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            const size_t bh = b * H + h;
            const size_t g = h / h_per_g;
            const float dt_v = dt[bh];
            const float decay = expf(dt_v * a_diag[h]);
            const float d_v = (d_skip != NULL) ? d_skip[h] : 0.0f;
            const float *bp = b_in + (b * ng + g) * N;
            const float *cp = c_in + (b * ng + g) * N;
            const float *xp = x + bh * D;
            const float *sp = state + bh * D * N;
            for (size_t d = 0; d < D; ++d) {
                const float xv = xp[d];
                const float dtx = dt_v * xv;
                const float *sr = sp + d * N;
                float acc = 0.0f;
                for (size_t n = 0; n < N; ++n) {
                    float ns = decay * sr[n] + bp[n] * dtx;
                    if (!isfinite(ns)) return SV_ERR_NAN_INPUT;
                    acc += cp[n] * ns;
                    if (!isfinite(acc)) return SV_ERR_NAN_INPUT;
                }
                float ov = acc + d_v * xv;
                if (!isfinite(ov)) return SV_ERR_NAN_INPUT;
            }
        }
    }

    /* Pass 2 (atomic commit): all outputs/states proven finite; now mutate state and out */
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            const size_t bh = b * H + h;
            const size_t g = h / h_per_g;
            const float dt_v = dt[bh];
            const float decay = expf(dt_v * a_diag[h]);
            const float d_v = (d_skip != NULL) ? d_skip[h] : 0.0f;
            const float *bp = b_in + (b * ng + g) * N;
            const float *cp = c_in + (b * ng + g) * N;
            const float *xp = x + bh * D;
            float *op = out + bh * D;
            float *sp = state + bh * D * N;
            for (size_t d = 0; d < D; ++d) {
                const float xv = xp[d];
                const float dtx = dt_v * xv;
                float *sr = sp + d * N;
                float acc = 0.0f;
                for (size_t n = 0; n < N; ++n) {
                    float ns = decay * sr[n] + bp[n] * dtx;
                    sr[n] = ns;
                    acc += cp[n] * ns;
                }
                op[d] = acc + d_v * xv;
            }
        }
    }
    return SV_OK;
}

int sv_nvfp4_gqa_v5_decode_cpu(
    const float *q,
    const uint8_t *k_q, const uint8_t *k_sc,
    const uint8_t *v_q, const uint8_t *v_sc,
    const float *k_bias, const float *attn_sinks, const float *rel_pos_bias,
    float *out,
    size_t n_q_heads, size_t n_kv_heads, size_t hd,
    size_t start_pos, size_t seq_len, size_t kv_ring_cap,
    int k_eq_v, float attn_scale, float logit_softcap) {
    if (q == NULL || k_q == NULL || k_sc == NULL || out == NULL ||
        (!k_eq_v && (v_q == NULL || v_sc == NULL)) ||
        n_q_heads == 0U || n_kv_heads == 0U || hd == 0U || seq_len == 0U ||
        (kv_ring_cap > 0U && seq_len > kv_ring_cap) ||
        !isfinite(attn_scale) || attn_scale <= 0.0f ||
        !isfinite(logit_softcap) || logit_softcap < 0.0f) {
        return SV_ERR_INVALID_ARG;
    }
    if ((n_q_heads % n_kv_heads) != 0U || (hd % 16U) != 0U || hd > 1024U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (start_pos > SIZE_MAX - seq_len || n_q_heads > SIZE_MAX / hd ||
        (rel_pos_bias != NULL && n_q_heads > SIZE_MAX / seq_len)) {
        return SV_ERR_OVERFLOW;
    }
    pthread_once(&g_lut_once, init_luts_once);

    const uint8_t *use_vq = k_eq_v ? k_q : v_q;
    const uint8_t *use_vsc = k_eq_v ? k_sc : v_sc;
    const size_t q_per_kv = n_q_heads / n_kv_heads;
    const size_t hd2 = hd / 2U;
    const size_t n_sc = hd / 16U;
    const size_t stride_q = n_kv_heads * hd2;
    const size_t stride_sc = n_kv_heads * n_sc;

    if (n_q_heads > SIZE_MAX / hd || (n_q_heads * hd) > SIZE_MAX / sizeof(float)) {
        return SV_ERR_OVERFLOW;
    }
    if (rel_pos_bias != NULL && n_q_heads > SIZE_MAX / seq_len) {
        return SV_ERR_OVERFLOW;
    }
    for (size_t i = 0; i < n_q_heads * hd; ++i) {
        if (!isfinite(q[i])) return SV_ERR_NAN_INPUT;
    }
    if (k_bias != NULL) {
        for (size_t i = 0; i < n_kv_heads * hd; ++i) {
            if (!isfinite(k_bias[i])) return SV_ERR_NAN_INPUT;
        }
    }
    if (attn_sinks != NULL) {
        for (size_t i = 0; i < n_q_heads; ++i) {
            if (!isfinite(attn_sinks[i])) return SV_ERR_NAN_INPUT;
        }
    }
    if (rel_pos_bias != NULL) {
        for (size_t i = 0; i < n_q_heads * seq_len; ++i) {
            if (!isfinite(rel_pos_bias[i])) return SV_ERR_NAN_INPUT;
        }
    }
    /* Pre-validate all K/V scales before mutating out */
    for (size_t step = 0; step < seq_len; ++step) {
        size_t t = start_pos + step;
        if (kv_ring_cap > 0U) t %= kv_ring_cap;
        for (size_t kvh = 0; kvh < n_kv_heads; ++kvh) {
            const uint8_t *ksc_t = k_sc + t * stride_sc + kvh * n_sc;
            const uint8_t *vsc_t = use_vsc + t * stride_sc + kvh * n_sc;
            for (size_t sb = 0; sb < n_sc; ++sb) {
                if (ksc_t[sb] == 255U || vsc_t[sb] == 255U) return SV_ERR_NAN_SCALE;
            }
        }
    }
    float *tmp_out = (float *)malloc(n_q_heads * hd * sizeof(float));
    if (tmp_out == NULL) return SV_ERR_ALLOC_FAILED;

    for (size_t qh = 0; qh < n_q_heads; ++qh) {
        const size_t kvh = qh / q_per_kv;
        const float *qp = q + qh * hd;
        float *op = tmp_out + qh * hd;
        for (size_t d = 0; d < hd; ++d) op[d] = 0.0f;

        float kbias_dot = 0.0f;
        if (k_bias != NULL) {
            const float *kb = k_bias + kvh * hd;
            for (size_t d = 0; d < hd; ++d) kbias_dot += qp[d] * kb[d];
            if (!isfinite(kbias_dot)) { free(tmp_out); return SV_ERR_NAN_INPUT; }
        }
        float running_max = (attn_sinks != NULL) ? attn_sinks[qh] : -FLT_MAX;
        float running_sum = (attn_sinks != NULL) ? 1.0f : 0.0f;

        for (size_t step = 0; step < seq_len; ++step) {
            size_t t = start_pos + step;
            if (kv_ring_cap > 0U) t %= kv_ring_cap;
            const uint8_t *kq_t = k_q + t * stride_q + kvh * hd2;
            const uint8_t *ksc_t = k_sc + t * stride_sc + kvh * n_sc;
            const uint8_t *vq_t = use_vq + t * stride_q + kvh * hd2;
            const uint8_t *vsc_t = use_vsc + t * stride_sc + kvh * n_sc;

            float dot = kbias_dot;
            for (size_t sb = 0; sb < n_sc; ++sb) {
                float sc = g_u_e5m3_lut[ksc_t[sb]];
                const uint8_t *qb = kq_t + sb * 8U;
                const float *qsb = qp + sb * 16U;
                float bdot = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    uint8_t bv = qb[j];
                    bdot += qsb[2 * j] * g_e2m1_signed[bv & 0x0FU]
                          + qsb[2 * j + 1] * g_e2m1_signed[(bv >> 4) & 0x0FU];
                }
                dot += sc * bdot;
            }
            float logit = dot * attn_scale;
            if (rel_pos_bias != NULL) {
                logit += rel_pos_bias[qh * seq_len + step];
            }
            if (!isfinite(logit)) { free(tmp_out); return SV_ERR_NAN_INPUT; }
            if (logit_softcap > 0.0f) {
                logit = logit_softcap * tanhf(logit / logit_softcap);
                if (!isfinite(logit)) { free(tmp_out); return SV_ERR_NAN_INPUT; }
            }
            float new_max = (logit > running_max) ? logit : running_max;
            float exp_old = (running_sum > 0.0f) ? expf(running_max - new_max) : 0.0f;
            float exp_cur = expf(logit - new_max);
            running_sum = running_sum * exp_old + exp_cur;
            if (!isfinite(exp_cur) || !isfinite(running_sum)) { free(tmp_out); return SV_ERR_NAN_INPUT; }
            running_max = new_max;

            for (size_t sb = 0; sb < n_sc; ++sb) {
                float sc_w = exp_cur * g_u_e5m3_lut[vsc_t[sb]];
                const uint8_t *vb = vq_t + sb * 8U;
                float *osb = op + sb * 16U;
                for (int j = 0; j < 8; ++j) {
                    uint8_t bv = vb[j];
                    osb[2 * j]     = osb[2 * j] * exp_old + sc_w * g_e2m1_signed[bv & 0x0FU];
                    osb[2 * j + 1] = osb[2 * j + 1] * exp_old + sc_w * g_e2m1_signed[(bv >> 4) & 0x0FU];
                }
            }
        }
        float inv_den = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        for (size_t d = 0; d < hd; ++d) op[d] *= inv_den;
    }
    memcpy(out, tmp_out, n_q_heads * hd * sizeof(float));
    free(tmp_out);
    return SV_OK;
}

int sv_d4_4d4star_pack_cpu(const float *x, uint8_t *out_packed, size_t n_groups128) {
    if (x == NULL || out_packed == NULL || n_groups128 == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if (n_groups128 > SIZE_MAX / 128U || n_groups128 > SIZE_MAX / 25U) {
        return SV_ERR_OVERFLOW;
    }
    for (size_t i = 0; i < n_groups128 * 128U; ++i) {
        if (!isfinite(x[i])) return SV_ERR_NAN_INPUT;
    }
    pthread_once(&g_lut_once, init_luts_once);
    static const float mults[3] = {0.65f, 0.90f, 1.25f};
    const float sc_min = g_fp8_lut[1];
    const float sc_max = g_fp8_lut[126];

    for (size_t g = 0; g < n_groups128; ++g) {
        float rot[128];
        sv_fwht64_f32_cpu(x + g * 128U, rot, 2U);
        float sq = 0.0f;
        for (int i = 0; i < 128; ++i) sq += rot[i] * rot[i];
        float rms = sqrtf(sq / 128.0f);
        if (rms < 1e-8f) rms = 1e-8f;

        float best_mse = FLT_MAX;
        uint8_t best_sb = 1U;
        uint8_t best_codes[32];
        memset(best_codes, 0, sizeof(best_codes));

        for (int mi = 0; mi < 3; ++mi) {
            float target = rms * mults[mi];
            if (target < sc_min) target = sc_min;
            if (target > sc_max) target = sc_max;
            uint8_t sb = find_nearest_lut_u8(g_fp8_lut, 1, 126, target);
            float sc = g_fp8_lut[sb];
            float inv_sc = 1.0f / sc;
            uint8_t codes[32];
            float mse = 0.0f;
            for (int p = 0; p < 32; ++p) {
                float y0 = rot[4 * p + 0] * inv_sc;
                float y1 = rot[4 * p + 1] * inv_sc;
                float y2 = rot[4 * p + 2] * inv_sc;
                float y3 = rot[4 * p + 3] * inv_sc;
                uint8_t best_c = 0U;
                float best_d2 = FLT_MAX;
                for (int c = 0; c < 64; ++c) {
                    const float *pt = g_d4_4d4star[c];
                    float d0 = y0 - pt[0], d1 = y1 - pt[1], d2 = y2 - pt[2], d3 = y3 - pt[3];
                    float dist2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                    if (dist2 < best_d2) {
                        best_d2 = dist2;
                        best_c = (uint8_t)c;
                    }
                }
                codes[p] = best_c;
                const float *bpt = g_d4_4d4star[best_c];
                for (int k = 0; k < 4; ++k) {
                    float diff = rot[4 * p + k] - bpt[k] * sc;
                    mse += diff * diff;
                }
            }
            if (mse < best_mse) {
                best_mse = mse;
                best_sb = sb;
                memcpy(best_codes, codes, 32);
            }
        }
        uint8_t *dst = out_packed + g * 25U;
        dst[0] = best_sb;
        for (int t = 0; t < 8; ++t) {
            uint8_t c0 = best_codes[4 * t + 0] & 0x3FU;
            uint8_t c1 = best_codes[4 * t + 1] & 0x3FU;
            uint8_t c2 = best_codes[4 * t + 2] & 0x3FU;
            uint8_t c3 = best_codes[4 * t + 3] & 0x3FU;
            dst[1 + 3 * t + 0] = (uint8_t)(c0 | ((c1 & 0x03U) << 6));
            dst[1 + 3 * t + 1] = (uint8_t)((c1 >> 2) | ((c2 & 0x0FU) << 4));
            dst[1 + 3 * t + 2] = (uint8_t)((c2 >> 4) | (c3 << 2));
        }
    }
    return SV_OK;
}

int sv_dequant_d4_4d4star_h64_rows_cpu(const uint8_t *src, float *dst, size_t n_rows, size_t cols) {
    if (src == NULL || dst == NULL || n_rows == 0U || cols == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((cols % 128U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    pthread_once(&g_lut_once, init_luts_once);
    const size_t grps_per_row = cols / 128U;
    if (n_rows > SIZE_MAX / grps_per_row || n_rows > SIZE_MAX / cols) {
        return SV_ERR_OVERFLOW;
    }
    const size_t n_grp = n_rows * grps_per_row;
    if (n_grp > SIZE_MAX / 25U || n_grp > SIZE_MAX / 128U) {
        return SV_ERR_OVERFLOW;
    }
    /* Pre-validate all FP8 scales before mutating dst */
    for (size_t g = 0; g < n_grp; ++g) {
        if ((src[g * 25U] & 0x7FU) == 0x7FU) return SV_ERR_NAN_SCALE;
    }
    for (size_t g = 0; g < n_grp; ++g) {
        const uint8_t *gp = src + g * 25U;
        const float sc = g_fp8_lut[gp[0]];
        float tmp[128];
        for (int t = 0; t < 8; ++t) {
            uint8_t b0 = gp[1 + 3 * t + 0];
            uint8_t b1 = gp[1 + 3 * t + 1];
            uint8_t b2 = gp[1 + 3 * t + 2];
            uint8_t cs[4] = {
                (uint8_t)(b0 & 0x3FU),
                (uint8_t)(((b0 >> 6) & 0x03U) | ((b1 & 0x0FU) << 2)),
                (uint8_t)(((b1 >> 4) & 0x0FU) | ((b2 & 0x03U) << 4)),
                (uint8_t)((b2 >> 2) & 0x3FU)
            };
            for (int q = 0; q < 4; ++q) {
                const float *pt = g_d4_4d4star[cs[q]];
                int base = (4 * t + q) * 4;
                tmp[base + 0] = pt[0] * sc;
                tmp[base + 1] = pt[1] * sc;
                tmp[base + 2] = pt[2] * sc;
                tmp[base + 3] = pt[3] * sc;
            }
        }
        sv_fwht64_f32_cpu(tmp, dst + g * 128U, 2U);
    }
    return SV_OK;
}

static int gemv_d4_4d4star_on_xrot_cpu(
    const uint8_t *w_packed, const float *x_rot, float *y, size_t M, size_t K) {
    pthread_once(&g_lut_once, init_luts_once);
    const size_t n_grp = K / 128U;
    const size_t row_bytes = n_grp * 25U;
    /* Pre-validate all scale bytes before writing any output y[r] */
    for (size_t r = 0; r < M; ++r) {
        const uint8_t *row_ptr = w_packed + r * row_bytes;
        for (size_t g = 0; g < n_grp; ++g) {
            if ((row_ptr[g * 25U] & 0x7FU) == 0x7FU) return SV_ERR_NAN_SCALE;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 128)
#endif
    for (size_t r = 0; r < M; ++r) {
        const uint8_t *row_ptr = w_packed + r * row_bytes;
        float row_acc = 0.0f;
        for (size_t g = 0; g < n_grp; ++g) {
            const uint8_t *gp = row_ptr + g * 25U;
            const float sc = g_fp8_lut[gp[0]];
            const float *xg = x_rot + g * 128U;
            float gsum = 0.0f;
            for (int t = 0; t < 8; ++t) {
                uint8_t b0 = gp[1 + 3 * t + 0];
                uint8_t b1 = gp[1 + 3 * t + 1];
                uint8_t b2 = gp[1 + 3 * t + 2];
                const float *c0 = g_d4_4d4star[b0 & 0x3FU];
                const float *c1 = g_d4_4d4star[((b0 >> 6) & 0x03U) | ((b1 & 0x0FU) << 2)];
                const float *c2 = g_d4_4d4star[((b1 >> 4) & 0x0FU) | ((b2 & 0x03U) << 4)];
                const float *c3 = g_d4_4d4star[(b2 >> 2) & 0x3FU];
                const float *xp = xg + t * 16U;
                gsum += c0[0] * xp[0]  + c0[1] * xp[1]  + c0[2] * xp[2]  + c0[3] * xp[3]
                      + c1[0] * xp[4]  + c1[1] * xp[5]  + c1[2] * xp[6]  + c1[3] * xp[7]
                      + c2[0] * xp[8]  + c2[1] * xp[9]  + c2[2] * xp[10] + c2[3] * xp[11]
                      + c3[0] * xp[12] + c3[1] * xp[13] + c3[2] * xp[14] + c3[3] * xp[15];
            }
            row_acc += sc * gsum;
        }
        y[r] = row_acc;
    }
    return SV_OK;
}

int sv_gemv_d4_4d4star_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K) {
    if (w_packed == NULL || x == NULL || y == NULL || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 128U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (K > SIZE_MAX / sizeof(float)) return SV_ERR_OVERFLOW;
    const size_t n_grp_k = K / 128U;
    if (n_grp_k > SIZE_MAX / 25U || M > SIZE_MAX / (n_grp_k * 25U)) return SV_ERR_OVERFLOW;
    float *x_rot = (float *)malloc(K * sizeof(float));
    if (x_rot == NULL) return SV_ERR_ALLOC_FAILED;
    sv_fwht64_f32_cpu(x, x_rot, K / 64U);
    int rc = gemv_d4_4d4star_on_xrot_cpu(w_packed, x_rot, y, M, K);
    free(x_rot);
    return rc;
}

int sv_gemm_d4_4d4star_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t B, size_t M, size_t K) {
    if (w_packed == NULL || x == NULL || y == NULL || B == 0U || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 128U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (B > SIZE_MAX / K || (B * K) > SIZE_MAX / sizeof(float) || B > SIZE_MAX / M) return SV_ERR_OVERFLOW;
    const size_t n_grp_k = K / 128U;
    if (n_grp_k > SIZE_MAX / 25U || M > SIZE_MAX / (n_grp_k * 25U)) return SV_ERR_OVERFLOW;
    float *x_rot = (float *)malloc(B * K * sizeof(float));
    if (x_rot == NULL) return SV_ERR_ALLOC_FAILED;
    sv_fwht64_f32_cpu(x, x_rot, B * (K / 64U));
    int rc = SV_OK;
    for (size_t b = 0; b < B; ++b) {
        rc = gemv_d4_4d4star_on_xrot_cpu(w_packed, x_rot + b * K, y + b * M, M, K);
        if (rc != SV_OK) break;
    }
    free(x_rot);
    return rc;
}

int sv_d4_shift256_h128_pack_cpu(const float *x, uint8_t *out_packed, size_t n_groups128) {
    if (x == NULL || out_packed == NULL || n_groups128 == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if (n_groups128 > SIZE_MAX / 128U || n_groups128 > SIZE_MAX / 33U) return SV_ERR_OVERFLOW;
    for (size_t i = 0; i < n_groups128 * 128U; ++i) {
        if (!isfinite(x[i])) return SV_ERR_NAN_INPUT;
    }
    pthread_once(&g_lut_once, init_luts_once);
    static const float mults[3] = {0.55f, 0.75f, 1.00f};
    const float sc_min = g_fp8_lut[1];
    const float sc_max = g_fp8_lut[126];

    for (size_t g = 0; g < n_groups128; ++g) {
        float rot[128];
        sv_fwht64_f32_cpu(x + g * 128U, rot, 2U);
        float sq = 0.0f;
        for (int i = 0; i < 128; ++i) sq += rot[i] * rot[i];
        float rms = sqrtf(sq / 128.0f);
        if (rms < 1e-8f) rms = 1e-8f;
        float best_mse = FLT_MAX;
        uint8_t best_sb = 1U;
        uint8_t best_codes[32];
        memset(best_codes, 0, sizeof(best_codes));
        for (int mi = 0; mi < 3; ++mi) {
            float target = rms * mults[mi];
            if (target < sc_min) target = sc_min;
            if (target > sc_max) target = sc_max;
            uint8_t sb = find_nearest_lut_u8(g_fp8_lut, 1, 126, target);
            float sc = g_fp8_lut[sb];
            float inv_sc = 1.0f / sc;
            uint8_t codes[32];
            float mse = 0.0f;
            for (int p = 0; p < 32; ++p) {
                float y0 = rot[4 * p + 0] * inv_sc, y1 = rot[4 * p + 1] * inv_sc;
                float y2 = rot[4 * p + 2] * inv_sc, y3 = rot[4 * p + 3] * inv_sc;
                uint8_t best_c = 0U;
                float best_d2 = FLT_MAX;
                for (int c = 0; c < 256; ++c) {
                    const float *pt = g_d4_shift256[c];
                    float d0 = y0 - pt[0], d1 = y1 - pt[1], d2 = y2 - pt[2], d3 = y3 - pt[3];
                    float dist2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                    if (dist2 < best_d2) { best_d2 = dist2; best_c = (uint8_t)c; }
                }
                codes[p] = best_c;
                const float *bpt = g_d4_shift256[best_c];
                for (int k = 0; k < 4; ++k) {
                    float diff = rot[4 * p + k] - bpt[k] * sc;
                    mse += diff * diff;
                }
            }
            if (mse < best_mse) {
                best_mse = mse;
                best_sb = sb;
                memcpy(best_codes, codes, 32);
            }
        }
        uint8_t *dst = out_packed + g * 33U;
        dst[0] = best_sb;
        memcpy(dst + 1, best_codes, 32);
    }
    return SV_OK;
}

int sv_gemv_d4_shift256_h128_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K) {
    if (w_packed == NULL || x == NULL || y == NULL || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 128U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (K > SIZE_MAX / sizeof(float)) return SV_ERR_OVERFLOW;
    const size_t n_grp = K / 128U;
    if (n_grp > SIZE_MAX / 33U || M > SIZE_MAX / (n_grp * 33U)) return SV_ERR_OVERFLOW;
    const size_t row_bytes = n_grp * 33U;
    /* Pre-validate all scale bytes before writing any output y[r] */
    for (size_t r = 0; r < M; ++r) {
        const uint8_t *row_ptr = w_packed + r * row_bytes;
        for (size_t g = 0; g < n_grp; ++g) {
            if ((row_ptr[g * 33U] & 0x7FU) == 0x7FU) return SV_ERR_NAN_SCALE;
        }
    }
    pthread_once(&g_lut_once, init_luts_once);
    float *x_rot = (float *)malloc(K * sizeof(float));
    if (x_rot == NULL) return SV_ERR_ALLOC_FAILED;
    sv_fwht64_f32_cpu(x, x_rot, K / 64U);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 128)
#endif
    for (size_t r = 0; r < M; ++r) {
        const uint8_t *row_ptr = w_packed + r * row_bytes;
        float row_acc = 0.0f;
        for (size_t g = 0; g < n_grp; ++g) {
            const uint8_t *gp = row_ptr + g * 33U;
            const float sc = g_fp8_lut[gp[0]];
            const float *xg = x_rot + g * 128U;
            float gsum = 0.0f;
            for (size_t p = 0; p < 32U; ++p) {
                const float *c = g_d4_shift256[gp[1U + p]];
                const float *xp = xg + p * 4U;
                gsum += c[0] * xp[0] + c[1] * xp[1] + c[2] * xp[2] + c[3] * xp[3];
            }
            row_acc += sc * gsum;
        }
        y[r] = row_acc;
    }
    free(x_rot);
    return SV_OK;
}

/* Graceful CPU-only fallback stubs when built without NVCC */
#ifndef SV_ENABLE_CUDA
int sv_cuda_available(void) { return 0; }

int sv_gemv_d4_shift256_h64_cuda(
    const uint8_t *w_packed_host, const float *x_host, float *y_host,
    size_t M, size_t K, int iters, double *out_kernel_ms) {
    (void)w_packed_host; (void)x_host; (void)y_host; (void)M; (void)K;
    (void)iters; (void)out_kernel_ms;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_gemv_e8_h64_cuda(
    const uint8_t *w_packed_host, const float *x_host, float *y_host,
    size_t M, size_t K, int apply_h64, int iters, double *out_kernel_ms) {
    (void)w_packed_host; (void)x_host; (void)y_host; (void)M; (void)K;
    (void)apply_h64; (void)iters; (void)out_kernel_ms;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_gemv_e8_ple_gl128_cuda(
    const uint8_t *w_packed_host, const float *gl_mats_host, const float *x_host, float *y_host,
    size_t M, size_t K, int iters, double *out_kernel_ms) {
    (void)w_packed_host; (void)gl_mats_host; (void)x_host; (void)y_host; (void)M; (void)K;
    (void)iters; (void)out_kernel_ms;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_tiled_lm_head_cuda(
    const uint8_t *w_packed_host, uint32_t codec_id, const float *x_host,
    float *y_logits_host, size_t V, size_t K, size_t tile_rows,
    int32_t *out_argmax, float *out_max_logit, int iters, double *out_kernel_ms) {
    (void)w_packed_host; (void)codec_id; (void)x_host; (void)y_logits_host;
    (void)V; (void)K; (void)tile_rows; (void)out_argmax; (void)out_max_logit;
    (void)iters; (void)out_kernel_ms;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_packed_q5_sparse_attn_cuda(
    const float *q_host, const float *q_idx_host, const uint8_t *idx_k_blk4_host,
    const uint8_t *k_q_host, const uint8_t *k_sc_host, const uint8_t *v_q_host,
    const uint8_t *v_sc_host, float *out_host, int32_t *selected_blocks_host,
    size_t T, size_t n_q_heads, size_t n_kv_heads, size_t hd, size_t idx_hd,
    size_t top_k_blocks, int iters, double *out_kernel_ms) {
    (void)q_host; (void)q_idx_host; (void)idx_k_blk4_host; (void)k_q_host;
    (void)k_sc_host; (void)v_q_host; (void)v_sc_host; (void)out_host;
    (void)selected_blocks_host; (void)T; (void)n_q_heads; (void)n_kv_heads;
    (void)hd; (void)idx_hd; (void)top_k_blocks; (void)iters; (void)out_kernel_ms;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_soak_burst(size_t n_elems, int inner_iters, double *out_ms) {
    (void)n_elems; (void)inner_iters; (void)out_ms;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_mem_info(uint64_t *free_bytes, uint64_t *total_bytes) {
    (void)free_bytes; (void)total_bytes;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_reset(void) {
    return SV_OK;
}

int sv_cuda_memcpy_h2d_from_mmap(
    const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length,
    uint64_t dst_devptr, int drop_page_cache) {
    (void)m; (void)offset; (void)length; (void)dst_devptr; (void)drop_page_cache;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_fwht64_devptr(uint64_t x_in_dp, uint64_t x_out_dp, size_t n_blocks, uint64_t stream_ptr) {
    (void)x_in_dp; (void)x_out_dp; (void)n_blocks; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_gemm_e8_on_xrot_devptr(
    uint64_t w_packed_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    (void)w_packed_dp; (void)x_rot_dp; (void)y_dp; (void)B; (void)M; (void)K; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_linear_e8_h64_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, int apply_h64, uint64_t stream_ptr) {
    (void)w_packed_dp; (void)x_dp; (void)x_rot_dp; (void)y_dp;
    (void)B; (void)M; (void)K; (void)apply_h64; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_linear_d4_shift256_h64_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    (void)w_packed_dp; (void)x_dp; (void)x_rot_dp; (void)y_dp;
    (void)B; (void)M; (void)K; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_linear_mxfp8_g32_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    (void)w_packed_dp; (void)x_dp; (void)y_dp; (void)B; (void)M; (void)K; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_tiled_lm_head_devptr(
    uint64_t w_packed_dp, uint32_t codec_id, uint64_t x_dp, uint64_t x_rot_dp,
    uint64_t y_logits_dp, size_t V, size_t K, size_t tile_rows, uint64_t stream_ptr) {
    (void)w_packed_dp; (void)codec_id; (void)x_dp; (void)x_rot_dp;
    (void)y_logits_dp; (void)V; (void)K; (void)tile_rows; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_rms_norm_devptr(
    uint64_t x_dp, uint64_t weight_dp, uint64_t out_dp,
    size_t n_rows, size_t dim, size_t group_size, float eps, int add_one, uint64_t stream_ptr) {
    (void)x_dp; (void)weight_dp; (void)out_dp;
    (void)n_rows; (void)dim; (void)group_size; (void)eps; (void)add_one; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_silu_mul_devptr(
    uint64_t gate_dp, uint64_t up_dp, uint64_t out_dp, size_t n, uint64_t stream_ptr) {
    (void)gate_dp; (void)up_dp; (void)out_dp; (void)n; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_silu_mul_chunked_devptr(
    uint64_t gate_up_dp, uint64_t out_dp, size_t n_rows, size_t interm, uint64_t stream_ptr) {
    (void)gate_up_dp; (void)out_dp; (void)n_rows; (void)interm; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_rope_apply_bh_devptr(
    uint64_t x_dp, uint64_t cos_dp, uint64_t sin_dp,
    size_t B, size_t H, size_t S, size_t head_dim, size_t rot_dim, uint64_t stream_ptr) {
    (void)x_dp; (void)cos_dp; (void)sin_dp;
    (void)B; (void)H; (void)S; (void)head_dim; (void)rot_dim; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_gdn_recurrent_step_devptr(
    uint64_t q_dp, uint64_t k_dp, uint64_t v_dp, uint64_t g_dp, uint64_t beta_dp,
    uint64_t state_dp, uint64_t out_dp,
    size_t B, size_t nk, size_t nv, size_t dk, size_t dv, uint64_t stream_ptr) {
    (void)q_dp; (void)k_dp; (void)v_dp; (void)g_dp; (void)beta_dp;
    (void)state_dp; (void)out_dp; (void)B; (void)nk; (void)nv; (void)dk; (void)dv; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_moe_hot_dispatch_d4_devptr(
    uint64_t hot_gu_dp, uint64_t hot_dn_dp,
    uint64_t gu_bpe, uint64_t dn_bpe,
    const int32_t *hot_slots, const float *hot_weights, size_t n_hot, size_t n_hot_slots,
    uint64_t x_rot_dp, uint64_t scratch_gu_dp, uint64_t scratch_h_dp, uint64_t scratch_hrot_dp,
    uint64_t out_dp, size_t hdim, size_t interm, uint64_t stream_ptr) {
    (void)hot_gu_dp; (void)hot_dn_dp; (void)gu_bpe; (void)dn_bpe;
    (void)hot_slots; (void)hot_weights; (void)n_hot; (void)n_hot_slots;
    (void)x_rot_dp; (void)scratch_gu_dp; (void)scratch_h_dp; (void)scratch_hrot_dp;
    (void)out_dp; (void)hdim; (void)interm; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_nvfp4_pack_devptr(
    uint64_t x_dp, uint64_t q_u8_dp, uint64_t sc_u8_dp,
    size_t n_vecs, size_t hd, uint64_t stream_ptr) {
    (void)x_dp; (void)q_u8_dp; (void)sc_u8_dp; (void)n_vecs; (void)hd; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_nvfp4_gqa_decode_devptr(
    uint64_t q_dp, uint64_t k_q_dp, uint64_t k_sc_dp, uint64_t v_q_dp, uint64_t v_sc_dp,
    uint64_t sel_blocks_dp, uint64_t out_dp,
    size_t n_q_heads, size_t n_kv_heads, size_t hd,
    size_t k_sel_blocks, size_t tail_start, size_t tail_len, uint64_t stream_ptr) {
    (void)q_dp; (void)k_q_dp; (void)k_sc_dp; (void)v_q_dp; (void)v_sc_dp;
    (void)sel_blocks_dp; (void)out_dp; (void)n_q_heads; (void)n_kv_heads; (void)hd;
    (void)k_sel_blocks; (void)tail_start; (void)tail_len; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_geglu_mul_devptr(uint64_t gate_dp, uint64_t up_dp, uint64_t out_dp, size_t n, uint64_t stream_ptr) {
    (void)gate_dp; (void)up_dp; (void)out_dp; (void)n; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_relu2_devptr(uint64_t x_dp, uint64_t out_dp, size_t n, uint64_t stream_ptr) {
    (void)x_dp; (void)out_dp; (void)n; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_clamped_swiglu_devptr(
    uint64_t gate_dp, uint64_t up_dp, uint64_t gate_bias_dp, uint64_t up_bias_dp,
    uint64_t out_dp, size_t n_rows, size_t interm, float alpha, float limit, uint64_t stream_ptr) {
    (void)gate_dp; (void)up_dp; (void)gate_bias_dp; (void)up_bias_dp;
    (void)out_dp; (void)n_rows; (void)interm; (void)alpha; (void)limit; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_logit_softcap_devptr(uint64_t x_dp, uint64_t out_dp, size_t n, float cap, uint64_t stream_ptr) {
    (void)x_dp; (void)out_dp; (void)n; (void)cap; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_mamba2_recurrent_step_devptr(
    uint64_t x_dp, uint64_t b_dp, uint64_t c_dp, uint64_t dt_dp, uint64_t a_dp, uint64_t d_skip_dp,
    uint64_t state_dp, uint64_t out_dp, size_t B, size_t H, size_t ng, size_t D, size_t N, uint64_t stream_ptr) {
    (void)x_dp; (void)b_dp; (void)c_dp; (void)dt_dp; (void)a_dp; (void)d_skip_dp;
    (void)state_dp; (void)out_dp; (void)B; (void)H; (void)ng; (void)D; (void)N; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_nvfp4_gqa_v5_decode_devptr(
    uint64_t q_dp, uint64_t k_q_dp, uint64_t k_sc_dp, uint64_t v_q_dp, uint64_t v_sc_dp,
    uint64_t k_bias_dp, uint64_t attn_sinks_dp, uint64_t rel_pos_bias_dp, uint64_t out_dp,
    size_t n_q_heads, size_t n_kv_heads, size_t hd, size_t start_pos, size_t seq_len, size_t kv_ring_cap,
    int k_eq_v, float attn_scale, float logit_softcap, uint64_t stream_ptr) {
    (void)q_dp; (void)k_q_dp; (void)k_sc_dp; (void)v_q_dp; (void)v_sc_dp;
    (void)k_bias_dp; (void)attn_sinks_dp; (void)rel_pos_bias_dp; (void)out_dp;
    (void)n_q_heads; (void)n_kv_heads; (void)hd; (void)start_pos; (void)seq_len; (void)kv_ring_cap;
    (void)k_eq_v; (void)attn_scale; (void)logit_softcap; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_linear_d4_4d4star_h64_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    (void)w_packed_dp; (void)x_dp; (void)x_rot_dp; (void)y_dp;
    (void)B; (void)M; (void)K; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}

int sv_cuda_linear_d4_shift256_h128_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    (void)w_packed_dp; (void)x_dp; (void)x_rot_dp; (void)y_dp;
    (void)B; (void)M; (void)K; (void)stream_ptr;
    return SV_ERR_CUDA_UNAVAILABLE;
}
#endif
