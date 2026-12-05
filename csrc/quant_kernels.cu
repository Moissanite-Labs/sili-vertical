/* SPDX-License-Identifier: Apache-2.0 */
#include "sili_vertical.h"

#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define SV_MAX_CUDA_DEVS 64
#define SV_CUDA_MAX_GRID_Y 65535U
#define SV_CUDA_MAX_WARP_ROWS ((size_t)INT_MAX / 32U)

static inline int sv_fits_i32(size_t v) {
    return v <= (size_t)INT_MAX;
}

static inline int sv_fits_grid_y(size_t v) {
    return v <= (size_t)SV_CUDA_MAX_GRID_Y;
}

static inline int sv_fits_warp_rows(size_t v) {
    return v <= (SV_CUDA_MAX_WARP_ROWS - 3U);
}

static inline int sv_mul_fits_i32(size_t a, size_t b) {
    return (a == 0U) || (b <= ((size_t)INT_MAX / a));
}

__constant__ float   c_fp8_lut[256];
__constant__ float4  c_d4_shift256[256];
__constant__ float4  c_d4_4d4star[64];
__constant__ float   c_u_e5m3_lut[256];
__constant__ float   c_ue8m0_lut[256];
__constant__ float   c_e2m1_signed[16];
__constant__ float   c_e2m1_pos[8];
__constant__ float   c_e8_shift[8];
__constant__ int32_t c_e8_tie_w[8];
__device__   int     g_dev_err_flag;

/* Lock hierarchy: always acquire g_cuda_err_mu BEFORE g_cuda_init_mu. */
static pthread_mutex_t g_cuda_init_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_cuda_err_mu  = PTHREAD_MUTEX_INITIALIZER;
static int g_cuda_luts_uploaded[SV_MAX_CUDA_DEVS] = {0};

static int ensure_cuda_luts(void) {
    pthread_mutex_lock(&g_cuda_init_mu);
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        pthread_mutex_unlock(&g_cuda_init_mu);
        return SV_ERR_CUDA_UNAVAILABLE;
    }
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= SV_MAX_CUDA_DEVS) {
        pthread_mutex_unlock(&g_cuda_init_mu);
        return SV_ERR_CUDA_RUNTIME;
    }
    if (g_cuda_luts_uploaded[cur_dev]) {
        pthread_mutex_unlock(&g_cuda_init_mu);
        return SV_OK;
    }

    float h_fp8[256];
    for (int b = 0; b < 256; ++b) {
        double sign = ((b >> 7) & 1) ? -1.0 : 1.0;
        int exp = (b >> 3) & 0x0F;
        int mant = b & 0x07;
        if (exp == 0) {
            h_fp8[b] = (float)(sign * ((double)mant / 8.0) * ldexp(1.0, -6));
        } else if (exp == 15 && mant == 7) {
            h_fp8[b] = NAN;
        } else {
            h_fp8[b] = (float)(sign * (1.0 + (double)mant / 8.0) * ldexp(1.0, exp - 7));
        }
    }

    float4 h_d4[256];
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
                        h_d4[idx] = make_float4((float)a, (float)b, (float)c, (float)d);
                        ++idx;
                    }
                }
            }
        }
    }

    float h_ue5m3[256];
    h_ue5m3[0] = 0.0f;
    for (int code = 1; code < 255; ++code) {
        int e = code >> 3;
        int m = code & 7;
        if (e == 0) {
            h_ue5m3[code] = (float)(((double)m / 8.0) * ldexp(1.0, -14));
        } else {
            h_ue5m3[code] = (float)((1.0 + (double)m / 8.0) * ldexp(1.0, e - 15));
        }
    }
    h_ue5m3[255] = NAN;

    const float h_e2m1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const float h_e2m1_pos[8] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f
    };
    float h_ue8m0[256];
    for (int e = 0; e < 255; ++e) {
        h_ue8m0[e] = (float)ldexp(1.0, e - 127);
    }
    h_ue8m0[255] = NAN;
    const float h_e8_shift[8] = {
        (float)(0.5 + 1.37e-6 * (0.31 + (0.66 * 0.0) / 7.0)),
        (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 1.0) / 7.0)),
        (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 2.0) / 7.0)),
        (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 3.0) / 7.0)),
        (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 4.0) / 7.0)),
        (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 5.0) / 7.0)),
        (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 6.0) / 7.0)),
        (float)(0.0 + 1.37e-6 * (0.31 + (0.66 * 7.0) / 7.0))
    };
    const int32_t h_tie[8] = {217, 283, 349, 415, 481, 547, 613, 679};

    float4 h_d4star[64];
    int sidx = 0;
    for (int s0 = -1; s0 <= 1; s0 += 2) {
        for (int s1 = -1; s1 <= 1; s1 += 2) {
            for (int s2 = -1; s2 <= 1; s2 += 2) {
                for (int s3 = -1; s3 <= 1; s3 += 2) {
                    h_d4star[sidx++] = make_float4(0.5f * (float)s0, 0.5f * (float)s1, 0.5f * (float)s2, 0.5f * (float)s3);
                    h_d4star[sidx++] = make_float4((float)s0, (float)s1, (float)s2, (float)s3);
                }
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int s = -2; s <= 2; s += 4) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            v[i] = (float)s;
            h_d4star[sidx++] = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            for (int si = -1; si <= 1; si += 2) {
                for (int sj = -1; sj <= 1; sj += 2) {
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    v[i] = (float)si;
                    v[j] = (float)sj;
                    h_d4star[sidx++] = make_float4(v[0], v[1], v[2], v[3]);
                }
            }
        }
    }

    cudaError_t err = cudaSuccess;
    if (err == cudaSuccess) err = cudaMemcpyToSymbol(c_fp8_lut, h_fp8, sizeof(h_fp8));
    if (err == cudaSuccess) err = cudaMemcpyToSymbol(c_d4_shift256, h_d4, sizeof(h_d4));
    if (err == cudaSuccess) err = cudaMemcpyToSymbol(c_d4_4d4star, h_d4star, sizeof(h_d4star));
    if (err == cudaSuccess) err = cudaMemcpyToSymbol(c_u_e5m3_lut, h_ue5m3, sizeof(h_ue5m3));
    if (err == cudaSuccess) err = cudaMemcpyToSymbol(c_ue8m0_lut, h_ue8m0, sizeof(h_ue8m0));
    if (err == cudaSuccess) err = cudaMemcpyToSymbol(c_e2m1_signed, h_e2m1, sizeof(h_e2m1));
    if (err == cudaSuccess) err = cudaMemcpyToSymbol(c_e2m1_pos, h_e2m1_pos, sizeof(h_e2m1_pos));
    if (err == cudaSuccess) err = cudaMemcpyToSymbol(c_e8_shift, h_e8_shift, sizeof(h_e8_shift));
    if (err == cudaSuccess) err = cudaMemcpyToSymbol(c_e8_tie_w, h_tie, sizeof(h_tie));

    if (err != cudaSuccess) {
        pthread_mutex_unlock(&g_cuda_init_mu);
        return SV_ERR_CUDA_RUNTIME;
    }
    g_cuda_luts_uploaded[cur_dev] = 1;
    pthread_mutex_unlock(&g_cuda_init_mu);
    return SV_OK;
}

extern "C" int sv_cuda_available(void) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 0;
    }
    return 1;
}

extern "C" int sv_cuda_mem_info(uint64_t *free_bytes, uint64_t *total_bytes) {
    if (free_bytes == NULL || total_bytes == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
        return SV_ERR_CUDA_RUNTIME;
    }
    *free_bytes = (uint64_t)f;
    *total_bytes = (uint64_t)t;
    return SV_OK;
}

extern "C" int sv_cuda_reset(void) {
    pthread_mutex_lock(&g_cuda_err_mu);
    pthread_mutex_lock(&g_cuda_init_mu);
    int cur_dev = -1;
    (void)cudaGetDevice(&cur_dev);
    cudaError_t err = cudaDeviceReset();
    if (cur_dev >= 0 && cur_dev < SV_MAX_CUDA_DEVS) {
        g_cuda_luts_uploaded[cur_dev] = 0;
    } else {
        memset(g_cuda_luts_uploaded, 0, sizeof(g_cuda_luts_uploaded));
    }
    pthread_mutex_unlock(&g_cuda_init_mu);
    pthread_mutex_unlock(&g_cuda_err_mu);
    return (err == cudaSuccess) ? SV_OK : SV_ERR_CUDA_RUNTIME;
}

/* Warp-level butterfly FWHT-64 (1 warp = 32 lanes, 2 elements per lane, 0 shared/local mem) */
__global__
void k_fwht64(const float * __restrict__ x_in, float * __restrict__ x_out, int n_blocks) {
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= n_blocks) return;

    const float *src = x_in + wid * 64;
    float *dst = x_out + wid * 64;

    float a = src[lane];
    float b = src[lane + 32];

    /* Stage h=32: pair (lane, lane+32) */
    float u = a + b;
    float v = a - b;
    a = u;
    b = v;

    /* Stages h=16, 8, 4, 2, 1 via warp shuffle XOR */
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float oa = __shfl_xor_sync(0xFFFFFFFFU, a, mask);
        float ob = __shfl_xor_sync(0xFFFFFFFFU, b, mask);
        int hi = (lane & mask) != 0;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }

    dst[lane]      = a * 0.125f;
    dst[lane + 32] = b * 0.125f;
}

/* Block-diagonal GL(128)^H transform: 1 block of 128 threads per head */
__global__
void k_gl128(const float * __restrict__ gl_mats, const float * __restrict__ x_in, float * __restrict__ x_out) {
    __shared__ float sx[128];
    int h = blockIdx.x;
    int r = threadIdx.x;
    sx[r] = x_in[h * 128 + r];
    __syncthreads();

    const float *mrow = gl_mats + h * (128 * 128) + r * 128;
    float sum = 0.0f;
    #pragma unroll 4
    for (int c = 0; c < 128; c += 4) {
        float4 mv = reinterpret_cast<const float4 *>(mrow + c)[0];
        sum = fmaf(mv.x, sx[c + 0], sum);
        sum = fmaf(mv.y, sx[c + 1], sum);
        sum = fmaf(mv.z, sx[c + 2], sum);
        sum = fmaf(mv.w, sx[c + 3], sum);
    }
    x_out[h * 128 + r] = sum;
}

/* Fused D4_SHIFT256 + H64 dequant-GEMV on x_rot (shared-memory LUT avoids 32-way cmem serialization!) */
__global__
void k_gemv_d4_shift256_xrot(
    const uint8_t * __restrict__ w_packed,
    const float * __restrict__ x_rot,
    float * __restrict__ y,
    int M, int n_grp) {
    __shared__ float4 s_d4[256];
    __shared__ float  s_fp8[256];

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_d4[i] = c_d4_shift256[i];
        s_fp8[i] = c_fp8_lut[i];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= M) return;

    const uint8_t *row_ptr = w_packed + (size_t)row * (size_t)n_grp * 17U;
    float acc = 0.0f;

    for (int g = lane; g < n_grp; g += 32) {
        const uint8_t *gp = row_ptr + (size_t)g * 17U;
        uint8_t sc_b = gp[0];
        if ((sc_b & 0x7FU) == 0x7FU) {
            atomicExch(&g_dev_err_flag, 1);
        }
        float sc = s_fp8[sc_b];
        const float4 *xg4 = reinterpret_cast<const float4 *>(x_rot + (size_t)g * 64U);
        float gsum = 0.0f;
        #pragma unroll 4
        for (int p = 0; p < 16; ++p) {
            float4 wv = s_d4[gp[1 + p]];
            float4 xv = xg4[p];
            gsum = fmaf(wv.x, xv.x, gsum);
            gsum = fmaf(wv.y, xv.y, gsum);
            gsum = fmaf(wv.z, xv.z, gsum);
            gsum = fmaf(wv.w, xv.w, gsum);
        }
        acc = fmaf(sc, gsum, acc);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

__device__ __forceinline__ int32_t dev_floor_div32(int32_t x) {
    return (x >= 0) ? (x >> 5) : -(((-x) + 31) >> 5);
}

/* Fully register-resident (0 LDL/STL!) exact-int D8 decoder */
__device__ __forceinline__ void dev_decode_d8_exact(
    int32_t u0, int32_t u1, int32_t u2, int32_t u3,
    int32_t u4, int32_t u5, int32_t u6, int32_t u7,
    int32_t &f0, int32_t &f1, int32_t &f2, int32_t &f3,
    int32_t &f4, int32_t &f5, int32_t &f6, int32_t &f7) {
    f0 = dev_floor_div32(u0 + 15);
    f1 = dev_floor_div32(u1 + 15);
    f2 = dev_floor_div32(u2 + 15);
    f3 = dev_floor_div32(u3 + 15);
    f4 = dev_floor_div32(u4 + 15);
    f5 = dev_floor_div32(u5 + 15);
    f6 = dev_floor_div32(u6 + 15);
    f7 = dev_floor_div32(u7 + 15);

    if (((f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7) & 1) != 0) {
        int worst_i = 0;
        int32_t worst_key = -1;
        int32_t worst_r = 0;

        #define CHECK_LANE(IDX, UV, FV, WT) do { \
            int32_t r_ = (UV) - (FV) * 32; \
            int32_t ar_ = (r_ < 0) ? -r_ : r_; \
            int32_t k_ = ar_ * 4096 + ((r_ <= 0) ? (WT) : -(WT)); \
            if (k_ > worst_key) { worst_key = k_; worst_i = (IDX); worst_r = r_; } \
        } while (0)

        CHECK_LANE(0, u0, f0, 217);
        CHECK_LANE(1, u1, f1, 283);
        CHECK_LANE(2, u2, f2, 349);
        CHECK_LANE(3, u3, f3, 415);
        CHECK_LANE(4, u4, f4, 481);
        CHECK_LANE(5, u5, f5, 547);
        CHECK_LANE(6, u6, f6, 613);
        CHECK_LANE(7, u7, f7, 679);
        #undef CHECK_LANE

        int32_t d = (worst_r > 0) ? 1 : -1;
        if (worst_i == 0) f0 += d;
        else if (worst_i == 1) f1 += d;
        else if (worst_i == 2) f2 += d;
        else if (worst_i == 3) f3 += d;
        else if (worst_i == 4) f4 += d;
        else if (worst_i == 5) f5 += d;
        else if (worst_i == 6) f6 += d;
        else f7 += d;
    }
}

/* Fused E8 + H64 / E8_PLE_OFFLINE dequant-GEMV (1 lane per E8 8-elem sub-block, <=48 regs, 0 LDL/STL) */
__global__
void k_gemv_e8_xvec(
    const uint8_t * __restrict__ w_packed,
    const float * __restrict__ x_vec,
    float * __restrict__ y,
    int M, int n_grp) {
    __shared__ float s_fp8[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_fp8[i] = c_fp8_lut[i];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= M) return;

    const uint8_t *row_ptr = w_packed + (size_t)row * (size_t)n_grp * 33U;
    int n_sub = n_grp * 8;
    float acc = 0.0f;

    for (int sb = lane; sb < n_sub; sb += 32) {
        int g = sb >> 3;
        int blk = sb & 7;
        const uint8_t *gp = row_ptr + (size_t)g * 33U;
        uint8_t sc_b = gp[0];
        if ((sc_b & 0x7FU) == 0x7FU) {
            atomicExch(&g_dev_err_flag, 1);
        }
        float sc = s_fp8[sc_b];
        const uint8_t *b4 = gp + 1 + blk * 4;

        int32_t k0 = (int32_t)(b4[0] & 15U);
        int32_t k1 = (int32_t)((b4[0] >> 4) & 15U);
        int32_t k2 = (int32_t)(b4[1] & 15U);
        int32_t k3 = (int32_t)((b4[1] >> 4) & 15U);
        int32_t k4 = (int32_t)(b4[2] & 15U);
        int32_t k5 = (int32_t)((b4[2] >> 4) & 15U);
        int32_t k6 = (int32_t)(b4[3] & 15U);
        int32_t k7 = (int32_t)((b4[3] >> 4) & 15U);

        int32_t m0 = 4 * k0 - 2 * k1 + k7;
        int32_t m1 = 2 * k1 - 2 * k2 + k7;
        int32_t m2 = 2 * k2 - 2 * k3 + k7;
        int32_t m3 = 2 * k3 - 2 * k4 + k7;
        int32_t m4 = 2 * k4 - 2 * k5 + k7;
        int32_t m5 = 2 * k5 - 2 * k6 + k7;
        int32_t m6 = 2 * k6 + k7;
        int32_t m7 = k7;

        int32_t u0 = m0 - 1;
        int32_t f10, f11, f12, f13, f14, f15, f16, f17;
        int32_t f20, f21, f22, f23, f24, f25, f26, f27;
        dev_decode_d8_exact(u0, m1, m2, m3, m4, m5, m6, m7,
                            f10, f11, f12, f13, f14, f15, f16, f17);
        dev_decode_d8_exact(u0 - 16, m1 - 16, m2 - 16, m3 - 16,
                            m4 - 16, m5 - 16, m6 - 16, m7 - 16,
                            f20, f21, f22, f23, f24, f25, f26, f27);

        int32_t sq1 = 0, sq2 = 0, lin1 = 0, lin2 = 0;
        #define ACC_ERR(UV, FA, FB, WT) do { \
            int32_t e1_ = (UV) - (FA) * 32; \
            int32_t e2_ = (UV) - ((FB) * 32 + 16); \
            sq1 += e1_ * e1_; sq2 += e2_ * e2_; \
            lin1 += e1_ * (WT); lin2 += e2_ * (WT); \
        } while (0)
        ACC_ERR(u0, f10, f20, 217);
        ACC_ERR(m1, f11, f21, 283);
        ACC_ERR(m2, f12, f22, 349);
        ACC_ERR(m3, f13, f23, 415);
        ACC_ERR(m4, f14, f24, 481);
        ACC_ERR(m5, f15, f25, 547);
        ACC_ERR(m6, f16, f26, 613);
        ACC_ERR(m7, f17, f27, 679);
        #undef ACC_ERR

        int use_c2 = (sq2 < sq1) || (sq2 == sq1 && lin2 > lin1);
        int32_t q0 = use_c2 ? (32 * f20 + 16) : (32 * f10);
        int32_t q1 = use_c2 ? (32 * f21 + 16) : (32 * f11);
        int32_t q2 = use_c2 ? (32 * f22 + 16) : (32 * f12);
        int32_t q3 = use_c2 ? (32 * f23 + 16) : (32 * f13);
        int32_t q4 = use_c2 ? (32 * f24 + 16) : (32 * f14);
        int32_t q5 = use_c2 ? (32 * f25 + 16) : (32 * f15);
        int32_t q6 = use_c2 ? (32 * f26 + 16) : (32 * f16);
        int32_t q7 = use_c2 ? (32 * f27 + 16) : (32 * f17);

        const float4 *xb = reinterpret_cast<const float4 *>(x_vec + (size_t)sb * 8U);
        float4 x03 = xb[0];
        float4 x47 = xb[1];

        float sdot = 0.0f;
        sdot = fmaf(0.5f * (float)(m0 - q0) - c_e8_shift[0], x03.x, sdot);
        sdot = fmaf(0.5f * (float)(m1 - q1) - c_e8_shift[1], x03.y, sdot);
        sdot = fmaf(0.5f * (float)(m2 - q2) - c_e8_shift[2], x03.z, sdot);
        sdot = fmaf(0.5f * (float)(m3 - q3) - c_e8_shift[3], x03.w, sdot);
        sdot = fmaf(0.5f * (float)(m4 - q4) - c_e8_shift[4], x47.x, sdot);
        sdot = fmaf(0.5f * (float)(m5 - q5) - c_e8_shift[5], x47.y, sdot);
        sdot = fmaf(0.5f * (float)(m6 - q6) - c_e8_shift[6], x47.z, sdot);
        sdot = fmaf(0.5f * (float)(m7 - q7) - c_e8_shift[7], x47.w, sdot);
        acc = fmaf(sc, sdot, acc);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

/* Fused packed_q5 NVFP4 sparse GQA attention kernel (1 block of 128 threads = 1 Q head, 0 LDL/STL) */
__global__
void k_nvfp4_sparse_gqa_attn(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_q,
    const uint8_t * __restrict__ k_sc,
    const uint8_t * __restrict__ v_q,
    const uint8_t * __restrict__ v_sc,
    const int32_t * __restrict__ sel_blocks,
    float * __restrict__ out,
    int n_kv_heads,
    int q_per_kv,
    int hd,
    int k_sel) {
    extern __shared__ float smem[];
    float *sq = smem;               /* [hd] */
    float *sout = smem + hd;        /* [hd] */
    __shared__ float s_ue5m3[256];
    __shared__ float s_e2m1[16];
    __shared__ float s_red[4];
    __shared__ float s_logit;

    int qh = blockIdx.x;
    int kvh = qh / q_per_kv;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    for (int i = tid; i < 256; i += blockDim.x) {
        s_ue5m3[i] = c_u_e5m3_lut[i];
    }
    if (tid < 16) {
        s_e2m1[tid] = c_e2m1_signed[tid];
    }
    for (int d = tid; d < hd; d += blockDim.x) {
        sq[d] = q[(size_t)qh * (size_t)hd + (size_t)d];
        sout[d] = 0.0f;
    }
    __syncthreads();

    float inv_sqrt_hd = rsqrtf((float)hd);
    float running_max = -FLT_MAX;
    float running_sum = 0.0f;
    int hd2 = hd >> 1;
    int n_sc = hd >> 4;
    size_t tok_stride_q = (size_t)n_kv_heads * (size_t)hd2;
    size_t tok_stride_sc = (size_t)n_kv_heads * (size_t)n_sc;

    for (int bi = 0; bi < k_sel; ++bi) {
        int t_base = sel_blocks[bi] * 4;
        for (int dt = 0; dt < 4; ++dt) {
            int t = t_base + dt;
            const uint8_t *kq_t = k_q + (size_t)t * tok_stride_q + (size_t)kvh * (size_t)hd2;
            const uint8_t *ksc_t = k_sc + (size_t)t * tok_stride_sc + (size_t)kvh * (size_t)n_sc;
            const uint8_t *vq_t = v_q + (size_t)t * tok_stride_q + (size_t)kvh * (size_t)hd2;
            const uint8_t *vsc_t = v_sc + (size_t)t * tok_stride_sc + (size_t)kvh * (size_t)n_sc;

            float p_dot = 0.0f;
            for (int j = tid; j < hd2; j += blockDim.x) {
                uint8_t ksc_b = ksc_t[j >> 3];
                if (ksc_b == 255U) {
                    atomicExch(&g_dev_err_flag, 1);
                }
                float sc = s_ue5m3[ksc_b];
                uint8_t bv = kq_t[j];
                float k0 = s_e2m1[bv & 0x0FU] * sc;
                float k1 = s_e2m1[(bv >> 4) & 0x0FU] * sc;
                p_dot = fmaf(sq[2 * j], k0, p_dot);
                p_dot = fmaf(sq[2 * j + 1], k1, p_dot);
            }

            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                p_dot += __shfl_down_sync(0xFFFFFFFFU, p_dot, off);
            }
            if (lane == 0) {
                s_red[wid] = p_dot;
            }
            __syncthreads();

            if (tid == 0) {
                float full_dot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
                s_logit = full_dot * inv_sqrt_hd;
            }
            __syncthreads();

            float logit = s_logit;
            float new_max = (logit > running_max) ? logit : running_max;
            float exp_old = (running_sum > 0.0f) ? expf(running_max - new_max) : 0.0f;
            float exp_cur = expf(logit - new_max);
            running_sum = running_sum * exp_old + exp_cur;
            running_max = new_max;

            for (int j = tid; j < hd2; j += blockDim.x) {
                uint8_t vsc_b = vsc_t[j >> 3];
                if (vsc_b == 255U) {
                    atomicExch(&g_dev_err_flag, 1);
                }
                float sc_w = exp_cur * s_ue5m3[vsc_b];
                uint8_t bv = vq_t[j];
                sout[2 * j]     = fmaf(sc_w, s_e2m1[bv & 0x0FU], sout[2 * j] * exp_old);
                sout[2 * j + 1] = fmaf(sc_w, s_e2m1[(bv >> 4) & 0x0FU], sout[2 * j + 1] * exp_old);
            }
            __syncthreads();
        }
    }

    float inv_den = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    for (int d = tid; d < hd; d += blockDim.x) {
        out[(size_t)qh * (size_t)hd + (size_t)d] = sout[d] * inv_den;
    }
}

/* Controlled thermal-soak FMA kernel (bounded compute burst for Pass 3 telemetry) */
__global__
void k_soak_fma(float * __restrict__ buf, int n_elems, int inner_iters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float a = buf[idx];
    float b = 1.00001f;
    float c = 0.00001f;
    for (int i = 0; i < inner_iters; ++i) {
        a = fmaf(a, b, c);
        a = fmaf(a, 0.99999f, -c);
    }
    buf[idx] = a;
}

extern "C" int sv_gemv_d4_shift256_h64_cuda(
    const uint8_t *w_packed_host, const float *x_host, float *y_host,
    size_t M, size_t K, int iters, double *out_kernel_ms) {
    if (w_packed_host == NULL || x_host == NULL || y_host == NULL || M == 0 || K == 0 || iters <= 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t n_grp = K / 64U;
    if (!sv_fits_warp_rows(M) || !sv_fits_warp_rows(n_grp)) {
        return SV_ERR_OVERFLOW;
    }
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }

    size_t w_bytes = M * n_grp * 17U;
    uint8_t *d_w = NULL;
    float *d_x = NULL, *d_xrot = NULL, *d_y = NULL;
    cudaEvent_t ev0 = NULL, ev1 = NULL;

    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&d_x, K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_xrot, K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y, M * sizeof(float)) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }
    if (cudaMemcpy(d_w, w_packed_host, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_x, x_host, K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }

    {
        int fwht_grid = (int)((n_grp + 3U) / 4U);
        int gemv_grid = (int)((M + 3U) / 4U);
        int zero_flag = 0;
        int err_flag = 0;
        if (cudaMemcpyToSymbol(g_dev_err_flag, &zero_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        /* Warmup 1 launch + fail-closed FP8 NaN scale check */
        k_fwht64<<<fwht_grid, 128>>>(d_x, d_xrot, (int)n_grp);
        k_gemv_d4_shift256_xrot<<<gemv_grid, 128>>>(d_w, d_xrot, d_y, (int)M, (int)n_grp);
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpyFromSymbol(&err_flag, g_dev_err_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        if (err_flag != 0) {
            rc = SV_ERR_NAN_SCALE;
            goto cleanup;
        }
        cudaEventRecord(ev0);
        for (int it = 0; it < iters; ++it) {
            k_fwht64<<<fwht_grid, 128>>>(d_x, d_xrot, (int)n_grp);
            k_gemv_d4_shift256_xrot<<<gemv_grid, 128>>>(d_w, d_xrot, d_y, (int)M, (int)n_grp);
        }
        cudaEventRecord(ev1);
        if (cudaEventSynchronize(ev1) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (out_kernel_ms != NULL) {
            *out_kernel_ms = (double)ms / (double)iters;
        }
    }

    if (cudaMemcpy(y_host, d_y, M * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }
    rc = SV_OK;

cleanup:
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    if (d_w) cudaFree(d_w);
    if (d_x) cudaFree(d_x);
    if (d_xrot) cudaFree(d_xrot);
    if (d_y) cudaFree(d_y);
    pthread_mutex_unlock(&g_cuda_err_mu);
    return rc;
}

extern "C" int sv_gemv_e8_h64_cuda(
    const uint8_t *w_packed_host, const float *x_host, float *y_host,
    size_t M, size_t K, int apply_h64, int iters, double *out_kernel_ms) {
    if (w_packed_host == NULL || x_host == NULL || y_host == NULL || M == 0 || K == 0 || iters <= 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t n_grp = K / 64U;
    if (!sv_fits_warp_rows(M) || !sv_fits_warp_rows(n_grp) || n_grp > ((size_t)INT_MAX / 8U)) {
        return SV_ERR_OVERFLOW;
    }
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }

    size_t w_bytes = M * n_grp * 33U;
    uint8_t *d_w = NULL;
    float *d_x = NULL, *d_xrot = NULL, *d_y = NULL;
    cudaEvent_t ev0 = NULL, ev1 = NULL;

    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&d_x, K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_xrot, K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y, M * sizeof(float)) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }
    if (cudaMemcpy(d_w, w_packed_host, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_x, x_host, K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }

    {
        int fwht_grid = (int)((n_grp + 3U) / 4U);
        int gemv_grid = (int)((M + 3U) / 4U);
        const float *x_use = apply_h64 ? d_xrot : d_x;
        int zero_flag = 0;
        int err_flag = 0;
        if (cudaMemcpyToSymbol(g_dev_err_flag, &zero_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        if (apply_h64) k_fwht64<<<fwht_grid, 128>>>(d_x, d_xrot, (int)n_grp);
        k_gemv_e8_xvec<<<gemv_grid, 128>>>(d_w, x_use, d_y, (int)M, (int)n_grp);
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpyFromSymbol(&err_flag, g_dev_err_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        if (err_flag != 0) {
            rc = SV_ERR_NAN_SCALE;
            goto cleanup;
        }
        cudaEventRecord(ev0);
        for (int it = 0; it < iters; ++it) {
            if (apply_h64) k_fwht64<<<fwht_grid, 128>>>(d_x, d_xrot, (int)n_grp);
            k_gemv_e8_xvec<<<gemv_grid, 128>>>(d_w, x_use, d_y, (int)M, (int)n_grp);
        }
        cudaEventRecord(ev1);
        if (cudaEventSynchronize(ev1) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (out_kernel_ms != NULL) {
            *out_kernel_ms = (double)ms / (double)iters;
        }
    }

    if (cudaMemcpy(y_host, d_y, M * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }
    rc = SV_OK;

cleanup:
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    if (d_w) cudaFree(d_w);
    if (d_x) cudaFree(d_x);
    if (d_xrot) cudaFree(d_xrot);
    if (d_y) cudaFree(d_y);
    pthread_mutex_unlock(&g_cuda_err_mu);
    return rc;
}

extern "C" int sv_gemv_e8_ple_gl128_cuda(
    const uint8_t *w_packed_host, const float *gl_mats_host, const float *x_host, float *y_host,
    size_t M, size_t K, int iters, double *out_kernel_ms) {
    if (w_packed_host == NULL || gl_mats_host == NULL || x_host == NULL || y_host == NULL ||
        M == 0 || K == 0 || iters <= 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 128U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t n_heads = K / 128U;
    size_t n_grp = K / 64U;
    if (!sv_fits_warp_rows(M) || !sv_fits_i32(n_heads) || n_grp > ((size_t)INT_MAX / 8U)) {
        return SV_ERR_OVERFLOW;
    }
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }

    size_t w_bytes = M * n_grp * 33U;
    size_t gl_bytes = n_heads * 128U * 128U * sizeof(float);
    uint8_t *d_w = NULL;
    float *d_gl = NULL, *d_x = NULL, *d_xgl = NULL, *d_y = NULL;
    cudaEvent_t ev0 = NULL, ev1 = NULL;

    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&d_gl, gl_bytes) != cudaSuccess ||
        cudaMalloc(&d_x, K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_xgl, K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y, M * sizeof(float)) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }
    if (cudaMemcpy(d_w, w_packed_host, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_gl, gl_mats_host, gl_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_x, x_host, K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }

    {
        int gemv_grid = (int)((M + 3U) / 4U);
        int zero_flag = 0;
        int err_flag = 0;
        if (cudaMemcpyToSymbol(g_dev_err_flag, &zero_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        k_gl128<<<(int)n_heads, 128>>>(d_gl, d_x, d_xgl);
        k_gemv_e8_xvec<<<gemv_grid, 128>>>(d_w, d_xgl, d_y, (int)M, (int)n_grp);
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpyFromSymbol(&err_flag, g_dev_err_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        if (err_flag != 0) {
            rc = SV_ERR_NAN_SCALE;
            goto cleanup;
        }
        cudaEventRecord(ev0);
        for (int it = 0; it < iters; ++it) {
            k_gl128<<<(int)n_heads, 128>>>(d_gl, d_x, d_xgl);
            k_gemv_e8_xvec<<<gemv_grid, 128>>>(d_w, d_xgl, d_y, (int)M, (int)n_grp);
        }
        cudaEventRecord(ev1);
        if (cudaEventSynchronize(ev1) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (out_kernel_ms != NULL) {
            *out_kernel_ms = (double)ms / (double)iters;
        }
    }

    if (cudaMemcpy(y_host, d_y, M * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }
    rc = SV_OK;

cleanup:
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    if (d_w) cudaFree(d_w);
    if (d_gl) cudaFree(d_gl);
    if (d_x) cudaFree(d_x);
    if (d_xgl) cudaFree(d_xgl);
    if (d_y) cudaFree(d_y);
    pthread_mutex_unlock(&g_cuda_err_mu);
    return rc;
}

extern "C" int sv_tiled_lm_head_cuda(
    const uint8_t *w_packed_host, uint32_t codec_id, const float *x_host,
    float *y_logits_host, size_t V, size_t K, size_t tile_rows,
    int32_t *out_argmax, float *out_max_logit, int iters, double *out_kernel_ms) {
    if (w_packed_host == NULL || x_host == NULL || V == 0 || K == 0 || tile_rows == 0 || iters <= 0) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (codec_id != SV_CODEC_E8_H64 && codec_id != SV_CODEC_E8_PLE_OFFLINE &&
        codec_id != SV_CODEC_D4_SHIFT256_H64) {
        return SV_ERR_INVALID_ARG;
    }
    size_t n_grp = K / 64U;
    if (!sv_fits_i32(V) || !sv_fits_warp_rows(tile_rows) || !sv_fits_warp_rows(n_grp) ||
        n_grp > ((size_t)INT_MAX / 8U)) {
        return SV_ERR_OVERFLOW;
    }
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }

    size_t bpg = (codec_id == SV_CODEC_D4_SHIFT256_H64) ? 17U : 33U;
    size_t row_bytes = n_grp * bpg;
    size_t w_bytes = V * row_bytes;

    uint8_t *d_w = NULL;
    float *d_x = NULL, *d_xrot = NULL, *d_tile_y = NULL;
    float *h_tile_y = (float *)malloc(tile_rows * sizeof(float));
    cudaEvent_t ev0 = NULL, ev1 = NULL;

    if (h_tile_y == NULL ||
        cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&d_x, K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_xrot, K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_tile_y, tile_rows * sizeof(float)) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }
    if (cudaMemcpy(d_w, w_packed_host, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_x, x_host, K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }

    {
        int fwht_grid = (int)((n_grp + 3U) / 4U);
        const float *x_use = (codec_id == SV_CODEC_E8_PLE_OFFLINE) ? d_x : d_xrot;
        int zero_flag = 0;
        int err_flag = 0;
        if (cudaMemcpyToSymbol(g_dev_err_flag, &zero_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }

        if (codec_id != SV_CODEC_E8_PLE_OFFLINE) {
            k_fwht64<<<fwht_grid, 128>>>(d_x, d_xrot, (int)n_grp);
        }
        cudaEventRecord(ev0);
        for (int it = 0; it < iters; ++it) {
            if (codec_id != SV_CODEC_E8_PLE_OFFLINE) {
                k_fwht64<<<fwht_grid, 128>>>(d_x, d_xrot, (int)n_grp);
            }
            for (size_t r0 = 0; r0 < V; r0 += tile_rows) {
                size_t rows = (V - r0 < tile_rows) ? (V - r0) : tile_rows;
                int gemv_grid = (int)((rows + 3U) / 4U);
                const uint8_t *tile_w = d_w + r0 * row_bytes;
                if (codec_id == SV_CODEC_D4_SHIFT256_H64) {
                    k_gemv_d4_shift256_xrot<<<gemv_grid, 128>>>(tile_w, x_use, d_tile_y, (int)rows, (int)n_grp);
                } else {
                    k_gemv_e8_xvec<<<gemv_grid, 128>>>(tile_w, x_use, d_tile_y, (int)rows, (int)n_grp);
                }
            }
        }
        cudaEventRecord(ev1);
        if (cudaEventSynchronize(ev1) != cudaSuccess ||
            cudaMemcpyFromSymbol(&err_flag, g_dev_err_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        if (err_flag != 0) {
            rc = SV_ERR_NAN_SCALE;
            goto cleanup;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (out_kernel_ms != NULL) {
            *out_kernel_ms = (double)ms / (double)iters;
        }

        /* One final exact tiled readout pass (tiny tile_rows*4 B scratch) */
        int32_t best_idx = 0;
        float best_val = -FLT_MAX;
        for (size_t r0 = 0; r0 < V; r0 += tile_rows) {
            size_t rows = (V - r0 < tile_rows) ? (V - r0) : tile_rows;
            int gemv_grid = (int)((rows + 3U) / 4U);
            const uint8_t *tile_w = d_w + r0 * row_bytes;
            if (codec_id == SV_CODEC_D4_SHIFT256_H64) {
                k_gemv_d4_shift256_xrot<<<gemv_grid, 128>>>(tile_w, x_use, d_tile_y, (int)rows, (int)n_grp);
            } else {
                k_gemv_e8_xvec<<<gemv_grid, 128>>>(tile_w, x_use, d_tile_y, (int)rows, (int)n_grp);
            }
            float *dst = (y_logits_host != NULL) ? (y_logits_host + r0) : h_tile_y;
            if (cudaMemcpy(dst, d_tile_y, rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                rc = SV_ERR_CUDA_RUNTIME;
                goto cleanup;
            }
            for (size_t i = 0; i < rows; ++i) {
                if (dst[i] > best_val) {
                    best_val = dst[i];
                    best_idx = (int32_t)(r0 + i);
                }
            }
        }
        if (out_argmax != NULL) *out_argmax = best_idx;
        if (out_max_logit != NULL) *out_max_logit = best_val;
    }
    rc = SV_OK;

cleanup:
    free(h_tile_y);
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    if (d_w) cudaFree(d_w);
    if (d_x) cudaFree(d_x);
    if (d_xrot) cudaFree(d_xrot);
    if (d_tile_y) cudaFree(d_tile_y);
    pthread_mutex_unlock(&g_cuda_err_mu);
    return rc;
}

typedef struct cu_blk_score_t {
    float   score;
    int32_t idx;
} cu_blk_score_t;

static int cu_cmp_desc(const void *a, const void *b) {
    const cu_blk_score_t *ba = (const cu_blk_score_t *)a;
    const cu_blk_score_t *bb = (const cu_blk_score_t *)b;
    if (ba->score > bb->score) return -1;
    if (ba->score < bb->score) return 1;
    return (ba->idx < bb->idx) ? -1 : ((ba->idx > bb->idx) ? 1 : 0);
}

static int cu_cmp_i32_asc(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
}

extern "C" int sv_packed_q5_sparse_attn_cuda(
    const float *q_host,
    const float *q_idx_host,
    const uint8_t *idx_k_blk4_host,
    const uint8_t *k_q_host,
    const uint8_t *k_sc_host,
    const uint8_t *v_q_host,
    const uint8_t *v_sc_host,
    float *out_host,
    int32_t *selected_blocks_host,
    size_t T,
    size_t n_q_heads,
    size_t n_kv_heads,
    size_t hd,
    size_t idx_hd,
    size_t top_k_blocks,
    int iters,
    double *out_kernel_ms) {
    if (q_host == NULL || q_idx_host == NULL || idx_k_blk4_host == NULL ||
        k_q_host == NULL || k_sc_host == NULL || v_q_host == NULL ||
        v_sc_host == NULL || out_host == NULL || iters <= 0) {
        return SV_ERR_INVALID_ARG;
    }
    if (T == 0 || (T % 4U) != 0U || n_q_heads == 0 || n_kv_heads == 0 ||
        (n_q_heads % n_kv_heads) != 0U || (hd % 16U) != 0U || (idx_hd % 64U) != 0U ||
        top_k_blocks == 0) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t n_blk = T / 4U;
    size_t k_sel = (top_k_blocks < n_blk) ? top_k_blocks : n_blk;
    size_t idx_ngrp = idx_hd / 64U;
    if (!sv_fits_warp_rows(n_blk) || !sv_fits_warp_rows(idx_ngrp) || !sv_fits_i32(n_q_heads) ||
        !sv_fits_i32(n_kv_heads) || !sv_fits_i32(hd) || !sv_fits_i32(k_sel)) {
        return SV_ERR_OVERFLOW;
    }
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }

    size_t idx_bytes = n_blk * idx_ngrp * 17U;
    size_t kv_q_bytes = T * n_kv_heads * (hd / 2U);
    size_t kv_sc_bytes = T * n_kv_heads * (hd / 16U);

    float *d_q = NULL, *d_qidx = NULL, *d_qidx_rot = NULL, *d_idx_scores = NULL, *d_out = NULL;
    uint8_t *d_idx_k = NULL, *d_kq = NULL, *d_ksc = NULL, *d_vq = NULL, *d_vsc = NULL;
    int32_t *d_sel = NULL;
    float *h_scores = (float *)malloc(n_blk * sizeof(float));
    cu_blk_score_t *ranked = (cu_blk_score_t *)malloc(n_blk * sizeof(cu_blk_score_t));
    int32_t *h_sel = (int32_t *)malloc(k_sel * sizeof(int32_t));
    cudaEvent_t ev0 = NULL, ev1 = NULL;

    if (h_scores == NULL || ranked == NULL || h_sel == NULL ||
        cudaMalloc(&d_q, n_q_heads * hd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_qidx, idx_hd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_qidx_rot, idx_hd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_idx_k, idx_bytes) != cudaSuccess ||
        cudaMalloc(&d_idx_scores, n_blk * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_kq, kv_q_bytes) != cudaSuccess ||
        cudaMalloc(&d_ksc, kv_sc_bytes) != cudaSuccess ||
        cudaMalloc(&d_vq, kv_q_bytes) != cudaSuccess ||
        cudaMalloc(&d_vsc, kv_sc_bytes) != cudaSuccess ||
        cudaMalloc(&d_sel, k_sel * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_out, n_q_heads * hd * sizeof(float)) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }

    if (cudaMemcpy(d_q, q_host, n_q_heads * hd * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_qidx, q_idx_host, idx_hd * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_idx_k, idx_k_blk4_host, idx_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_kq, k_q_host, kv_q_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_ksc, k_sc_host, kv_sc_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_vq, v_q_host, kv_q_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_vsc, v_sc_host, kv_sc_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }

    {
        int fwht_grid = (int)((idx_ngrp + 3U) / 4U);
        int idx_grid = (int)((n_blk + 3U) / 4U);
        int zero_flag = 0;
        int err_flag = 0;
        if (cudaMemcpyToSymbol(g_dev_err_flag, &zero_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        k_fwht64<<<fwht_grid, 128>>>(d_qidx, d_qidx_rot, (int)idx_ngrp);
        k_gemv_d4_shift256_xrot<<<idx_grid, 128>>>(d_idx_k, d_qidx_rot, d_idx_scores, (int)n_blk, (int)idx_ngrp);
        if (cudaMemcpy(h_scores, d_idx_scores, n_blk * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpyFromSymbol(&err_flag, g_dev_err_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        if (err_flag != 0) {
            rc = SV_ERR_NAN_SCALE;
            goto cleanup;
        }
        for (size_t b = 0; b < n_blk; ++b) {
            ranked[b].score = h_scores[b];
            ranked[b].idx = (int32_t)b;
        }
        qsort(ranked, n_blk, sizeof(cu_blk_score_t), cu_cmp_desc);
        for (size_t i = 0; i < k_sel; ++i) {
            h_sel[i] = ranked[i].idx;
        }
        qsort(h_sel, k_sel, sizeof(int32_t), cu_cmp_i32_asc);
        if (selected_blocks_host != NULL) {
            memcpy(selected_blocks_host, h_sel, k_sel * sizeof(int32_t));
        }
        if (cudaMemcpy(d_sel, h_sel, k_sel * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }

        size_t smem_bytes = 2U * hd * sizeof(float);
        int q_per_kv = (int)(n_q_heads / n_kv_heads);
        /* Warmup + fail-closed uE5M3 0xFF NaN scale check */
        if (cudaMemcpyToSymbol(g_dev_err_flag, &zero_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        k_nvfp4_sparse_gqa_attn<<<(int)n_q_heads, 128, smem_bytes>>>(
            d_q, d_kq, d_ksc, d_vq, d_vsc, d_sel, d_out, (int)n_kv_heads, q_per_kv, (int)hd, (int)k_sel);
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpyFromSymbol(&err_flag, g_dev_err_flag, sizeof(int)) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        if (err_flag != 0) {
            rc = SV_ERR_NAN_SCALE;
            goto cleanup;
        }

        cudaEventRecord(ev0);
        for (int it = 0; it < iters; ++it) {
            k_fwht64<<<fwht_grid, 128>>>(d_qidx, d_qidx_rot, (int)idx_ngrp);
            k_gemv_d4_shift256_xrot<<<idx_grid, 128>>>(d_idx_k, d_qidx_rot, d_idx_scores, (int)n_blk, (int)idx_ngrp);
            k_nvfp4_sparse_gqa_attn<<<(int)n_q_heads, 128, smem_bytes>>>(
                d_q, d_kq, d_ksc, d_vq, d_vsc, d_sel, d_out, (int)n_kv_heads, q_per_kv, (int)hd, (int)k_sel);
        }
        cudaEventRecord(ev1);
        if (cudaEventSynchronize(ev1) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (out_kernel_ms != NULL) {
            *out_kernel_ms = (double)ms / (double)iters;
        }
    }

    if (cudaMemcpy(out_host, d_out, n_q_heads * hd * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }
    rc = SV_OK;

cleanup:
    free(h_scores);
    free(ranked);
    free(h_sel);
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    if (d_q) cudaFree(d_q);
    if (d_qidx) cudaFree(d_qidx);
    if (d_qidx_rot) cudaFree(d_qidx_rot);
    if (d_idx_k) cudaFree(d_idx_k);
    if (d_idx_scores) cudaFree(d_idx_scores);
    if (d_kq) cudaFree(d_kq);
    if (d_ksc) cudaFree(d_ksc);
    if (d_vq) cudaFree(d_vq);
    if (d_vsc) cudaFree(d_vsc);
    if (d_sel) cudaFree(d_sel);
    if (d_out) cudaFree(d_out);
    pthread_mutex_unlock(&g_cuda_err_mu);
    return rc;
}

extern "C" int sv_cuda_soak_burst(size_t n_elems, int inner_iters, double *out_ms) {
    if (n_elems == 0 || inner_iters <= 0) {
        return SV_ERR_INVALID_ARG;
    }
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) return rc;

    float *d_buf = NULL;
    cudaEvent_t ev0 = NULL, ev1 = NULL;
    if (cudaMalloc(&d_buf, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMemset(d_buf, 0x3F, n_elems * sizeof(float)) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess) {
        rc = SV_ERR_CUDA_RUNTIME;
        goto cleanup;
    }
    {
        int grid = (int)((n_elems + 255U) / 256U);
        cudaEventRecord(ev0);
        k_soak_fma<<<grid, 256>>>(d_buf, (int)n_elems, inner_iters);
        cudaEventRecord(ev1);
        if (cudaEventSynchronize(ev1) != cudaSuccess) {
            rc = SV_ERR_CUDA_RUNTIME;
            goto cleanup;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (out_ms != NULL) {
            *out_ms = (double)ms;
        }
    }
    rc = SV_OK;

cleanup:
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    if (d_buf) cudaFree(d_buf);
    return rc;
}

/* ============================================================================
 * End-to-End .slqw v4 Zero-Copy Device-Pointer CUDA sm_86 Kernels
 * (All <= 48 registers, 0 register spills, LDL=0 / STL=0, stream-ordered)
 * ============================================================================ */

__global__
void k_gemv_d4_shift256_xrot_batched(
    const uint8_t * __restrict__ w_packed,
    const float * __restrict__ x_rot,
    float * __restrict__ y,
    int M, int n_grp) {
    __shared__ float4 s_d4[256];
    __shared__ float  s_fp8[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_d4[i] = c_d4_shift256[i];
        s_fp8[i] = c_fp8_lut[i];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    if (row >= M) return;

    const size_t K = (size_t)n_grp * 64U;
    const float *xb = x_rot + (size_t)b * K;
    const uint8_t *row_ptr = w_packed + (size_t)row * (size_t)n_grp * 17U;
    float acc = 0.0f;

    for (int g = lane; g < n_grp; g += 32) {
        const uint8_t *gp = row_ptr + (size_t)g * 17U;
        uint8_t sc_b = gp[0];
        if ((sc_b & 0x7FU) == 0x7FU) {
            atomicExch(&g_dev_err_flag, 1);
        }
        float sc = s_fp8[sc_b];
        const float4 *xg4 = reinterpret_cast<const float4 *>(xb + (size_t)g * 64U);
        float gsum = 0.0f;
        #pragma unroll 4
        for (int p = 0; p < 16; ++p) {
            float4 wv = s_d4[gp[1 + p]];
            float4 xv = xg4[p];
            gsum = fmaf(wv.x, xv.x, gsum);
            gsum = fmaf(wv.y, xv.y, gsum);
            gsum = fmaf(wv.z, xv.z, gsum);
            gsum = fmaf(wv.w, xv.w, gsum);
        }
        acc = fmaf(sc, gsum, acc);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    }
    if (lane == 0) {
        y[(size_t)b * (size_t)M + (size_t)row] = acc;
    }
}

__global__
void k_gemv_e8_xvec_batched(
    const uint8_t * __restrict__ w_packed,
    const float * __restrict__ x_vec,
    float * __restrict__ y,
    int M, int n_grp) {
    __shared__ float s_fp8[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_fp8[i] = c_fp8_lut[i];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    if (row >= M) return;

    const float *x_row = x_vec + (size_t)b * (size_t)n_grp * 64U;
    const uint8_t *row_ptr = w_packed + (size_t)row * (size_t)n_grp * 33U;
    int n_sub = n_grp * 8;
    float acc = 0.0f;

    for (int sb = lane; sb < n_sub; sb += 32) {
        int g = sb >> 3;
        int blk = sb & 7;
        const uint8_t *gp = row_ptr + (size_t)g * 33U;
        uint8_t sc_b = gp[0];
        if ((sc_b & 0x7FU) == 0x7FU) {
            atomicExch(&g_dev_err_flag, 1);
        }
        float sc = s_fp8[sc_b];
        const uint8_t *b4 = gp + 1 + blk * 4;

        int32_t k0 = (int32_t)(b4[0] & 15U);
        int32_t k1 = (int32_t)((b4[0] >> 4) & 15U);
        int32_t k2 = (int32_t)(b4[1] & 15U);
        int32_t k3 = (int32_t)((b4[1] >> 4) & 15U);
        int32_t k4 = (int32_t)(b4[2] & 15U);
        int32_t k5 = (int32_t)((b4[2] >> 4) & 15U);
        int32_t k6 = (int32_t)(b4[3] & 15U);
        int32_t k7 = (int32_t)((b4[3] >> 4) & 15U);

        int32_t m0 = 4 * k0 - 2 * k1 + k7;
        int32_t m1 = 2 * k1 - 2 * k2 + k7;
        int32_t m2 = 2 * k2 - 2 * k3 + k7;
        int32_t m3 = 2 * k3 - 2 * k4 + k7;
        int32_t m4 = 2 * k4 - 2 * k5 + k7;
        int32_t m5 = 2 * k5 - 2 * k6 + k7;
        int32_t m6 = 2 * k6 + k7;
        int32_t m7 = k7;

        int32_t u0 = m0 - 1;
        int32_t f10, f11, f12, f13, f14, f15, f16, f17;
        int32_t f20, f21, f22, f23, f24, f25, f26, f27;
        dev_decode_d8_exact(u0, m1, m2, m3, m4, m5, m6, m7,
                            f10, f11, f12, f13, f14, f15, f16, f17);
        dev_decode_d8_exact(u0 - 16, m1 - 16, m2 - 16, m3 - 16,
                            m4 - 16, m5 - 16, m6 - 16, m7 - 16,
                            f20, f21, f22, f23, f24, f25, f26, f27);

        int32_t sq1 = 0, sq2 = 0, lin1 = 0, lin2 = 0;
        #define ACC_ERR_B(UV, FA, FB, WT) do { \
            int32_t e1_ = (UV) - (FA) * 32; \
            int32_t e2_ = (UV) - ((FB) * 32 + 16); \
            sq1 += e1_ * e1_; sq2 += e2_ * e2_; \
            lin1 += e1_ * (WT); lin2 += e2_ * (WT); \
        } while (0)
        ACC_ERR_B(u0, f10, f20, 217);
        ACC_ERR_B(m1, f11, f21, 283);
        ACC_ERR_B(m2, f12, f22, 349);
        ACC_ERR_B(m3, f13, f23, 415);
        ACC_ERR_B(m4, f14, f24, 481);
        ACC_ERR_B(m5, f15, f25, 547);
        ACC_ERR_B(m6, f16, f26, 613);
        ACC_ERR_B(m7, f17, f27, 679);
        #undef ACC_ERR_B

        int use_c2 = (sq2 < sq1) || (sq2 == sq1 && lin2 > lin1);
        int32_t q0 = use_c2 ? (32 * f20 + 16) : (32 * f10);
        int32_t q1 = use_c2 ? (32 * f21 + 16) : (32 * f11);
        int32_t q2 = use_c2 ? (32 * f22 + 16) : (32 * f12);
        int32_t q3 = use_c2 ? (32 * f23 + 16) : (32 * f13);
        int32_t q4 = use_c2 ? (32 * f24 + 16) : (32 * f14);
        int32_t q5 = use_c2 ? (32 * f25 + 16) : (32 * f15);
        int32_t q6 = use_c2 ? (32 * f26 + 16) : (32 * f16);
        int32_t q7 = use_c2 ? (32 * f27 + 16) : (32 * f17);

        const float4 *xb = reinterpret_cast<const float4 *>(x_row + (size_t)sb * 8U);
        float4 x03 = xb[0];
        float4 x47 = xb[1];

        float sdot = 0.0f;
        sdot = fmaf(0.5f * (float)(m0 - q0) - c_e8_shift[0], x03.x, sdot);
        sdot = fmaf(0.5f * (float)(m1 - q1) - c_e8_shift[1], x03.y, sdot);
        sdot = fmaf(0.5f * (float)(m2 - q2) - c_e8_shift[2], x03.z, sdot);
        sdot = fmaf(0.5f * (float)(m3 - q3) - c_e8_shift[3], x03.w, sdot);
        sdot = fmaf(0.5f * (float)(m4 - q4) - c_e8_shift[4], x47.x, sdot);
        sdot = fmaf(0.5f * (float)(m5 - q5) - c_e8_shift[5], x47.y, sdot);
        sdot = fmaf(0.5f * (float)(m6 - q6) - c_e8_shift[6], x47.z, sdot);
        sdot = fmaf(0.5f * (float)(m7 - q7) - c_e8_shift[7], x47.w, sdot);
        acc = fmaf(sc, sdot, acc);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    }
    if (lane == 0) {
        y[(size_t)b * (size_t)M + (size_t)row] = acc;
    }
}

__global__
void k_gemv_mxfp8_g32_batched(
    const uint8_t * __restrict__ w_packed,
    const float * __restrict__ x,
    float * __restrict__ y,
    int M, int n_grp) {
    __shared__ float s_fp8[256];
    __shared__ float s_ue8m0[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_fp8[i] = c_fp8_lut[i];
        s_ue8m0[i] = c_ue8m0_lut[i];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    if (row >= M) return;

    const float *x_row = x + (size_t)b * (size_t)n_grp * 32U;
    const uint8_t *row_ptr = w_packed + (size_t)row * (size_t)n_grp * 33U;
    float acc = 0.0f;
    int nan_found = 0;

    for (int g = lane; g < n_grp; g += 32) {
        const uint8_t *gp = row_ptr + (size_t)g * 33U;
        uint8_t sc_b = gp[0];
        if (sc_b == 255U) {
            nan_found = 1;
            continue;
        }
        float sc = s_ue8m0[sc_b];
        const float4 *xg4 = reinterpret_cast<const float4 *>(x_row + (size_t)g * 32U);
        float gsum = 0.0f;
        #pragma unroll 4
        for (int p = 0; p < 8; ++p) {
            float4 xv = xg4[p];
            int o = 1 + p * 4;
            gsum = fmaf(s_fp8[gp[o + 0]], xv.x, gsum);
            gsum = fmaf(s_fp8[gp[o + 1]], xv.y, gsum);
            gsum = fmaf(s_fp8[gp[o + 2]], xv.z, gsum);
            gsum = fmaf(s_fp8[gp[o + 3]], xv.w, gsum);
        }
        acc = fmaf(sc, gsum, acc);
    }

    if (__ballot_sync(0xFFFFFFFFU, nan_found != 0) != 0U) {
        if (lane == 0) {
            atomicExch(&g_dev_err_flag, 1);
            y[(size_t)b * (size_t)M + (size_t)row] = NAN;
        }
        return;
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    }
    if (lane == 0) {
        y[(size_t)b * (size_t)M + (size_t)row] = acc;
    }
}

__global__
void k_rms_norm(
    const float * __restrict__ x,
    const float * __restrict__ weight,
    float * __restrict__ out,
    int dim, int group_size, float eps, float w_offset) {
    __shared__ float s_red[8];
    int n_grp = dim / group_size;
    int r = blockIdx.x / n_grp;
    int g = blockIdx.x % n_grp;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = blockDim.x >> 5;

    const size_t base = (size_t)r * (size_t)dim + (size_t)g * (size_t)group_size;
    const size_t w_base = (size_t)g * (size_t)group_size;
    float sq = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        float v = x[base + (size_t)i];
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFU, sq, off);
    }
    if (lane == 0) {
        s_red[wid] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            total += s_red[w];
        }
        s_red[0] = rsqrtf(total / (float)group_size + eps);
    }
    __syncthreads();

    float inv_rms = s_red[0];
    for (int i = tid; i < group_size; i += blockDim.x) {
        out[base + (size_t)i] = x[base + (size_t)i] * inv_rms * (w_offset + weight[w_base + (size_t)i]);
    }
}

__global__
void k_silu_mul(const float * __restrict__ gate, const float * __restrict__ up, float * __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    float g = gate[idx];
    out[idx] = (g / (1.0f + expf(-g))) * up[idx];
}

__global__
void k_silu_mul_chunked(const float * __restrict__ gate_up, float * __restrict__ out, int n_rows, int interm) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)n_rows * (size_t)interm;
    if (idx >= total) return;
    int r = (int)(idx / (size_t)interm);
    int i = (int)(idx % (size_t)interm);
    const float *gp = gate_up + (size_t)r * (size_t)(2 * interm);
    float g = gp[i];
    out[idx] = (g / (1.0f + expf(-g))) * gp[interm + i];
}

__global__
void k_rope_apply_bh(
    float * __restrict__ x,
    const float * __restrict__ cos_tab,
    const float * __restrict__ sin_tab,
    int B, int H, int S, int head_dim, int rot_dim) {
    int half = rot_dim >> 1;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)B * (size_t)H * (size_t)S * (size_t)half;
    if (idx >= total) return;

    int i = (int)(idx % (size_t)half);
    size_t tmp = idx / (size_t)half;
    int s = (int)(tmp % (size_t)S);
    tmp /= (size_t)S;
    int h = (int)(tmp % (size_t)H);
    int b = (int)(tmp / (size_t)H);

    float *v = x + (((size_t)b * (size_t)H + (size_t)h) * (size_t)S + (size_t)s) * (size_t)head_dim;
    const float *cs = cos_tab + ((size_t)b * (size_t)S + (size_t)s) * (size_t)rot_dim;
    const float *sn = sin_tab + ((size_t)b * (size_t)S + (size_t)s) * (size_t)rot_dim;

    float x0 = v[i];
    float x1 = v[i + half];
    v[i]        = fmaf(x0, cs[i],        -x1 * sn[i]);
    v[i + half] = fmaf(x1, cs[i + half],  x0 * sn[i + half]);
}

/* Fused single-token Gated DeltaNet recurrent step (1 block = 1 (b, v_head), coalesced state [dk, dv]) */
__global__
void k_gdn_recurrent_step(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    const float * __restrict__ g,
    const float * __restrict__ beta,
    float * __restrict__ state,
    float * __restrict__ out,
    int nk, int nv, int dk, int dv) {
    __shared__ float sq[256];
    __shared__ float sk[256];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];

    int bv = blockIdx.x;
    int b = bv / nv;
    int vh = bv % nv;
    int kh = vh / (nv / nk);
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    const float *qp = q + ((size_t)b * (size_t)nk + (size_t)kh) * (size_t)dk;
    const float *kp = k + ((size_t)b * (size_t)nk + (size_t)kh) * (size_t)dk;

    float q2 = 0.0f;
    float k2 = 0.0f;
    for (int i = tid; i < dk; i += blockDim.x) {
        float qv = qp[i];
        float kv = kp[i];
        sq[i] = qv;
        sk[i] = kv;
        q2 = fmaf(qv, qv, q2);
        k2 = fmaf(kv, kv, k2);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        q2 += __shfl_down_sync(0xFFFFFFFFU, q2, off);
        k2 += __shfl_down_sync(0xFFFFFFFFU, k2, off);
    }
    if (lane == 0) {
        s_red_q[wid] = q2;
        s_red_k[wid] = k2;
    }
    __syncthreads();
    if (tid == 0) {
        float tq = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3];
        float tk = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
        s_red_q[0] = rsqrtf(tq + 1e-6f) * rsqrtf((float)dk);
        s_red_k[0] = rsqrtf(tk + 1e-6f);
    }
    __syncthreads();

    float q_scale = s_red_q[0];
    float k_scale = s_red_k[0];
    for (int i = tid; i < dk; i += blockDim.x) {
        sq[i] *= q_scale;
        sk[i] *= k_scale;
    }
    __syncthreads();

    float dt = expf(g[(size_t)b * (size_t)nv + (size_t)vh]);
    float bt = beta[(size_t)b * (size_t)nv + (size_t)vh];
    const float *vp = v + ((size_t)b * (size_t)nv + (size_t)vh) * (size_t)dv;
    float *sp = state + ((size_t)b * (size_t)nv + (size_t)vh) * (size_t)dk * (size_t)dv;
    float *op = out + ((size_t)b * (size_t)nv + (size_t)vh) * (size_t)dv;

    for (int j = tid; j < dv; j += blockDim.x) {
        float kv_mem = 0.0f;
        for (int i = 0; i < dk; ++i) {
            kv_mem = fmaf(sp[(size_t)i * (size_t)dv + (size_t)j] * dt, sk[i], kv_mem);
        }
        float delta = (vp[j] - kv_mem) * bt;
        float o_acc = 0.0f;
        for (int i = 0; i < dk; ++i) {
            float ns = fmaf(sk[i], delta, sp[(size_t)i * (size_t)dv + (size_t)j] * dt);
            sp[(size_t)i * (size_t)dv + (size_t)j] = ns;
            o_acc = fmaf(ns, sq[i], o_acc);
        }
        op[j] = o_acc;
    }
}

/* By-value hot MoE routing batch (0 H2D memcpy, 0 atomicAdd, deterministic order) */
typedef struct sv_moe_hot_batch_t {
    int32_t slots[16];
    float   weights[16];
    int     n_hot;
} sv_moe_hot_batch_t;

__global__
void k_moe_hot_gate_up_d4(
    const uint8_t * __restrict__ hot_gu_base,
    size_t gu_bpe,
    sv_moe_hot_batch_t batch,
    const float * __restrict__ x_rot,
    float * __restrict__ scratch_gu,
    int M_gu, int n_grp) {
    __shared__ float4 s_d4[256];
    __shared__ float  s_fp8[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_d4[i] = c_d4_shift256[i];
        s_fp8[i] = c_fp8_lut[i];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int ei = blockIdx.y;
    if (row >= M_gu || ei >= batch.n_hot) return;

    int slot = batch.slots[ei];
    const uint8_t *row_ptr = hot_gu_base + (size_t)slot * gu_bpe + (size_t)row * (size_t)n_grp * 17U;
    float acc = 0.0f;

    for (int g = lane; g < n_grp; g += 32) {
        const uint8_t *gp = row_ptr + (size_t)g * 17U;
        uint8_t sc_b = gp[0];
        if ((sc_b & 0x7FU) == 0x7FU) {
            atomicExch(&g_dev_err_flag, 1);
        }
        float sc = s_fp8[sc_b];
        const float4 *xg4 = reinterpret_cast<const float4 *>(x_rot + (size_t)g * 64U);
        float gsum = 0.0f;
        #pragma unroll 4
        for (int p = 0; p < 16; ++p) {
            float4 wv = s_d4[gp[1 + p]];
            float4 xv = xg4[p];
            gsum = fmaf(wv.x, xv.x, gsum);
            gsum = fmaf(wv.y, xv.y, gsum);
            gsum = fmaf(wv.z, xv.z, gsum);
            gsum = fmaf(wv.w, xv.w, gsum);
        }
        acc = fmaf(sc, gsum, acc);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    }
    if (lane == 0) {
        scratch_gu[(size_t)ei * (size_t)M_gu + (size_t)row] = acc;
    }
}

__global__
void k_moe_hot_down_accum_d4(
    const uint8_t * __restrict__ hot_dn_base,
    size_t dn_bpe,
    sv_moe_hot_batch_t batch,
    const float * __restrict__ scratch_hrot,
    float * __restrict__ out,
    int hdim, int n_grp_in) {
    __shared__ float4 s_d4[256];
    __shared__ float  s_fp8[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_d4[i] = c_d4_shift256[i];
        s_fp8[i] = c_fp8_lut[i];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= hdim) return;

    const size_t interm = (size_t)n_grp_in * 64U;
    const size_t row_off = (size_t)row * (size_t)n_grp_in * 17U;
    float total = 0.0f;

    for (int ei = 0; ei < batch.n_hot; ++ei) {
        int slot = batch.slots[ei];
        const uint8_t *row_ptr = hot_dn_base + (size_t)slot * dn_bpe + row_off;
        const float *hr = scratch_hrot + (size_t)ei * interm;
        float acc = 0.0f;
        for (int g = lane; g < n_grp_in; g += 32) {
            const uint8_t *gp = row_ptr + (size_t)g * 17U;
            uint8_t sc_b = gp[0];
            if ((sc_b & 0x7FU) == 0x7FU) {
                atomicExch(&g_dev_err_flag, 1);
            }
            float sc = s_fp8[sc_b];
            const float4 *xg4 = reinterpret_cast<const float4 *>(hr + (size_t)g * 64U);
            float gsum = 0.0f;
            #pragma unroll 4
            for (int p = 0; p < 16; ++p) {
                float4 wv = s_d4[gp[1 + p]];
                float4 xv = xg4[p];
                gsum = fmaf(wv.x, xv.x, gsum);
                gsum = fmaf(wv.y, xv.y, gsum);
                gsum = fmaf(wv.z, xv.z, gsum);
                gsum = fmaf(wv.w, xv.w, gsum);
            }
            acc = fmaf(sc, gsum, acc);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
        }
        if (lane == 0) {
            total = fmaf(batch.weights[ei], acc, total);
        }
    }
    if (lane == 0) {
        out[row] = total;
    }
}

/* Zero-LDL/STL half-warp (16 lanes/block) NVFP4 KV packer (clamps scale to finite [0..254]) */
__global__
void k_nvfp4_pack_dev(
    const float * __restrict__ x,
    uint8_t * __restrict__ q_u8,
    uint8_t * __restrict__ sc_u8,
    int total_blks) {
    __shared__ float s_ue5m3[255];
    __shared__ float s_e2m1[8];
    for (int i = threadIdx.x; i < 255; i += blockDim.x) {
        s_ue5m3[i] = c_u_e5m3_lut[i];
    }
    if (threadIdx.x < 8) {
        s_e2m1[threadIdx.x] = c_e2m1_pos[threadIdx.x];
    }
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_blk0 = (blockIdx.x * blockDim.x + (threadIdx.x & ~31)) >> 4;
    if (warp_blk0 >= total_blks) return;

    int blk = tid >> 4;
    int sub = tid & 15;
    int active = (blk < total_blks);
    const unsigned int half_mask = (threadIdx.x & 16) ? 0xFFFF0000U : 0x0000FFFFU;

    float val = active ? x[(size_t)blk * 16U + (size_t)sub] : 0.0f;
    int bad_in = active && !isfinite(val);
    if (__ballot_sync(half_mask, bad_in) != 0U) {
        if (active && sub == 0) {
            atomicExch(&g_dev_err_flag, 1);
            sc_u8[blk] = 255U;
        }
        return;
    }
    float aval = fabsf(val);
    float amax = aval;
    #pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
        float other = __shfl_xor_sync(half_mask, amax, mask, 16);
        if (other > amax) amax = other;
    }

    float max_sc = s_ue5m3[254];
    float target = amax / 6.0f;
    if (target > max_sc) target = max_sc;
    if (target < 0.0f) target = 0.0f;

    int lo = 0, hi = 254;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (s_ue5m3[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    int idx_hi = lo;
    int idx_lo = (idx_hi > 0) ? (idx_hi - 1) : 0;
    int sc_code = ((s_ue5m3[idx_hi] - target) < (target - s_ue5m3[idx_lo])) ? idx_hi : idx_lo;
    if (amax > 0.0f && sc_code == 0) sc_code = 1;

    float sc_val = s_ue5m3[sc_code];
    if (sc_val < 1e-12f) sc_val = 1e-12f;
    float au = fabsf(val / sc_val);
    if (au > 6.0f) au = 6.0f;

    int best_m = 0;
    float best_d = fabsf(au - s_e2m1[0]);
    #pragma unroll
    for (int m = 1; m < 8; ++m) {
        float d = fabsf(au - s_e2m1[m]);
        if (d < best_d) {
            best_d = d;
            best_m = m;
        }
    }
    uint32_t nib = (uint32_t)best_m | ((val < 0.0f && best_m > 0) ? 8U : 0U);
    uint32_t odd_nib = __shfl_down_sync(half_mask, nib, 1, 16);

    if (active && (sub & 1) == 0) {
        q_u8[(size_t)blk * 8U + (size_t)(sub >> 1)] = (uint8_t)(nib | (odd_nib << 4));
    }
    if (active && sub == 0) {
        sc_u8[blk] = (uint8_t)sc_code;
    }
}

/* Fused dense + sparse+tail packed_q5 NVFP4 GQA single-token decode (0 LDL/STL) */
__global__
void k_nvfp4_gqa_decode_dev(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_q,
    const uint8_t * __restrict__ k_sc,
    const uint8_t * __restrict__ v_q,
    const uint8_t * __restrict__ v_sc,
    const int32_t * __restrict__ sel_blocks,
    float * __restrict__ out,
    int n_kv_heads,
    int q_per_kv,
    int hd,
    int k_sel,
    int tail_start,
    int tail_len) {
    extern __shared__ float smem[];
    float *sq = smem;
    float *sout = smem + hd;
    __shared__ float s_ue5m3[256];
    __shared__ float s_e2m1[16];
    __shared__ float s_red[4];
    __shared__ float s_logit;

    int qh = blockIdx.x;
    int kvh = qh / q_per_kv;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    for (int i = tid; i < 256; i += blockDim.x) {
        s_ue5m3[i] = c_u_e5m3_lut[i];
    }
    if (tid < 16) {
        s_e2m1[tid] = c_e2m1_signed[tid];
    }
    for (int d = tid; d < hd; d += blockDim.x) {
        sq[d] = q[(size_t)qh * (size_t)hd + (size_t)d];
        sout[d] = 0.0f;
    }
    __syncthreads();

    float inv_sqrt_hd = rsqrtf((float)hd);
    float running_max = -FLT_MAX;
    float running_sum = 0.0f;
    int hd2 = hd >> 1;
    int n_sc = hd >> 4;
    size_t tok_stride_q = (size_t)n_kv_heads * (size_t)hd2;
    size_t tok_stride_sc = (size_t)n_kv_heads * (size_t)n_sc;

    int n_blk_tok = k_sel * 4;
    int total_tok = n_blk_tok + tail_len;
    for (int step = 0; step < total_tok; ++step) {
        int t;
        if (step < n_blk_tok) {
            t = (sel_blocks != NULL) ? (sel_blocks[step >> 2] * 4 + (step & 3)) : step;
        } else {
            t = tail_start + (step - n_blk_tok);
        }
        const uint8_t *kq_t = k_q + (size_t)t * tok_stride_q + (size_t)kvh * (size_t)hd2;
        const uint8_t *ksc_t = k_sc + (size_t)t * tok_stride_sc + (size_t)kvh * (size_t)n_sc;
        const uint8_t *vq_t = v_q + (size_t)t * tok_stride_q + (size_t)kvh * (size_t)hd2;
        const uint8_t *vsc_t = v_sc + (size_t)t * tok_stride_sc + (size_t)kvh * (size_t)n_sc;

        float p_dot = 0.0f;
        for (int j = tid; j < hd2; j += blockDim.x) {
            uint8_t ksc_b = ksc_t[j >> 3];
            if (ksc_b == 255U) {
                atomicExch(&g_dev_err_flag, 1);
            }
            float sc = s_ue5m3[ksc_b];
            uint8_t bv = kq_t[j];
            float k0 = s_e2m1[bv & 0x0FU] * sc;
            float k1 = s_e2m1[(bv >> 4) & 0x0FU] * sc;
            p_dot = fmaf(sq[2 * j], k0, p_dot);
            p_dot = fmaf(sq[2 * j + 1], k1, p_dot);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            p_dot += __shfl_down_sync(0xFFFFFFFFU, p_dot, off);
        }
        if (lane == 0) {
            s_red[wid] = p_dot;
        }
        __syncthreads();
        if (tid == 0) {
            s_logit = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * inv_sqrt_hd;
        }
        __syncthreads();

        float logit = s_logit;
        float new_max = (logit > running_max) ? logit : running_max;
        float exp_old = (running_sum > 0.0f) ? expf(running_max - new_max) : 0.0f;
        float exp_cur = expf(logit - new_max);
        running_sum = running_sum * exp_old + exp_cur;
        running_max = new_max;

        for (int j = tid; j < hd2; j += blockDim.x) {
            uint8_t vsc_b = vsc_t[j >> 3];
            if (vsc_b == 255U) {
                atomicExch(&g_dev_err_flag, 1);
            }
            float sc_w = exp_cur * s_ue5m3[vsc_b];
            uint8_t bv = vq_t[j];
            sout[2 * j]     = fmaf(sc_w, s_e2m1[bv & 0x0FU], sout[2 * j] * exp_old);
            sout[2 * j + 1] = fmaf(sc_w, s_e2m1[(bv >> 4) & 0x0FU], sout[2 * j + 1] * exp_old);
        }
        __syncthreads();
    }

    float inv_den = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    for (int d = tid; d < hd; d += blockDim.x) {
        out[(size_t)qh * (size_t)hd + (size_t)d] = sout[d] * inv_den;
    }
}

extern "C" int sv_cuda_memcpy_h2d_from_mmap(
    const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length,
    uint64_t dst_devptr, int drop_page_cache) {
    if (m == NULL || dst_devptr == 0ULL) {
        return SV_ERR_INVALID_ARG;
    }
    if (length == 0ULL) {
        return SV_OK;
    }
    const uint8_t *src = sv_slqw_slice_ptr(m, offset, length);
    if (src == NULL) {
        return SV_ERR_BAD_BOUNDS;
    }
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) return rc;

    const uint64_t chunk_sz = 16ULL * 1024ULL * 1024ULL;
    uint8_t *dst = reinterpret_cast<uint8_t *>((uintptr_t)dst_devptr);
    uint64_t done = 0ULL;
    while (done < length) {
        uint64_t step = (length - done < chunk_sz) ? (length - done) : chunk_sz;
        if (cudaMemcpy(dst + done, src + done, (size_t)step, cudaMemcpyHostToDevice) != cudaSuccess) {
            return SV_ERR_CUDA_RUNTIME;
        }
        if (drop_page_cache) {
            (void)sv_slqw_drop_page_cache(m, offset + done, step);
        }
        done += step;
    }
    return SV_OK;
}

extern "C" int sv_cuda_fwht64_devptr(
    uint64_t x_in_dp, uint64_t x_out_dp, size_t n_blocks, uint64_t stream_ptr) {
    if (x_in_dp == 0ULL || x_out_dp == 0ULL || n_blocks == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if (!sv_fits_warp_rows(n_blocks)) {
        return SV_ERR_OVERFLOW;
    }
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) return rc;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    int grid = (int)((n_blocks + 3U) / 4U);
    k_fwht64<<<grid, 128, 0, st>>>(
        reinterpret_cast<const float *>((uintptr_t)x_in_dp),
        reinterpret_cast<float *>((uintptr_t)x_out_dp),
        (int)n_blocks);
    return (cudaGetLastError() == cudaSuccess) ? SV_OK : SV_ERR_CUDA_RUNTIME;
}

extern "C" int sv_cuda_gemm_e8_on_xrot_devptr(
    uint64_t w_packed_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    if (w_packed_dp == 0ULL || x_rot_dp == 0ULL || y_dp == 0ULL || B == 0U || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t n_grp = K / 64U;
    if (!sv_fits_grid_y(B) || !sv_fits_warp_rows(M) || n_grp > ((size_t)INT_MAX / 8U)) {
        return SV_ERR_OVERFLOW;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    dim3 grid((unsigned int)((M + 3U) / 4U), (unsigned int)B);

    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }
    int zero_flag = 0;
    int err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(
        g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        k_gemv_e8_xvec_batched<<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint8_t *>((uintptr_t)w_packed_dp),
            reinterpret_cast<const float *>((uintptr_t)x_rot_dp),
            reinterpret_cast<float *>((uintptr_t)y_dp),
            (int)M, (int)n_grp);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        cerr = cudaMemcpyFromSymbolAsync(
            &err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    }
    if (cerr == cudaSuccess) {
        cerr = cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) {
        return SV_ERR_CUDA_RUNTIME;
    }
    return (err_flag != 0) ? SV_ERR_NAN_SCALE : SV_OK;
}

extern "C" int sv_cuda_linear_e8_h64_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, int apply_h64, uint64_t stream_ptr) {
    if (w_packed_dp == 0ULL || x_dp == 0ULL || y_dp == 0ULL || B == 0U || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (apply_h64 && x_rot_dp == 0ULL) {
        return SV_ERR_INVALID_ARG;
    }
    size_t n_grp = K / 64U;
    if (!sv_fits_grid_y(B) || !sv_fits_warp_rows(M) || n_grp > ((size_t)INT_MAX / 8U) ||
        !sv_mul_fits_i32(B, n_grp) || (apply_h64 && !sv_fits_warp_rows(B * n_grp))) {
        return SV_ERR_OVERFLOW;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    uint64_t use_dp = x_dp;

    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }
    int zero_flag = 0;
    int err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(
        g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess && apply_h64) {
        int fwht_grid = (int)((B * n_grp + 3U) / 4U);
        k_fwht64<<<fwht_grid, 128, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<float *>((uintptr_t)x_rot_dp),
            (int)(B * n_grp));
        use_dp = x_rot_dp;
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        dim3 grid((unsigned int)((M + 3U) / 4U), (unsigned int)B);
        k_gemv_e8_xvec_batched<<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint8_t *>((uintptr_t)w_packed_dp),
            reinterpret_cast<const float *>((uintptr_t)use_dp),
            reinterpret_cast<float *>((uintptr_t)y_dp),
            (int)M, (int)n_grp);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        cerr = cudaMemcpyFromSymbolAsync(
            &err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    }
    if (cerr == cudaSuccess) {
        cerr = cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) {
        return SV_ERR_CUDA_RUNTIME;
    }
    return (err_flag != 0) ? SV_ERR_NAN_SCALE : SV_OK;
}

extern "C" int sv_cuda_linear_d4_shift256_h64_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    if (w_packed_dp == 0ULL || x_dp == 0ULL || x_rot_dp == 0ULL || y_dp == 0ULL ||
        B == 0U || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t n_grp = K / 64U;
    if (!sv_fits_grid_y(B) || !sv_fits_warp_rows(M) || !sv_fits_i32(n_grp) ||
        !sv_mul_fits_i32(B, n_grp) || !sv_fits_warp_rows(B * n_grp)) {
        return SV_ERR_OVERFLOW;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    int fwht_grid = (int)((B * n_grp + 3U) / 4U);
    dim3 grid((unsigned int)((M + 3U) / 4U), (unsigned int)B);

    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }
    int zero_flag = 0;
    int err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(
        g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        k_fwht64<<<fwht_grid, 128, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<float *>((uintptr_t)x_rot_dp),
            (int)(B * n_grp));
        k_gemv_d4_shift256_xrot_batched<<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint8_t *>((uintptr_t)w_packed_dp),
            reinterpret_cast<const float *>((uintptr_t)x_rot_dp),
            reinterpret_cast<float *>((uintptr_t)y_dp),
            (int)M, (int)n_grp);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        cerr = cudaMemcpyFromSymbolAsync(
            &err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    }
    if (cerr == cudaSuccess) {
        cerr = cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) {
        return SV_ERR_CUDA_RUNTIME;
    }
    return (err_flag != 0) ? SV_ERR_NAN_SCALE : SV_OK;
}

extern "C" int sv_cuda_linear_mxfp8_g32_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    if (w_packed_dp == 0ULL || x_dp == 0ULL || y_dp == 0ULL || B == 0U || M == 0U || K == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 32U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t n_grp = K / 32U;
    if (!sv_fits_grid_y(B) || !sv_fits_warp_rows(M) || !sv_fits_i32(n_grp)) {
        return SV_ERR_OVERFLOW;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    dim3 grid((unsigned int)((M + 3U) / 4U), (unsigned int)B);

    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }
    int zero_flag = 0;
    int nan_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(
        g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        k_gemv_mxfp8_g32_batched<<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint8_t *>((uintptr_t)w_packed_dp),
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<float *>((uintptr_t)y_dp),
            (int)M, (int)n_grp);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        cerr = cudaMemcpyFromSymbolAsync(
            &nan_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    }
    if (cerr == cudaSuccess) {
        cerr = cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) {
        return SV_ERR_CUDA_RUNTIME;
    }
    return (nan_flag != 0) ? SV_ERR_NAN_SCALE : SV_OK;
}

extern "C" int sv_cuda_tiled_lm_head_devptr(
    uint64_t w_packed_dp, uint32_t codec_id, uint64_t x_dp, uint64_t x_rot_dp,
    uint64_t y_logits_dp, size_t V, size_t K, size_t tile_rows, uint64_t stream_ptr) {
    if (w_packed_dp == 0ULL || x_dp == 0ULL || y_logits_dp == 0ULL ||
        V == 0U || K == 0U || tile_rows == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((K % 64U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (codec_id != SV_CODEC_E8_H64 && codec_id != SV_CODEC_E8_PLE_OFFLINE &&
        codec_id != SV_CODEC_D4_SHIFT256_H64) {
        return SV_ERR_INVALID_ARG;
    }
    if (codec_id != SV_CODEC_E8_PLE_OFFLINE && x_rot_dp == 0ULL) {
        return SV_ERR_INVALID_ARG;
    }
    size_t n_grp = K / 64U;
    if (!sv_fits_i32(V) || !sv_fits_warp_rows(tile_rows) || !sv_fits_warp_rows(n_grp) ||
        n_grp > ((size_t)INT_MAX / 8U)) {
        return SV_ERR_OVERFLOW;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    size_t bpg = (codec_id == SV_CODEC_D4_SHIFT256_H64) ? 17U : 33U;
    size_t row_bytes = n_grp * bpg;
    const uint8_t *d_w = reinterpret_cast<const uint8_t *>((uintptr_t)w_packed_dp);
    const float *d_x = reinterpret_cast<const float *>((uintptr_t)x_dp);
    float *d_xrot = reinterpret_cast<float *>((uintptr_t)x_rot_dp);
    float *d_y = reinterpret_cast<float *>((uintptr_t)y_logits_dp);

    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }
    int zero_flag = 0;
    int err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(
        g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    const float *x_use = d_x;
    if (cerr == cudaSuccess && codec_id != SV_CODEC_E8_PLE_OFFLINE) {
        int fwht_grid = (int)((n_grp + 3U) / 4U);
        k_fwht64<<<fwht_grid, 128, 0, st>>>(d_x, d_xrot, (int)n_grp);
        x_use = d_xrot;
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        for (size_t r0 = 0; r0 < V; r0 += tile_rows) {
            size_t rows = (V - r0 < tile_rows) ? (V - r0) : tile_rows;
            dim3 grid((unsigned int)((rows + 3U) / 4U), 1U);
            const uint8_t *tile_w = d_w + r0 * row_bytes;
            if (codec_id == SV_CODEC_D4_SHIFT256_H64) {
                k_gemv_d4_shift256_xrot_batched<<<grid, 128, 0, st>>>(tile_w, x_use, d_y + r0, (int)rows, (int)n_grp);
            } else {
                k_gemv_e8_xvec_batched<<<grid, 128, 0, st>>>(tile_w, x_use, d_y + r0, (int)rows, (int)n_grp);
            }
        }
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        cerr = cudaMemcpyFromSymbolAsync(
            &err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    }
    if (cerr == cudaSuccess) {
        cerr = cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) {
        return SV_ERR_CUDA_RUNTIME;
    }
    return (err_flag != 0) ? SV_ERR_NAN_SCALE : SV_OK;
}

extern "C" int sv_cuda_rms_norm_devptr(
    uint64_t x_dp, uint64_t weight_dp, uint64_t out_dp,
    size_t n_rows, size_t dim, size_t group_size, float eps, int add_one, uint64_t stream_ptr) {
    if (x_dp == 0ULL || weight_dp == 0ULL || out_dp == 0ULL ||
        n_rows == 0U || dim == 0U || group_size == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((dim % group_size) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t grps = dim / group_size;
    if (!sv_fits_i32(dim) || !sv_fits_i32(group_size) || !sv_mul_fits_i32(n_rows, grps)) {
        return SV_ERR_OVERFLOW;
    }
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) return rc;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    size_t n_blocks = n_rows * grps;
    int threads = (group_size >= 256U) ? 256 : 128;
    k_rms_norm<<<(int)n_blocks, threads, 0, st>>>(
        reinterpret_cast<const float *>((uintptr_t)x_dp),
        reinterpret_cast<const float *>((uintptr_t)weight_dp),
        reinterpret_cast<float *>((uintptr_t)out_dp),
        (int)dim, (int)group_size, eps, add_one ? 1.0f : 0.0f);
    return (cudaGetLastError() == cudaSuccess) ? SV_OK : SV_ERR_CUDA_RUNTIME;
}

extern "C" int sv_cuda_silu_mul_devptr(
    uint64_t gate_dp, uint64_t up_dp, uint64_t out_dp, size_t n, uint64_t stream_ptr) {
    if (gate_dp == 0ULL || up_dp == 0ULL || out_dp == 0ULL || n == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if (n > (size_t)INT_MAX * 256U) {
        return SV_ERR_OVERFLOW;
    }
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) return rc;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    int grid = (int)((n + 255U) / 256U);
    k_silu_mul<<<grid, 256, 0, st>>>(
        reinterpret_cast<const float *>((uintptr_t)gate_dp),
        reinterpret_cast<const float *>((uintptr_t)up_dp),
        reinterpret_cast<float *>((uintptr_t)out_dp), n);
    return (cudaGetLastError() == cudaSuccess) ? SV_OK : SV_ERR_CUDA_RUNTIME;
}

extern "C" int sv_cuda_silu_mul_chunked_devptr(
    uint64_t gate_up_dp, uint64_t out_dp, size_t n_rows, size_t interm, uint64_t stream_ptr) {
    if (gate_up_dp == 0ULL || out_dp == 0ULL || n_rows == 0U || interm == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if (!sv_fits_i32(n_rows) || !sv_fits_i32(interm) || !sv_mul_fits_i32(n_rows, interm)) {
        return SV_ERR_OVERFLOW;
    }
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) return rc;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    int grid = (int)((n_rows * interm + 255U) / 256U);
    k_silu_mul_chunked<<<grid, 256, 0, st>>>(
        reinterpret_cast<const float *>((uintptr_t)gate_up_dp),
        reinterpret_cast<float *>((uintptr_t)out_dp),
        (int)n_rows, (int)interm);
    return (cudaGetLastError() == cudaSuccess) ? SV_OK : SV_ERR_CUDA_RUNTIME;
}

extern "C" int sv_cuda_rope_apply_bh_devptr(
    uint64_t x_dp, uint64_t cos_dp, uint64_t sin_dp,
    size_t B, size_t H, size_t S, size_t head_dim, size_t rot_dim, uint64_t stream_ptr) {
    if (x_dp == 0ULL || B == 0U || H == 0U || S == 0U || head_dim == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if (rot_dim == 0U) {
        return SV_OK; /* Adapter A3 NoPE mode (rot_dim=0): explicit zero-op */
    }
    if (cos_dp == 0ULL || sin_dp == 0ULL) {
        return SV_ERR_INVALID_ARG;
    }
    if ((rot_dim & 1U) != 0U || rot_dim > head_dim) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t half_rot = rot_dim / 2U;
    if (!sv_fits_i32(B) || !sv_fits_i32(H) || !sv_fits_i32(S) ||
        !sv_fits_i32(head_dim) || !sv_fits_i32(rot_dim) ||
        !sv_mul_fits_i32(B, H) || !sv_mul_fits_i32(B * H, S) || !sv_mul_fits_i32(B * H * S, half_rot)) {
        return SV_ERR_OVERFLOW;
    }
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) return rc;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    size_t total = B * H * S * half_rot;
    int grid = (int)((total + 255U) / 256U);
    k_rope_apply_bh<<<grid, 256, 0, st>>>(
        reinterpret_cast<float *>((uintptr_t)x_dp),
        reinterpret_cast<const float *>((uintptr_t)cos_dp),
        reinterpret_cast<const float *>((uintptr_t)sin_dp),
        (int)B, (int)H, (int)S, (int)head_dim, (int)rot_dim);
    return (cudaGetLastError() == cudaSuccess) ? SV_OK : SV_ERR_CUDA_RUNTIME;
}

extern "C" int sv_cuda_gdn_recurrent_step_devptr(
    uint64_t q_dp, uint64_t k_dp, uint64_t v_dp, uint64_t g_dp, uint64_t beta_dp,
    uint64_t state_dp, uint64_t out_dp,
    size_t B, size_t nk, size_t nv, size_t dk, size_t dv, uint64_t stream_ptr) {
    if (q_dp == 0ULL || k_dp == 0ULL || v_dp == 0ULL || g_dp == 0ULL || beta_dp == 0ULL ||
        state_dp == 0ULL || out_dp == 0ULL || B == 0U || nk == 0U || nv == 0U || dk == 0U || dv == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((nv % nk) != 0U || dk > 256U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (!sv_fits_i32(nk) || !sv_fits_i32(nv) || !sv_fits_i32(dk) || !sv_fits_i32(dv) ||
        !sv_mul_fits_i32(B, nv)) {
        return SV_ERR_OVERFLOW;
    }
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) return rc;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    k_gdn_recurrent_step<<<(int)(B * nv), 128, 0, st>>>(
        reinterpret_cast<const float *>((uintptr_t)q_dp),
        reinterpret_cast<const float *>((uintptr_t)k_dp),
        reinterpret_cast<const float *>((uintptr_t)v_dp),
        reinterpret_cast<const float *>((uintptr_t)g_dp),
        reinterpret_cast<const float *>((uintptr_t)beta_dp),
        reinterpret_cast<float *>((uintptr_t)state_dp),
        reinterpret_cast<float *>((uintptr_t)out_dp),
        (int)nk, (int)nv, (int)dk, (int)dv);
    return (cudaGetLastError() == cudaSuccess) ? SV_OK : SV_ERR_CUDA_RUNTIME;
}

extern "C" int sv_cuda_moe_hot_dispatch_d4_devptr(
    uint64_t hot_gu_dp, uint64_t hot_dn_dp,
    uint64_t gu_bpe, uint64_t dn_bpe,
    const int32_t *hot_slots, const float *hot_weights, size_t n_hot, size_t n_hot_slots,
    uint64_t x_rot_dp, uint64_t scratch_gu_dp, uint64_t scratch_h_dp, uint64_t scratch_hrot_dp,
    uint64_t out_dp, size_t hdim, size_t interm, uint64_t stream_ptr) {
    if (hot_gu_dp == 0ULL || hot_dn_dp == 0ULL || x_rot_dp == 0ULL ||
        scratch_gu_dp == 0ULL || scratch_h_dp == 0ULL || scratch_hrot_dp == 0ULL ||
        out_dp == 0ULL || hdim == 0U || interm == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((hdim % 64U) != 0U || (interm % 64U) != 0U || n_hot > 16U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (!sv_fits_warp_rows(hdim) || !sv_mul_fits_i32(2U, interm) ||
        !sv_fits_warp_rows(2U * interm) || !sv_mul_fits_i32(n_hot, interm) ||
        !sv_fits_warp_rows(n_hot * (interm / 64U))) {
        return SV_ERR_OVERFLOW;
    }
    const uint64_t gu_row_bytes = (uint64_t)(hdim / 64U) * 17ULL;
    const uint64_t dn_row_bytes = (uint64_t)(interm / 64U) * 17ULL;
    const uint64_t req_gu_bpe = (uint64_t)(2U * interm) * gu_row_bytes;
    const uint64_t req_dn_bpe = (uint64_t)hdim * dn_row_bytes;
    if (gu_bpe < req_gu_bpe || dn_bpe < req_dn_bpe) {
        return SV_ERR_BAD_BOUNDS;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    if (n_hot == 0U) {
        int rc = ensure_cuda_luts();
        if (rc != SV_OK) return rc;
        if (cudaMemsetAsync(reinterpret_cast<void *>((uintptr_t)out_dp), 0, hdim * sizeof(float), st) != cudaSuccess) {
            return SV_ERR_CUDA_RUNTIME;
        }
        return SV_OK;
    }
    if (hot_slots == NULL || hot_weights == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    if (n_hot_slots == 0U) {
        return SV_ERR_BAD_BOUNDS;
    }

    sv_moe_hot_batch_t batch;
    memset(&batch, 0, sizeof(batch));
    batch.n_hot = (int)n_hot;
    for (size_t i = 0; i < n_hot; ++i) {
        if (hot_slots[i] < 0 || (size_t)hot_slots[i] >= n_hot_slots) return SV_ERR_BAD_BOUNDS;
        batch.slots[i] = hot_slots[i];
        batch.weights[i] = hot_weights[i];
    }

    int M_gu = (int)(2U * interm);
    dim3 gu_grid((unsigned int)((2U * interm + 3U) / 4U), (unsigned int)n_hot);
    int act_grid = (int)((n_hot * interm + 255U) / 256U);
    int fwht_grid = (int)((n_hot * (interm / 64U) + 3U) / 4U);
    int dn_grid = (int)((hdim + 3U) / 4U);

    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }
    int zero_flag = 0;
    int err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(
        g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        k_moe_hot_gate_up_d4<<<gu_grid, 128, 0, st>>>(
            reinterpret_cast<const uint8_t *>((uintptr_t)hot_gu_dp),
            (size_t)gu_bpe, batch,
            reinterpret_cast<const float *>((uintptr_t)x_rot_dp),
            reinterpret_cast<float *>((uintptr_t)scratch_gu_dp),
            M_gu, (int)(hdim / 64U));

        k_silu_mul_chunked<<<act_grid, 256, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)scratch_gu_dp),
            reinterpret_cast<float *>((uintptr_t)scratch_h_dp),
            (int)n_hot, (int)interm);

        k_fwht64<<<fwht_grid, 128, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)scratch_h_dp),
            reinterpret_cast<float *>((uintptr_t)scratch_hrot_dp),
            (int)(n_hot * (interm / 64U)));

        k_moe_hot_down_accum_d4<<<dn_grid, 128, 0, st>>>(
            reinterpret_cast<const uint8_t *>((uintptr_t)hot_dn_dp),
            (size_t)dn_bpe, batch,
            reinterpret_cast<const float *>((uintptr_t)scratch_hrot_dp),
            reinterpret_cast<float *>((uintptr_t)out_dp),
            (int)hdim, (int)(interm / 64U));
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        cerr = cudaMemcpyFromSymbolAsync(
            &err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    }
    if (cerr == cudaSuccess) {
        cerr = cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) {
        return SV_ERR_CUDA_RUNTIME;
    }
    return (err_flag != 0) ? SV_ERR_NAN_SCALE : SV_OK;
}

extern "C" int sv_cuda_nvfp4_pack_devptr(
    uint64_t x_dp, uint64_t q_u8_dp, uint64_t sc_u8_dp,
    size_t n_vecs, size_t hd, uint64_t stream_ptr) {
    if (x_dp == 0ULL || q_u8_dp == 0ULL || sc_u8_dp == 0ULL || n_vecs == 0U || hd == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((hd % 16U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    size_t blks_per_vec = hd / 16U;
    if (!sv_mul_fits_i32(n_vecs, blks_per_vec)) {
        return SV_ERR_OVERFLOW;
    }
    size_t total_blks = n_vecs * blks_per_vec;
    if (total_blks > ((size_t)INT_MAX / 16U)) {
        return SV_ERR_OVERFLOW;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    size_t total_threads = total_blks * 16U;
    int grid = (int)((total_threads + 127U) / 128U);

    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }
    int zero_flag = 0;
    int err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(
        g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        k_nvfp4_pack_dev<<<grid, 128, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<uint8_t *>((uintptr_t)q_u8_dp),
            reinterpret_cast<uint8_t *>((uintptr_t)sc_u8_dp),
            (int)total_blks);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        cerr = cudaMemcpyFromSymbolAsync(
            &err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    }
    if (cerr == cudaSuccess) {
        cerr = cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) {
        return SV_ERR_CUDA_RUNTIME;
    }
    return (err_flag != 0) ? SV_ERR_NAN_INPUT : SV_OK;
}

extern "C" int sv_cuda_nvfp4_gqa_decode_devptr(
    uint64_t q_dp, uint64_t k_q_dp, uint64_t k_sc_dp, uint64_t v_q_dp, uint64_t v_sc_dp,
    uint64_t sel_blocks_dp, uint64_t out_dp,
    size_t n_q_heads, size_t n_kv_heads, size_t hd,
    size_t k_sel_blocks, size_t tail_start, size_t tail_len, uint64_t stream_ptr) {
    if (q_dp == 0ULL || k_q_dp == 0ULL || k_sc_dp == 0ULL || v_q_dp == 0ULL || v_sc_dp == 0ULL ||
        out_dp == 0ULL || n_q_heads == 0U || n_kv_heads == 0U || hd == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((n_q_heads % n_kv_heads) != 0U || (hd % 16U) != 0U) {
        return SV_ERR_DIM_MISMATCH;
    }
    if (!sv_fits_i32(n_q_heads) || !sv_fits_i32(n_kv_heads) || !sv_fits_i32(hd) ||
        !sv_fits_i32(k_sel_blocks) || !sv_fits_i32(tail_start) || !sv_fits_i32(tail_len) ||
        !sv_mul_fits_i32(k_sel_blocks, 4U) ||
        k_sel_blocks * 4U > ((size_t)INT_MAX - tail_len) ||
        tail_start > ((size_t)INT_MAX - tail_len)) {
        return SV_ERR_OVERFLOW;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    size_t smem_bytes = 2U * hd * sizeof(float);

    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) {
        pthread_mutex_unlock(&g_cuda_err_mu);
        return rc;
    }
    int zero_flag = 0;
    int err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(
        g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        k_nvfp4_gqa_decode_dev<<<(int)n_q_heads, 128, smem_bytes, st>>>(
            reinterpret_cast<const float *>((uintptr_t)q_dp),
            reinterpret_cast<const uint8_t *>((uintptr_t)k_q_dp),
            reinterpret_cast<const uint8_t *>((uintptr_t)k_sc_dp),
            reinterpret_cast<const uint8_t *>((uintptr_t)v_q_dp),
            reinterpret_cast<const uint8_t *>((uintptr_t)v_sc_dp),
            reinterpret_cast<const int32_t *>((uintptr_t)sel_blocks_dp),
            reinterpret_cast<float *>((uintptr_t)out_dp),
            (int)n_kv_heads, (int)(n_q_heads / n_kv_heads), (int)hd,
            (int)k_sel_blocks, (int)tail_start, (int)tail_len);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) {
        cerr = cudaMemcpyFromSymbolAsync(
            &err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    }
    if (cerr == cudaSuccess) {
        cerr = cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) {
        return SV_ERR_CUDA_RUNTIME;
    }
    return (err_flag != 0) ? SV_ERR_NAN_SCALE : SV_OK;
}

/* ============================================================================
 * .slqw v5 Universal Adapters A1..A4 CUDA sm_86 Kernels (<= 48 regs, LDL/STL=0)
 * ============================================================================ */

__global__
void k_geglu_mul(const float * __restrict__ gate, const float * __restrict__ up, float * __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    float g = gate[idx];
    float u = up[idx];
    if (!isfinite(g) || !isfinite(u)) {
        atomicCAS(&g_dev_err_flag, 0, SV_ERR_NAN_INPUT);
        return;
    }
    float t = tanhf(0.7978845608028654f * fmaf(0.044715f * g * g, g, g));
    out[idx] = 0.5f * g * (1.0f + t) * u;
}

__global__
void k_relu2(const float * __restrict__ x, float * __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    if (!isfinite(v)) {
        atomicCAS(&g_dev_err_flag, 0, SV_ERR_NAN_INPUT);
        return;
    }
    float r = (v > 0.0f) ? v : 0.0f;
    out[idx] = r * r;
}

__global__
void k_clamped_swiglu(
    const float * __restrict__ gate,
    const float * __restrict__ up,
    const float * __restrict__ gate_bias,
    const float * __restrict__ up_bias,
    float * __restrict__ out,
    size_t total, int interm, float alpha, float limit) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) return;
    int col = (int)(idx % (size_t)interm);
    float g = gate[idx] + ((gate_bias != NULL) ? gate_bias[col] : 0.0f);
    float u = up[idx] + ((up_bias != NULL) ? up_bias[col] : 0.0f);
    if (!isfinite(g) || !isfinite(u)) {
        atomicCAS(&g_dev_err_flag, 0, SV_ERR_NAN_INPUT);
        return;
    }
    float gc = fminf(g, limit);
    float uc = fmaxf(-limit, fminf(limit, u));
    float z = fmaxf(-60.0f, fminf(60.0f, alpha * gc));
    out[idx] = (gc / (1.0f + expf(-z))) * (uc + 1.0f);
}

__global__
void k_logit_softcap(const float * __restrict__ x, float * __restrict__ out, size_t n, float cap) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    if (!isfinite(v)) {
        atomicCAS(&g_dev_err_flag, 0, SV_ERR_NAN_INPUT);
        return;
    }
    out[idx] = cap * tanhf(v / cap);
}

/* Adapter A2: Mamba-2 diagonal-decay FP32 SSM step (1 warp = 1 (b, h, d), coalesced across N).
 * Two-phase execution (commit=0 validates entire grid with deterministic bitmask priority -18 > -19
 * and zero writes; commit=1 writes state & out only after Pass 1 proves every output/state finite). */
__global__
void k_mamba2_recurrent_step(
    const float * __restrict__ x,
    const float * __restrict__ b_in,
    const float * __restrict__ c_in,
    const float * __restrict__ dt,
    const float * __restrict__ a_diag,
    const float * __restrict__ d_skip,
    float * __restrict__ state,
    float * __restrict__ out,
    int H, int ng, int D, int N, int commit) {
    __shared__ float sB[256];
    __shared__ float sC[256];
    __shared__ int   s_bad;

    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int g = h / (H / ng);
    int tid = threadIdx.x;

    if (tid == 0) s_bad = 0;
    __syncthreads();

    float dt_v = dt[bh];
    float a_v = a_diag[h];
    float d_v = (d_skip != NULL) ? d_skip[h] : 0.0f;
    if (commit == 0 && tid == 0) {
        if (!isfinite(dt_v) || !isfinite(a_v) || !isfinite(d_v)) {
            atomicOr(&g_dev_err_flag, 1); /* bit 0: SV_ERR_NAN_INPUT (-18) */
            s_bad = 1;
        } else if (dt_v < 0.0f || a_v > 0.0f) {
            atomicOr(&g_dev_err_flag, 2); /* bit 1: SV_ERR_UNSTABLE_DECAY (-19) */
            s_bad = 1;
        }
    }
    const float *bp = b_in + ((size_t)b * (size_t)ng + (size_t)g) * (size_t)N;
    const float *cp = c_in + ((size_t)b * (size_t)ng + (size_t)g) * (size_t)N;
    for (int n = tid; n < N; n += blockDim.x) {
        float bv = bp[n];
        float cv = cp[n];
        if (commit == 0 && (!isfinite(bv) || !isfinite(cv))) {
            atomicOr(&g_dev_err_flag, 1);
            atomicExch(&s_bad, 1);
        }
        sB[n] = bv;
        sC[n] = cv;
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    float xv = x[(size_t)bh * (size_t)D + (size_t)d];
    float *sr = state + ((size_t)bh * (size_t)D + (size_t)d) * (size_t)N;

    if (commit == 0) {
        int bad_local = (!isfinite(xv)) ? 1 : 0;
        for (int n = lane; n < N; n += 32) {
            if (!isfinite(sr[n])) bad_local = 1;
        }
        if (__ballot_sync(0xFFFFFFFFU, bad_local != 0) != 0U) {
            if (lane == 0) atomicOr(&g_dev_err_flag, 1);
            return;
        }
        if (s_bad != 0) return;

        float decay = expf(dt_v * a_v);
        float dtx = dt_v * xv;
        float acc = 0.0f;
        int bad_comp = 0;
        for (int n = lane; n < N; n += 32) {
            float ns = fmaf(sB[n], dtx, decay * sr[n]);
            if (!isfinite(ns)) bad_comp = 1;
            acc = fmaf(sC[n], ns, acc);
            if (!isfinite(acc)) bad_comp = 1;
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
        }
        if (lane == 0) {
            float ov = fmaf(d_v, xv, acc);
            if (!isfinite(acc) || !isfinite(ov)) bad_comp = 1;
        }
        if (__ballot_sync(0xFFFFFFFFU, bad_comp != 0) != 0U) {
            if (lane == 0) atomicOr(&g_dev_err_flag, 1);
        }
        return;
    }

    /* Pass 2 (commit == 1): all inputs and intermediate states verified finite across grid */
    float decay = expf(dt_v * a_v);
    float dtx = dt_v * xv;
    float acc = 0.0f;
    for (int n = lane; n < N; n += 32) {
        float ns = fmaf(sB[n], dtx, decay * sr[n]);
        sr[n] = ns;
        acc = fmaf(sC[n], ns, acc);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    }
    if (lane == 0) {
        out[(size_t)bh * (size_t)D + (size_t)d] = fmaf(d_v, xv, acc);
    }
}

/* Adapter A3: Universal NVFP4 GQA v5 decode (SWA ring-buffer, k_eq_v, 0-bpw k_bias, attn_sink, rel_pos_bias, softcap) */
__global__
void k_nvfp4_gqa_v5_decode_dev(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_q,
    const uint8_t * __restrict__ k_sc,
    const uint8_t * __restrict__ v_q,
    const uint8_t * __restrict__ v_sc,
    const float * __restrict__ k_bias,
    const float * __restrict__ attn_sinks,
    const float * __restrict__ rel_pos_bias,
    float * __restrict__ out,
    int n_kv_heads, int q_per_kv, int hd,
    int start_pos, int seq_len, int kv_ring_cap,
    int k_eq_v, float attn_scale, float logit_softcap) {
    extern __shared__ float smem[];
    float *sq = smem;
    float *sout = smem + hd;
    __shared__ float s_ue5m3[256];
    __shared__ float s_e2m1[16];
    __shared__ float s_red[4];
    __shared__ float s_logit;
    __shared__ float s_kbias_dot;

    int qh = blockIdx.x;
    int kvh = qh / q_per_kv;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    for (int i = tid; i < 256; i += blockDim.x) s_ue5m3[i] = c_u_e5m3_lut[i];
    if (tid < 16) s_e2m1[tid] = c_e2m1_signed[tid];

    float p_kb = 0.0f;
    for (int d = tid; d < hd; d += blockDim.x) {
        float qv = q[(size_t)qh * (size_t)hd + (size_t)d];
        if (!isfinite(qv)) atomicOr(&g_dev_err_flag, 1);
        sq[d] = qv;
        sout[d] = 0.0f;
        if (k_bias != NULL) {
            float kb = k_bias[(size_t)kvh * (size_t)hd + (size_t)d];
            if (!isfinite(kb)) atomicOr(&g_dev_err_flag, 1);
            p_kb = fmaf(qv, kb, p_kb);
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) p_kb += __shfl_down_sync(0xFFFFFFFFU, p_kb, off);
    if (lane == 0) s_red[wid] = p_kb;
    __syncthreads();
    if (tid == 0) {
        float kbd = (k_bias != NULL) ? (s_red[0] + s_red[1] + s_red[2] + s_red[3]) : 0.0f;
        if (!isfinite(kbd)) atomicOr(&g_dev_err_flag, 1);
        s_kbias_dot = kbd;
    }
    __syncthreads();

    float running_max = -FLT_MAX;
    float running_sum = 0.0f;
    if (attn_sinks != NULL) {
        float sv = attn_sinks[qh];
        if (!isfinite(sv) && tid == 0) atomicOr(&g_dev_err_flag, 1);
        running_max = sv;
        running_sum = 1.0f;
    }

    int hd2 = hd >> 1;
    int n_sc = hd >> 4;
    size_t tok_stride_q = (size_t)n_kv_heads * (size_t)hd2;
    size_t tok_stride_sc = (size_t)n_kv_heads * (size_t)n_sc;
    const uint8_t *use_vq = k_eq_v ? k_q : v_q;
    const uint8_t *use_vsc = k_eq_v ? k_sc : v_sc;

    for (int step = 0; step < seq_len; ++step) {
        int t = start_pos + step;
        if (kv_ring_cap > 0) t %= kv_ring_cap;
        const uint8_t *kq_t = k_q + (size_t)t * tok_stride_q + (size_t)kvh * (size_t)hd2;
        const uint8_t *ksc_t = k_sc + (size_t)t * tok_stride_sc + (size_t)kvh * (size_t)n_sc;
        const uint8_t *vq_t = use_vq + (size_t)t * tok_stride_q + (size_t)kvh * (size_t)hd2;
        const uint8_t *vsc_t = use_vsc + (size_t)t * tok_stride_sc + (size_t)kvh * (size_t)n_sc;

        float p_dot = 0.0f;
        for (int j = tid; j < hd2; j += blockDim.x) {
            uint8_t ksc_b = ksc_t[j >> 3];
            float sc;
            if (ksc_b == 255U) {
                atomicOr(&g_dev_err_flag, 2);
                sc = 0.0f;
            } else {
                sc = s_ue5m3[ksc_b];
            }
            uint8_t bv = kq_t[j];
            p_dot = fmaf(sq[2 * j], s_e2m1[bv & 0x0FU] * sc, p_dot);
            p_dot = fmaf(sq[2 * j + 1], s_e2m1[(bv >> 4) & 0x0FU] * sc, p_dot);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) p_dot += __shfl_down_sync(0xFFFFFFFFU, p_dot, off);
        if (lane == 0) s_red[wid] = p_dot;
        __syncthreads();

        if (tid == 0) {
            float l = (s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_kbias_dot) * attn_scale;
            if (rel_pos_bias != NULL) {
                float rb = rel_pos_bias[(size_t)qh * (size_t)seq_len + (size_t)step];
                if (!isfinite(rb)) atomicOr(&g_dev_err_flag, 1);
                l += rb;
            }
            if (!isfinite(l)) atomicOr(&g_dev_err_flag, 1);
            if (logit_softcap > 0.0f) {
                l = logit_softcap * tanhf(l / logit_softcap);
                if (!isfinite(l)) atomicOr(&g_dev_err_flag, 1);
            }
            s_logit = l;
        }
        __syncthreads();

        float logit = s_logit;
        float new_max = (logit > running_max) ? logit : running_max;
        float exp_old = (running_sum > 0.0f) ? expf(running_max - new_max) : 0.0f;
        float exp_cur = expf(logit - new_max);
        running_sum = running_sum * exp_old + exp_cur;
        if (tid == 0 && (!isfinite(exp_cur) || !isfinite(running_sum))) {
            atomicOr(&g_dev_err_flag, 1);
        }
        running_max = new_max;

        for (int j = tid; j < hd2; j += blockDim.x) {
            uint8_t vsc_b = vsc_t[j >> 3];
            float sc_w;
            if (vsc_b == 255U) {
                atomicOr(&g_dev_err_flag, 2);
                sc_w = 0.0f;
            } else {
                sc_w = exp_cur * s_ue5m3[vsc_b];
            }
            uint8_t bv = vq_t[j];
            sout[2 * j]     = fmaf(sc_w, s_e2m1[bv & 0x0FU], sout[2 * j] * exp_old);
            sout[2 * j + 1] = fmaf(sc_w, s_e2m1[(bv >> 4) & 0x0FU], sout[2 * j + 1] * exp_old);
        }
        __syncthreads();
    }

    float inv_den = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    for (int d = tid; d < hd; d += blockDim.x) {
        out[(size_t)qh * (size_t)hd + (size_t)d] = sout[d] * inv_den;
    }
}

/* Adapter A4a: D4/4D4*+H64 (1.5625 bpw, 25 B / 128 weights, 64-pt D4 U D4* codebook) */
__global__
void k_gemv_d4_4d4star_xrot_batched(
    const uint8_t * __restrict__ w_packed,
    const float * __restrict__ x_rot,
    float * __restrict__ y,
    int M, int n_grp128) {
    __shared__ float4 s_cb[64];
    __shared__ float  s_fp8[256];
    if (threadIdx.x < 64) s_cb[threadIdx.x] = c_d4_4d4star[threadIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_fp8[i] = c_fp8_lut[i];
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    if (row >= M) return;

    const float *xb = x_rot + (size_t)b * (size_t)n_grp128 * 128U;
    const uint8_t *row_ptr = w_packed + (size_t)row * (size_t)n_grp128 * 25U;
    float acc = 0.0f;

    for (int g = lane; g < n_grp128; g += 32) {
        const uint8_t *gp = row_ptr + (size_t)g * 25U;
        uint8_t sc_b = gp[0];
        if ((sc_b & 0x7FU) == 0x7FU) atomicCAS(&g_dev_err_flag, 0, SV_ERR_NAN_SCALE);
        float sc = s_fp8[sc_b];
        const float4 *xg4 = reinterpret_cast<const float4 *>(xb + (size_t)g * 128U);
        float gsum = 0.0f;
        #pragma unroll 2
        for (int t = 0; t < 8; ++t) {
            uint8_t b0 = gp[1 + 3 * t + 0];
            uint8_t b1 = gp[1 + 3 * t + 1];
            uint8_t b2 = gp[1 + 3 * t + 2];
            float4 w0 = s_cb[b0 & 0x3FU];
            float4 w1 = s_cb[((b0 >> 6) & 0x03U) | ((b1 & 0x0FU) << 2)];
            float4 w2 = s_cb[((b1 >> 4) & 0x0FU) | ((b2 & 0x03U) << 4)];
            float4 w3 = s_cb[(b2 >> 2) & 0x3FU];
            float4 x0 = xg4[4 * t + 0], x1 = xg4[4 * t + 1];
            float4 x2 = xg4[4 * t + 2], x3 = xg4[4 * t + 3];
            gsum = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w, gsum))));
            gsum = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, gsum))));
            gsum = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w2.z, x2.z, fmaf(w2.w, x2.w, gsum))));
            gsum = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, fmaf(w3.z, x3.z, fmaf(w3.w, x3.w, gsum))));
        }
        acc = fmaf(sc, gsum, acc);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    if (lane == 0) y[(size_t)b * (size_t)M + (size_t)row] = acc;
}

/* Adapter A4b: D4_SHIFT256_H128 (2.0625 bpw, 33 B / 128 weights, per-128 FP8 scale) */
__global__
void k_gemv_d4_shift256_h128_xrot_batched(
    const uint8_t * __restrict__ w_packed,
    const float * __restrict__ x_rot,
    float * __restrict__ y,
    int M, int n_grp128) {
    __shared__ float4 s_d4[256];
    __shared__ float  s_fp8[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_d4[i] = c_d4_shift256[i];
        s_fp8[i] = c_fp8_lut[i];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    if (row >= M) return;

    const float *xb = x_rot + (size_t)b * (size_t)n_grp128 * 128U;
    const uint8_t *row_ptr = w_packed + (size_t)row * (size_t)n_grp128 * 33U;
    float acc = 0.0f;

    for (int g = lane; g < n_grp128; g += 32) {
        const uint8_t *gp = row_ptr + (size_t)g * 33U;
        uint8_t sc_b = gp[0];
        if ((sc_b & 0x7FU) == 0x7FU) atomicCAS(&g_dev_err_flag, 0, SV_ERR_NAN_SCALE);
        float sc = s_fp8[sc_b];
        const float4 *xg4 = reinterpret_cast<const float4 *>(xb + (size_t)g * 128U);
        float gsum = 0.0f;
        #pragma unroll 4
        for (int p = 0; p < 32; ++p) {
            float4 wv = s_d4[gp[1 + p]];
            float4 xv = xg4[p];
            gsum = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, gsum))));
        }
        acc = fmaf(sc, gsum, acc);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    if (lane == 0) y[(size_t)b * (size_t)M + (size_t)row] = acc;
}

extern "C" int sv_cuda_geglu_mul_devptr(
    uint64_t gate_dp, uint64_t up_dp, uint64_t out_dp, size_t n, uint64_t stream_ptr) {
    if (gate_dp == 0ULL || up_dp == 0ULL || out_dp == 0ULL || n == 0U) return SV_ERR_INVALID_ARG;
    if (n > (size_t)INT_MAX * 256U) return SV_ERR_OVERFLOW;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) { pthread_mutex_unlock(&g_cuda_err_mu); return rc; }
    int zero_flag = 0, err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        int grid = (int)((n + 255U) / 256U);
        k_geglu_mul<<<grid, 256, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)gate_dp),
            reinterpret_cast<const float *>((uintptr_t)up_dp),
            reinterpret_cast<float *>((uintptr_t)out_dp), n);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) cerr = cudaMemcpyFromSymbolAsync(&err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(st);
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) return SV_ERR_CUDA_RUNTIME;
    return (err_flag != 0) ? err_flag : SV_OK;
}

extern "C" int sv_cuda_relu2_devptr(uint64_t x_dp, uint64_t out_dp, size_t n, uint64_t stream_ptr) {
    if (x_dp == 0ULL || out_dp == 0ULL || n == 0U) return SV_ERR_INVALID_ARG;
    if (n > (size_t)INT_MAX * 256U) return SV_ERR_OVERFLOW;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) { pthread_mutex_unlock(&g_cuda_err_mu); return rc; }
    int zero_flag = 0, err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        int grid = (int)((n + 255U) / 256U);
        k_relu2<<<grid, 256, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<float *>((uintptr_t)out_dp), n);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) cerr = cudaMemcpyFromSymbolAsync(&err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(st);
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) return SV_ERR_CUDA_RUNTIME;
    return (err_flag != 0) ? err_flag : SV_OK;
}

extern "C" int sv_cuda_clamped_swiglu_devptr(
    uint64_t gate_dp, uint64_t up_dp, uint64_t gate_bias_dp, uint64_t up_bias_dp,
    uint64_t out_dp, size_t n_rows, size_t interm, float alpha, float limit, uint64_t stream_ptr) {
    if (gate_dp == 0ULL || up_dp == 0ULL || out_dp == 0ULL || n_rows == 0U || interm == 0U ||
        !isfinite(alpha) || !isfinite(limit) || limit <= 0.0f) return SV_ERR_INVALID_ARG;
    if (!sv_fits_i32(interm) || n_rows > SIZE_MAX / interm) return SV_ERR_OVERFLOW;
    size_t total = n_rows * interm;
    if (total > (size_t)INT_MAX * 256U) return SV_ERR_OVERFLOW;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) { pthread_mutex_unlock(&g_cuda_err_mu); return rc; }
    int zero_flag = 0, err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        int grid = (int)((total + 255U) / 256U);
        k_clamped_swiglu<<<grid, 256, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)gate_dp),
            reinterpret_cast<const float *>((uintptr_t)up_dp),
            reinterpret_cast<const float *>((uintptr_t)gate_bias_dp),
            reinterpret_cast<const float *>((uintptr_t)up_bias_dp),
            reinterpret_cast<float *>((uintptr_t)out_dp),
            total, (int)interm, alpha, limit);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) cerr = cudaMemcpyFromSymbolAsync(&err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(st);
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) return SV_ERR_CUDA_RUNTIME;
    return (err_flag != 0) ? err_flag : SV_OK;
}

extern "C" int sv_cuda_logit_softcap_devptr(
    uint64_t x_dp, uint64_t out_dp, size_t n, float cap, uint64_t stream_ptr) {
    if (x_dp == 0ULL || out_dp == 0ULL || n == 0U || !isfinite(cap) || cap <= 0.0f) return SV_ERR_INVALID_ARG;
    if (n > (size_t)INT_MAX * 256U) return SV_ERR_OVERFLOW;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) { pthread_mutex_unlock(&g_cuda_err_mu); return rc; }
    int zero_flag = 0, err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        int grid = (int)((n + 255U) / 256U);
        k_logit_softcap<<<grid, 256, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<float *>((uintptr_t)out_dp), n, cap);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) cerr = cudaMemcpyFromSymbolAsync(&err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(st);
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) return SV_ERR_CUDA_RUNTIME;
    return (err_flag != 0) ? err_flag : SV_OK;
}

extern "C" int sv_cuda_mamba2_recurrent_step_devptr(
    uint64_t x_dp, uint64_t b_dp, uint64_t c_dp,
    uint64_t dt_dp, uint64_t a_dp, uint64_t d_skip_dp,
    uint64_t state_dp, uint64_t out_dp,
    size_t B, size_t H, size_t ng, size_t D, size_t N, uint64_t stream_ptr) {
    if (x_dp == 0ULL || b_dp == 0ULL || c_dp == 0ULL || dt_dp == 0ULL || a_dp == 0ULL ||
        state_dp == 0ULL || out_dp == 0ULL || B == 0U || H == 0U || ng == 0U || D == 0U || N == 0U) {
        return SV_ERR_INVALID_ARG;
    }
    if ((H % ng) != 0U || N > 256U) return SV_ERR_DIM_MISMATCH;
    if (!sv_fits_i32(H) || !sv_fits_i32(ng) || !sv_fits_warp_rows(D) || !sv_fits_i32(N) ||
        !sv_mul_fits_i32(B, H) || !sv_fits_grid_y(B * H)) {
        return SV_ERR_OVERFLOW;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    dim3 grid((unsigned int)((D + 3U) / 4U), (unsigned int)(B * H));
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) { pthread_mutex_unlock(&g_cuda_err_mu); return rc; }
    int zero_flag = 0, err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        /* Pass 1 (commit=0): grid-wide fail-closed validation with zero state/out writes */
        k_mamba2_recurrent_step<<<grid, 128, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<const float *>((uintptr_t)b_dp),
            reinterpret_cast<const float *>((uintptr_t)c_dp),
            reinterpret_cast<const float *>((uintptr_t)dt_dp),
            reinterpret_cast<const float *>((uintptr_t)a_dp),
            reinterpret_cast<const float *>((uintptr_t)d_skip_dp),
            reinterpret_cast<float *>((uintptr_t)state_dp),
            reinterpret_cast<float *>((uintptr_t)out_dp),
            (int)H, (int)ng, (int)D, (int)N, 0);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) cerr = cudaMemcpyFromSymbolAsync(&err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(st);
    if (cerr == cudaSuccess && err_flag == 0) {
        /* Pass 2 (commit=1): all inputs and intermediate states proven finite */
        k_mamba2_recurrent_step<<<grid, 128, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<const float *>((uintptr_t)b_dp),
            reinterpret_cast<const float *>((uintptr_t)c_dp),
            reinterpret_cast<const float *>((uintptr_t)dt_dp),
            reinterpret_cast<const float *>((uintptr_t)a_dp),
            reinterpret_cast<const float *>((uintptr_t)d_skip_dp),
            reinterpret_cast<float *>((uintptr_t)state_dp),
            reinterpret_cast<float *>((uintptr_t)out_dp),
            (int)H, (int)ng, (int)D, (int)N, 1);
        cerr = cudaGetLastError();
        if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) return SV_ERR_CUDA_RUNTIME;
    if ((err_flag & 1) != 0) return SV_ERR_NAN_INPUT;
    if ((err_flag & 2) != 0) return SV_ERR_UNSTABLE_DECAY;
    return SV_OK;
}

extern "C" int sv_cuda_nvfp4_gqa_v5_decode_devptr(
    uint64_t q_dp, uint64_t k_q_dp, uint64_t k_sc_dp, uint64_t v_q_dp, uint64_t v_sc_dp,
    uint64_t k_bias_dp, uint64_t attn_sinks_dp, uint64_t rel_pos_bias_dp, uint64_t out_dp,
    size_t n_q_heads, size_t n_kv_heads, size_t hd,
    size_t start_pos, size_t seq_len, size_t kv_ring_cap,
    int k_eq_v, float attn_scale, float logit_softcap, uint64_t stream_ptr) {
    if (q_dp == 0ULL || k_q_dp == 0ULL || k_sc_dp == 0ULL || out_dp == 0ULL ||
        (!k_eq_v && (v_q_dp == 0ULL || v_sc_dp == 0ULL)) ||
        n_q_heads == 0U || n_kv_heads == 0U || hd == 0U || seq_len == 0U ||
        (kv_ring_cap > 0U && seq_len > kv_ring_cap) ||
        !isfinite(attn_scale) || attn_scale <= 0.0f ||
        !isfinite(logit_softcap) || logit_softcap < 0.0f) {
        return SV_ERR_INVALID_ARG;
    }
    if ((n_q_heads % n_kv_heads) != 0U || (hd % 16U) != 0U || hd > 1024U) return SV_ERR_DIM_MISMATCH;
    if (!sv_fits_i32(n_q_heads) || !sv_fits_i32(n_kv_heads) || !sv_fits_i32(hd) ||
        !sv_fits_i32(start_pos) || !sv_fits_i32(seq_len) || !sv_fits_i32(kv_ring_cap) ||
        start_pos > ((size_t)INT_MAX - seq_len)) {
        return SV_ERR_OVERFLOW;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    size_t smem_bytes = 2U * hd * sizeof(float);
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) { pthread_mutex_unlock(&g_cuda_err_mu); return rc; }
    int zero_flag = 0, err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        k_nvfp4_gqa_v5_decode_dev<<<(int)n_q_heads, 128, smem_bytes, st>>>(
            reinterpret_cast<const float *>((uintptr_t)q_dp),
            reinterpret_cast<const uint8_t *>((uintptr_t)k_q_dp),
            reinterpret_cast<const uint8_t *>((uintptr_t)k_sc_dp),
            reinterpret_cast<const uint8_t *>((uintptr_t)v_q_dp),
            reinterpret_cast<const uint8_t *>((uintptr_t)v_sc_dp),
            reinterpret_cast<const float *>((uintptr_t)k_bias_dp),
            reinterpret_cast<const float *>((uintptr_t)attn_sinks_dp),
            reinterpret_cast<const float *>((uintptr_t)rel_pos_bias_dp),
            reinterpret_cast<float *>((uintptr_t)out_dp),
            (int)n_kv_heads, (int)(n_q_heads / n_kv_heads), (int)hd,
            (int)start_pos, (int)seq_len, (int)kv_ring_cap,
            k_eq_v ? 1 : 0, attn_scale, logit_softcap);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) cerr = cudaMemcpyFromSymbolAsync(&err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(st);
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) return SV_ERR_CUDA_RUNTIME;
    /* Deterministic severity-ordered bitmask decode: -18 beats -17 */
    if ((err_flag & 1) != 0) return SV_ERR_NAN_INPUT;
    if ((err_flag & 2) != 0) return SV_ERR_NAN_SCALE;
    return SV_OK;
}

extern "C" int sv_cuda_linear_d4_4d4star_h64_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    if (w_packed_dp == 0ULL || x_dp == 0ULL || x_rot_dp == 0ULL || y_dp == 0ULL ||
        B == 0U || M == 0U || K == 0U) return SV_ERR_INVALID_ARG;
    if ((K % 128U) != 0U) return SV_ERR_DIM_MISMATCH;
    size_t n_grp64 = K / 64U;
    size_t n_grp128 = K / 128U;
    if (!sv_fits_grid_y(B) || !sv_fits_warp_rows(M) || !sv_fits_i32(n_grp128) ||
        !sv_mul_fits_i32(B, n_grp64) || !sv_fits_warp_rows(B * n_grp64)) return SV_ERR_OVERFLOW;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    int fwht_grid = (int)((B * n_grp64 + 3U) / 4U);
    dim3 grid((unsigned int)((M + 3U) / 4U), (unsigned int)B);
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) { pthread_mutex_unlock(&g_cuda_err_mu); return rc; }
    int zero_flag = 0, err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        k_fwht64<<<fwht_grid, 128, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<float *>((uintptr_t)x_rot_dp),
            (int)(B * n_grp64));
        k_gemv_d4_4d4star_xrot_batched<<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint8_t *>((uintptr_t)w_packed_dp),
            reinterpret_cast<const float *>((uintptr_t)x_rot_dp),
            reinterpret_cast<float *>((uintptr_t)y_dp),
            (int)M, (int)n_grp128);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) cerr = cudaMemcpyFromSymbolAsync(&err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(st);
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) return SV_ERR_CUDA_RUNTIME;
    return (err_flag != 0) ? err_flag : SV_OK;
}

extern "C" int sv_cuda_linear_d4_shift256_h128_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr) {
    if (w_packed_dp == 0ULL || x_dp == 0ULL || x_rot_dp == 0ULL || y_dp == 0ULL ||
        B == 0U || M == 0U || K == 0U) return SV_ERR_INVALID_ARG;
    if ((K % 128U) != 0U) return SV_ERR_DIM_MISMATCH;
    size_t n_grp64 = K / 64U;
    size_t n_grp128 = K / 128U;
    if (!sv_fits_grid_y(B) || !sv_fits_warp_rows(M) || !sv_fits_i32(n_grp128) ||
        !sv_mul_fits_i32(B, n_grp64) || !sv_fits_warp_rows(B * n_grp64)) return SV_ERR_OVERFLOW;
    cudaStream_t st = reinterpret_cast<cudaStream_t>((uintptr_t)stream_ptr);
    int fwht_grid = (int)((B * n_grp64 + 3U) / 4U);
    dim3 grid((unsigned int)((M + 3U) / 4U), (unsigned int)B);
    pthread_mutex_lock(&g_cuda_err_mu);
    int rc = ensure_cuda_luts();
    if (rc != SV_OK) { pthread_mutex_unlock(&g_cuda_err_mu); return rc; }
    int zero_flag = 0, err_flag = 0;
    cudaError_t cerr = cudaMemcpyToSymbolAsync(g_dev_err_flag, &zero_flag, sizeof(int), 0, cudaMemcpyHostToDevice, st);
    if (cerr == cudaSuccess) {
        k_fwht64<<<fwht_grid, 128, 0, st>>>(
            reinterpret_cast<const float *>((uintptr_t)x_dp),
            reinterpret_cast<float *>((uintptr_t)x_rot_dp),
            (int)(B * n_grp64));
        k_gemv_d4_shift256_h128_xrot_batched<<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint8_t *>((uintptr_t)w_packed_dp),
            reinterpret_cast<const float *>((uintptr_t)x_rot_dp),
            reinterpret_cast<float *>((uintptr_t)y_dp),
            (int)M, (int)n_grp128);
        cerr = cudaGetLastError();
    }
    if (cerr == cudaSuccess) cerr = cudaMemcpyFromSymbolAsync(&err_flag, g_dev_err_flag, sizeof(int), 0, cudaMemcpyDeviceToHost, st);
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(st);
    pthread_mutex_unlock(&g_cuda_err_mu);
    if (cerr != cudaSuccess) return SV_ERR_CUDA_RUNTIME;
    return (err_flag != 0) ? err_flag : SV_OK;
}
