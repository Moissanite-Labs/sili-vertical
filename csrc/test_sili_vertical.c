/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include "sili_vertical.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail_msg(const char *msg) {
    printf("FAIL: %s\n", msg);
    return 1;
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void write_u64_le(uint8_t *p, uint64_t v) {
    write_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    write_u32_le(p + 4, (uint32_t)(v >> 32));
}

static int build_temp_slqw(const char *path, const uint8_t *payload, size_t payload_len) {
    const char *manifest = "{\"schema\":\"siliqwen4_slqw_manifest.v4\",\"sku\":\"B2\",\"sku_id\":2,\"tensors\":[]}";
    size_t mlen = strlen(manifest);
    uint64_t m_off = SV_SLQW_V4_HEADER_SIZE;
    uint64_t p_off = ((m_off + mlen + 63ULL) / 64ULL) * 64ULL;
    size_t total = (size_t)(p_off + payload_len);

    uint8_t *buf = (uint8_t *)calloc(1, total);
    if (buf == NULL) return -1;

    uint32_t m_crc = sv_crc32_ieee((const uint8_t *)manifest, mlen);
    uint32_t p_crc = sv_crc32_ieee(payload, payload_len);

    write_u32_le(buf + 0, SV_SLQW_MAGIC);
    write_u32_le(buf + 4, SV_SLQW_VERSION_V4);
    write_u32_le(buf + 8, SV_SLQW_V4_HEADER_SIZE);
    write_u32_le(buf + 12, 2U); /* B2 */
    write_u32_le(buf + 16, 0U);
    write_u32_le(buf + 20, 40U);
    write_u32_le(buf + 24, 2048U);
    write_u32_le(buf + 28, 248320U);
    write_u32_le(buf + 32, 256U);
    write_u32_le(buf + 36, 8U);
    write_u32_le(buf + 40, 512U);
    write_u32_le(buf + 44, 4U);
    write_u32_le(buf + 48, 256U);
    write_u32_le(buf + 52, 1U);
    write_u32_le(buf + 56, 16U);
    write_u32_le(buf + 60, 128U);
    write_u32_le(buf + 64, 248044U);
    write_u32_le(buf + 68, 248044U);
    write_u32_le(buf + 72, 184U);
    write_u32_le(buf + 76, 72U);
    write_u32_le(buf + 80, 0U);

    write_u64_le(buf + 84, m_off);
    write_u64_le(buf + 92, (uint64_t)mlen);
    write_u64_le(buf + 100, p_off);
    write_u64_le(buf + 108, (uint64_t)payload_len);

    write_u32_le(buf + 116, p_crc);
    write_u32_le(buf + 120, sv_iris_fmix32(0x534C5134U));
    write_u32_le(buf + 124, sv_iris_fmix32(p_crc));
    write_u32_le(buf + 128, m_crc);

    memcpy(buf + m_off, manifest, mlen);
    if (payload_len > 0) {
        memcpy(buf + p_off, payload, payload_len);
    }

    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        free(buf);
        return -1;
    }
    ssize_t w = write(fd, buf, total);
    close(fd);
    free(buf);
    return (w == (ssize_t)total) ? 0 : -1;
}

static int test_slqw_mmap_and_neg_controls(void) {
    char tmpl[] = "/tmp/sv_test_XXXXXX";
    char *dir = mkdtemp(tmpl);
    if (dir == NULL) return fail_msg("mkdtemp failed");

    char valid_path[256], sym_path[256], bad_magic[256], bad_res[256], trunc_path[256];
    snprintf(valid_path, sizeof(valid_path), "%s/valid.slqw", dir);
    snprintf(sym_path, sizeof(sym_path), "%s/link.slqw", dir);
    snprintf(bad_magic, sizeof(bad_magic), "%s/bad_magic.slqw", dir);
    snprintf(bad_res, sizeof(bad_res), "%s/bad_res.slqw", dir);
    snprintf(trunc_path, sizeof(trunc_path), "%s/trunc.slqw", dir);

    uint8_t payload[8192];
    for (size_t i = 0; i < sizeof(payload); ++i) {
        payload[i] = (uint8_t)((i * 37U + 11U) & 0xFFU);
    }
    if (build_temp_slqw(valid_path, payload, sizeof(payload)) != 0) {
        return fail_msg("build_temp_slqw failed");
    }

    /* 1. Valid open + CRC + madvise + fadvise + OOB slice rejection */
    sv_slqw_mmap_t mm;
    if (sv_slqw_open(valid_path, &mm) != SV_OK) return fail_msg("valid slqw open failed");
    if (sv_slqw_verify_payload_crc32(&mm) != SV_OK) {
        sv_slqw_close(&mm);
        return fail_msg("payload CRC failed");
    }
    if (sv_slqw_drop_page_cache(&mm, 0, 0) != SV_OK) {
        sv_slqw_close(&mm);
        return fail_msg("drop_page_cache failed");
    }
    if (sv_slqw_prefetch_range(&mm, mm.hdr.payload_offset, mm.hdr.payload_bytes) != SV_OK) {
        sv_slqw_close(&mm);
        return fail_msg("prefetch_range failed");
    }
    uint64_t csum = 0;
    if (sv_slqw_touch_pages_sum(&mm, 0, 0, &csum) != SV_OK) {
        sv_slqw_close(&mm);
        return fail_msg("touch_pages_sum failed");
    }
    if (sv_slqw_slice_ptr(&mm, mm.file_size, 1ULL) != NULL ||
        sv_slqw_slice_ptr(&mm, UINT64_MAX - 10ULL, 20ULL) != NULL) {
        sv_slqw_close(&mm);
        return fail_msg("OOB / overflow slice must return NULL");
    }
    sv_slqw_close(&mm);

    /* 2. Symlink leaf rejection */
    if (symlink(valid_path, sym_path) != 0) return fail_msg("symlink creation failed");
    if (sv_slqw_open(sym_path, &mm) != SV_ERR_SYMLINK) return fail_msg("symlink not rejected");

    /* 3. Bad magic rejection */
    if (build_temp_slqw(bad_magic, payload, 128) != 0) return fail_msg("build bad_magic failed");
    {
        int fd = open(bad_magic, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        uint8_t zero4[4] = {0, 0, 0, 0};
        if (fd >= 0) {
            if (pwrite(fd, zero4, 4, 0) != 4) { close(fd); return fail_msg("pwrite bad_magic"); }
            close(fd);
        }
    }
    if (sv_slqw_open(bad_magic, &mm) != SV_ERR_BAD_MAGIC) return fail_msg("bad magic not rejected");

    /* 4. Nonzero reserved byte rejection */
    if (build_temp_slqw(bad_res, payload, 128) != 0) return fail_msg("build bad_res failed");
    {
        int fd = open(bad_res, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        uint8_t one = 1;
        if (fd >= 0) {
            if (pwrite(fd, &one, 1, 200) != 1) { close(fd); return fail_msg("pwrite bad_res"); }
            close(fd);
        }
    }
    if (sv_slqw_open(bad_res, &mm) != SV_ERR_BAD_HEADER) return fail_msg("nonzero reserved not rejected");

    /* 5. Truncated header rejection */
    {
        int fd = open(trunc_path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
        uint8_t tiny[32] = {0};
        if (fd >= 0) {
            if (write(fd, tiny, sizeof(tiny)) != (ssize_t)sizeof(tiny)) { close(fd); return fail_msg("write trunc"); }
            close(fd);
        }
    }
    if (sv_slqw_open(trunc_path, &mm) != SV_ERR_BAD_BOUNDS) return fail_msg("truncated file not rejected");

    unlink(sym_path);
    unlink(valid_path);
    unlink(bad_magic);
    unlink(bad_res);
    unlink(trunc_path);
    rmdir(dir);
    return 0;
}

static int test_kernels_and_center2(void) {
    /* 1. CPU features probe */
    int feats = sv_cpu_features();
    if (feats < 0) return fail_msg("sv_cpu_features returned negative sentinel on x86_64");

    /* 2. FWHT-64 involution: H64(H64(x)) == x */
    float x64[64], h1[64], h2[64];
    for (int i = 0; i < 64; ++i) x64[i] = sinf(0.17f * (float)(i + 1));
    sv_fwht64_f32_cpu(x64, h1, 1);
    sv_fwht64_f32_cpu(h1, h2, 1);
    for (int i = 0; i < 64; ++i) {
        if (fabsf(x64[i] - h2[i]) > 1e-5f) return fail_msg("FWHT-64 involution failed");
    }

    /* 3. D4_SHIFT256 pack -> fused GEMV vs unpack dot */
    const size_t M = 16, K = 128;
    float *w_ref = (float *)malloc(M * K * sizeof(float));
    uint8_t *w_d4 = (uint8_t *)malloc(M * (K / 64U) * 17U);
    float *x = (float *)malloc(K * sizeof(float));
    float *y_d4 = (float *)malloc(M * sizeof(float));
    for (size_t i = 0; i < M * K; ++i) w_ref[i] = 0.25f * cosf(0.031f * (float)i);
    for (size_t i = 0; i < K; ++i) x[i] = 0.5f * sinf(0.071f * (float)(i + 3));

    if (sv_d4_shift256_pack_cpu(w_ref, w_d4, M * (K / 64U)) != SV_OK) return fail_msg("d4 pack failed");
    if (sv_gemv_d4_shift256_h64_cpu(w_d4, x, y_d4, M, K) != SV_OK) return fail_msg("d4 gemv failed");
    for (size_t r = 0; r < M; ++r) {
        if (!isfinite(y_d4[r])) return fail_msg("d4 gemv non-finite");
    }

    /* 4. E8 + H64 and E8_PLE_OFFLINE + GL(128) fused GEMV + tiled lm_head */
    uint8_t *w_e8 = (uint8_t *)malloc(M * (K / 64U) * 33U);
    for (size_t g = 0; g < M * (K / 64U); ++g) {
        w_e8[g * 33U] = 0x38U; /* positive FP8 scale = 1.0 */
        for (size_t j = 1; j < 33U; ++j) {
            w_e8[g * 33U + j] = (uint8_t)((g * 19U + j * 13U) & 0xFFU);
        }
    }
    float *y_e8 = (float *)malloc(M * sizeof(float));
    if (sv_gemv_e8_h64_cpu(w_e8, x, y_e8, M, K, 1) != SV_OK) return fail_msg("e8 gemv failed");

    /* Identity GL(128) matrix must match E8_PLE_OFFLINE exactly */
    size_t n_heads = K / 128U;
    float *gl_id = (float *)calloc(n_heads * 128U * 128U, sizeof(float));
    for (size_t h = 0; h < n_heads; ++h) {
        for (size_t d = 0; d < 128U; ++d) {
            gl_id[h * 128U * 128U + d * 128U + d] = 1.0f;
        }
    }
    float *y_ple = (float *)malloc(M * sizeof(float));
    float *y_gl = (float *)malloc(M * sizeof(float));
    if (sv_gemv_e8_h64_cpu(w_e8, x, y_ple, M, K, 0) != SV_OK) return fail_msg("e8 ple gemv failed");
    if (sv_gemv_e8_ple_gl128_cpu(w_e8, gl_id, x, y_gl, M, K) != SV_OK) return fail_msg("gl128 gemv failed");
    for (size_t r = 0; r < M; ++r) {
        if (fabsf(y_ple[r] - y_gl[r]) > 1e-5f) return fail_msg("GL(128) identity parity failed");
    }

    /* Tiled lm_head with tile_rows=6 (non-divisible boundary tile test) */
    float *y_tiled = (float *)malloc(M * sizeof(float));
    int32_t argmax = -1;
    float max_l = -1e30f;
    if (sv_tiled_lm_head_cpu(w_e8, SV_CODEC_E8_H64, x, y_tiled, M, K, 6U, &argmax, &max_l) != SV_OK) {
        return fail_msg("tiled lm_head failed");
    }
    for (size_t r = 0; r < M; ++r) {
        if (fabsf(y_tiled[r] - y_e8[r]) > 1e-6f) return fail_msg("tiled lm_head parity failed");
    }
    if (argmax < 0 || (size_t)argmax >= M) return fail_msg("tiled lm_head argmax OOB");

    /* 5. packed_q5 NVFP4 KV pack/unpack + fused sparse attention */
    const size_t T = 16, n_qh = 4, n_kvh = 2, hd = 64, idx_hd = 64, topk = 2;
    float *k_f32 = (float *)malloc(T * n_kvh * hd * sizeof(float));
    float *v_f32 = (float *)malloc(T * n_kvh * hd * sizeof(float));
    float *q_f32 = (float *)malloc(n_qh * hd * sizeof(float));
    float *q_idx = (float *)malloc(idx_hd * sizeof(float));
    float *idx_k_raw = (float *)malloc((T / 4U) * idx_hd * sizeof(float));
    for (size_t i = 0; i < T * n_kvh * hd; ++i) {
        k_f32[i] = 0.6f * sinf(0.11f * (float)i);
        v_f32[i] = 0.4f * cosf(0.13f * (float)i);
    }
    for (size_t i = 0; i < n_qh * hd; ++i) q_f32[i] = 0.3f * sinf(0.19f * (float)(i + 1));
    for (size_t i = 0; i < idx_hd; ++i) q_idx[i] = 0.25f * cosf(0.09f * (float)(i + 2));
    for (size_t i = 0; i < (T / 4U) * idx_hd; ++i) idx_k_raw[i] = 0.5f * sinf(0.07f * (float)(i + 5));

    uint8_t *k_q = (uint8_t *)malloc(T * n_kvh * (hd / 2U));
    uint8_t *k_sc = (uint8_t *)malloc(T * n_kvh * (hd / 16U));
    uint8_t *v_q = (uint8_t *)malloc(T * n_kvh * (hd / 2U));
    uint8_t *v_sc = (uint8_t *)malloc(T * n_kvh * (hd / 16U));
    uint8_t *idx_k_p = (uint8_t *)malloc((T / 4U) * (idx_hd / 64U) * 17U);
    float *k_rec = (float *)malloc(T * n_kvh * hd * sizeof(float));
    float *attn_out = (float *)malloc(n_qh * hd * sizeof(float));
    int32_t sel_blks[2] = {-1, -1};

    if (sv_nvfp4_pack_cpu(k_f32, k_q, k_sc, T * n_kvh, hd) != SV_OK) return fail_msg("nvfp4 pack K");
    if (sv_nvfp4_pack_cpu(v_f32, v_q, v_sc, T * n_kvh, hd) != SV_OK) return fail_msg("nvfp4 pack V");
    if (sv_nvfp4_unpack_cpu(k_q, k_sc, k_rec, T * n_kvh, hd) != SV_OK) return fail_msg("nvfp4 unpack K");
    if (sv_d4_shift256_pack_cpu(idx_k_raw, idx_k_p, (T / 4U) * (idx_hd / 64U)) != SV_OK) return fail_msg("idx pack");
    if (sv_packed_q5_sparse_attn_cpu(
            q_f32, q_idx, idx_k_p, k_q, k_sc, v_q, v_sc, attn_out, sel_blks,
            T, n_qh, n_kvh, hd, idx_hd, topk) != SV_OK) {
        return fail_msg("packed_q5 sparse attn failed");
    }
    for (size_t i = 0; i < n_qh * hd; ++i) {
        if (!isfinite(attn_out[i])) return fail_msg("packed_q5 attn non-finite");
    }

    /* 6. Lean-extracted Center-2 CausalEndocrineGate C11 invariants */
    sv_endocrine_params_t p = {768U, 1024U, 256U, 512U, 64U, 512U, 100U, 200U};
    sv_endocrine_state_t st = {100U, 0U, 50U};
    sv_telemetry_input_t inp_a = {800U, 400U, 100U, 1U, 0U};
    sv_telemetry_input_t inp_b = {800U, 400U, 100U, 1U, 999999U};
    sv_endocrine_step_out_t oa, ob;
    sv_causal_endocrine_step_c11(&p, &st, &inp_a, &oa);
    sv_causal_endocrine_step_c11(&p, &st, &inp_b, &ob);
    if (memcmp(&oa, &ob, sizeof(oa)) != 0) return fail_msg("Center-2 reward isolation violated");

    /* Alarm >= theta must lock g_safe=0, g_plast=0, g_risky=0, lora_delta=0 */
    sv_telemetry_input_t inp_alarm = {900U, 400U, 512U, 1U, 0U};
    sv_endocrine_step_out_t o_al;
    sv_causal_endocrine_step_c11(&p, &st, &inp_alarm, &o_al);
    if (o_al.g_safe != 0U || o_al.g_plast != 0U || o_al.g_risky != 0U || o_al.lora_delta != 0U) {
        return fail_msg("Center-2 alarm lock theorem violated");
    }

    /* DetReduce exact-integer permutation invariance */
    int64_t v1[6] = {1000000000000LL, -999999999999LL, 42LL, -17LL, 500000000000LL, -500000000000LL};
    int64_t v2[6] = {-500000000000LL, 42LL, 1000000000000LL, 500000000000LL, -17LL, -999999999999LL};
    if (sv_detreduce_sum_i64_c11(v1, 6) != sv_detreduce_sum_i64_c11(v2, 6) ||
        sv_detreduce_sum_i64_c11(v1, 6) != 26LL) {
        return fail_msg("DetReduce permutation invariance failed");
    }

    /* 7. New E2E transformer C11 kernels (MXFP8 + NaN guard, RMSNorm, SiLU*mul, RoPE, MoE cold) */
    uint8_t *w_mx = (uint8_t *)malloc(M * (K / 32U) * 33U);
    for (size_t g = 0; g < M * (K / 32U); ++g) {
        w_mx[g * 33U] = 127U; /* UE8M0 = 2^0 = 1.0 */
        for (size_t j = 1; j < 33U; ++j) {
            w_mx[g * 33U + j] = (uint8_t)(0x38U); /* FP8 1.0 */
        }
    }
    float *y_mx = (float *)malloc(M * sizeof(float));
    if (sv_validate_mxfp8_scales_cpu(w_mx, M * (K / 32U)) != SV_OK) return fail_msg("mxfp8 validate failed");
    if (sv_gemv_mxfp8_g32_cpu(w_mx, x, y_mx, M, K) != SV_OK) return fail_msg("mxfp8 gemv failed");
    float sum_x = 0.0f;
    for (size_t i = 0; i < K; ++i) sum_x += x[i];
    for (size_t r = 0; r < M; ++r) {
        if (fabsf(y_mx[r] - sum_x) > 1e-4f) return fail_msg("mxfp8 gemv value mismatch");
    }
    /* NaN scale byte 0xFF must fail closed with SV_ERR_NAN_SCALE */
    w_mx[0] = 255U;
    if (sv_validate_mxfp8_scales_cpu(w_mx, M * (K / 32U)) != SV_ERR_NAN_SCALE) {
        return fail_msg("mxfp8 0xFF NaN scale not rejected");
    }
    if (sv_gemv_mxfp8_g32_cpu(w_mx, x, y_mx, M, K) != SV_ERR_NAN_SCALE) {
        return fail_msg("mxfp8 gemv 0xFF NaN scale not rejected");
    }
    w_mx[0] = 127U;

    /* Row dequant parity against dot product */
    float *dq_mx = (float *)malloc(K * sizeof(float));
    float *dq_d4 = (float *)malloc(K * sizeof(float));
    if (sv_dequant_mxfp8_g32_rows_cpu(w_mx, dq_mx, 1U, K) != SV_OK) return fail_msg("dequant mxfp8 failed");
    if (sv_dequant_d4_shift256_h64_rows_cpu(w_d4, dq_d4, 1U, K) != SV_OK) return fail_msg("dequant d4 failed");
    float dot_d4_chk = 0.0f;
    for (size_t i = 0; i < K; ++i) dot_d4_chk += dq_d4[i] * x[i];
    if (fabsf(dot_d4_chk - y_d4[0]) > 1e-4f) return fail_msg("dequant d4 vs gemv parity failed");

    /* RMSNorm (add_one=1) + SiLU*mul + RoPE */
    float *rn_w = (float *)calloc(K, sizeof(float));
    float *rn_out = (float *)malloc(K * sizeof(float));
    if (sv_rms_norm_cpu(x, rn_w, rn_out, 1U, K, 64U, 1e-6f, 1) != SV_OK) return fail_msg("rms_norm failed");
    float *sm_out = (float *)malloc((K / 2U) * sizeof(float));
    if (sv_silu_mul_chunked_cpu(x, sm_out, 1U, K / 2U) != SV_OK) return fail_msg("silu_mul_chunked failed");
    float *sm_out2 = (float *)malloc((K / 2U) * sizeof(float));
    if (sv_silu_mul_cpu(x, x + K / 2U, sm_out2, K / 2U) != SV_OK) return fail_msg("silu_mul failed");
    for (size_t i = 0; i < K / 2U; ++i) {
        if (fabsf(sm_out[i] - sm_out2[i]) > 1e-6f) return fail_msg("silu_mul parity failed");
    }
    float rp_vec[16];
    float rp_cos[8], rp_sin[8];
    for (int i = 0; i < 16; ++i) rp_vec[i] = (float)(i + 1) * 0.1f;
    for (int i = 0; i < 8; ++i) { rp_cos[i] = 1.0f; rp_sin[i] = 0.0f; }
    if (sv_rope_apply_bh_cpu(rp_vec, rp_cos, rp_sin, 1U, 1U, 1U, 16U, 8U) != SV_OK) return fail_msg("rope failed");
    for (int i = 0; i < 16; ++i) {
        if (fabsf(rp_vec[i] - (float)(i + 1) * 0.1f) > 1e-6f) return fail_msg("rope identity failed");
    }

    /* 8. Codec & overflow regressions: NVFP4 exact division tie-boundary, E5M3 0xFF NaN sentinel,
     *    D4/E8 FP8 NaN scale rejection, and MoE cold bpe/overflow checks */
    float tie_x[16];
    memset(tie_x, 0, sizeof(tie_x));
    tie_x[0] = 9.75f;
    tie_x[1] = 2.84375f;
    uint8_t tie_q[8];
    uint8_t tie_sc[1];
    if (sv_nvfp4_pack_cpu(tie_x, tie_q, tie_sc, 1U, 16U) != SV_OK) {
        return fail_msg("nvfp4 tie-boundary pack failed");
    }
    if (tie_sc[0] != 125U || tie_q[0] != 0x37U) {
        return fail_msg("nvfp4 tie-boundary byte mismatch (expected sc=125, q[0]=0x37)");
    }
    float tie_rec[16];
    tie_sc[0] = 255U;
    if (sv_nvfp4_unpack_cpu(tie_q, tie_sc, tie_rec, 1U, 16U) != SV_ERR_NAN_SCALE) {
        return fail_msg("nvfp4 0xFF NaN scale not rejected");
    }
    /* D4 and E8 FP8 E4M3FN NaN scales (0x7F and 0xFF) must return SV_ERR_NAN_SCALE */
    uint8_t orig_d4_sc = w_d4[0];
    w_d4[0] = 0x7FU;
    if (sv_gemv_d4_shift256_h64_cpu(w_d4, x, y_d4, M, K) != SV_ERR_NAN_SCALE) {
        return fail_msg("d4 0x7F FP8 NaN scale not rejected");
    }
    if (sv_dequant_d4_shift256_h64_rows_cpu(w_d4, dq_d4, 1U, K) != SV_ERR_NAN_SCALE) {
        return fail_msg("d4 dequant 0x7F FP8 NaN scale not rejected");
    }
    w_d4[0] = 0xFFU;
    if (sv_gemv_d4_shift256_h64_cpu(w_d4, x, y_d4, M, K) != SV_ERR_NAN_SCALE) {
        return fail_msg("d4 0xFF FP8 NaN scale not rejected");
    }
    w_d4[0] = orig_d4_sc;
    uint8_t orig_e8_sc = w_e8[0];
    w_e8[0] = 0x7FU;
    if (sv_gemv_e8_h64_cpu(w_e8, x, y_e8, M, K, 1) != SV_ERR_NAN_SCALE) {
        return fail_msg("e8 0x7F FP8 NaN scale not rejected");
    }
    w_e8[0] = 0xFFU;
    if (sv_gemv_e8_h64_cpu(w_e8, x, y_e8, M, K, 1) != SV_ERR_NAN_SCALE) {
        return fail_msg("e8 0xFF FP8 NaN scale not rejected");
    }
    if (sv_validate_fp8_scales_cpu(w_e8, M * (K / 64U), 33U) != SV_ERR_NAN_SCALE) {
        return fail_msg("sv_validate_fp8_scales_cpu e8 0xFF not rejected");
    }
    w_e8[0] = orig_e8_sc;
    if (sv_validate_fp8_scales_cpu(w_e8, M * (K / 64U), 33U) != SV_OK) {
        return fail_msg("sv_validate_fp8_scales_cpu valid e8 failed");
    }
    if (sv_validate_fp8_scales_cpu(w_d4, M * (K / 64U), 17U) != SV_OK) {
        return fail_msg("sv_validate_fp8_scales_cpu valid d4 failed");
    }
    w_d4[0] = 0x7FU;
    if (sv_validate_fp8_scales_cpu(w_d4, M * (K / 64U), 17U) != SV_ERR_NAN_SCALE) {
        return fail_msg("sv_validate_fp8_scales_cpu d4 0x7F not rejected");
    }
    w_d4[0] = orig_d4_sc;
    if (sv_validate_fp8_scales_cpu(w_d4, 1U, 0U) != SV_ERR_INVALID_ARG) {
        return fail_msg("sv_validate_fp8_scales_cpu stride=0 not rejected");
    }

    /* Input finiteness & dequant overflow regressions: NVFP4 pack NaN/+Inf/-Inf -> SV_ERR_NAN_INPUT */
    float nan_in[16];
    for (int i = 0; i < 16; ++i) nan_in[i] = 1.0f;
    nan_in[0] = NAN;
    if (sv_nvfp4_pack_cpu(nan_in, tie_q, tie_sc, 1U, 16U) != SV_ERR_NAN_INPUT) {
        return fail_msg("nvfp4 pack NaN input not rejected with SV_ERR_NAN_INPUT");
    }
    nan_in[0] = 1.0f;
    nan_in[15] = INFINITY;
    if (sv_nvfp4_pack_cpu(nan_in, tie_q, tie_sc, 1U, 16U) != SV_ERR_NAN_INPUT) {
        return fail_msg("nvfp4 pack +Inf input not rejected with SV_ERR_NAN_INPUT");
    }
    nan_in[15] = -INFINITY;
    if (sv_nvfp4_pack_cpu(nan_in, tie_q, tie_sc, 1U, 16U) != SV_ERR_NAN_INPUT) {
        return fail_msg("nvfp4 pack -Inf input not rejected with SV_ERR_NAN_INPUT");
    }
    if (sv_dequant_d4_shift256_h64_rows_cpu(w_d4, dq_d4, SIZE_MAX, 128U) != SV_ERR_OVERFLOW) {
        return fail_msg("dequant d4 n_rows overflow not rejected");
    }
    if (sv_dequant_mxfp8_g32_rows_cpu(w_mx, dq_mx, SIZE_MAX, 64U) != SV_ERR_OVERFLOW) {
        return fail_msg("dequant mxfp8 n_rows overflow not rejected");
    }

    /* MoE cold bpe bounds & overflow checks */
    sv_slqw_mmap_t dummy_mm;
    memset(&dummy_mm, 0, sizeof(dummy_mm));
    dummy_mm.fd = -1;
    int32_t bad_eids[1] = {0};
    float bad_wts[1] = {1.0f};
    float moe_out_chk[64];
    memset(moe_out_chk, 0, sizeof(moe_out_chk));
    if (sv_moe_cold_experts_d4_cpu(&dummy_mm, 0ULL, 16ULL, 0ULL, 16ULL, 1U,
                                   bad_eids, bad_wts, 1U, x, moe_out_chk, 64U, 64U) != SV_ERR_BAD_BOUNDS) {
        return fail_msg("moe cold short bpe not rejected");
    }
    int32_t ovf_eids[1] = {2};
    uint64_t req_gu = 128ULL * 17ULL;
    uint64_t req_dn = 64ULL * 17ULL;
    if (sv_moe_cold_experts_d4_cpu(&dummy_mm, UINT64_MAX - 10ULL, req_gu, 0ULL, req_dn, 4U,
                                   ovf_eids, bad_wts, 1U, x, moe_out_chk, 64U, 64U) != SV_ERR_OVERFLOW) {
        return fail_msg("moe cold uint64 offset overflow not rejected");
    }

    free(w_mx); free(y_mx); free(dq_mx); free(dq_d4); free(rn_w); free(rn_out); free(sm_out); free(sm_out2);
    free(w_ref); free(w_d4); free(x); free(y_d4);
    free(w_e8); free(y_e8); free(gl_id); free(y_ple); free(y_gl); free(y_tiled);
    free(k_f32); free(v_f32); free(q_f32); free(q_idx); free(idx_k_raw);
    free(k_q); free(k_sc); free(v_q); free(v_sc); free(idx_k_p); free(k_rec); free(attn_out);
    return 0;
}

static int build_temp_slqw5_ext(
    const char *path, const uint8_t *payload, size_t payload_len,
    uint32_t family_id, uint32_t attn_mask, uint32_t ssm_kind, uint32_t ffn_act,
    uint32_t n_global_attn_layers, uint32_t n_ssm_layers, uint32_t swa_window, uint32_t global_head_dim) {
    const char *manifest = "{\"schema\":\"sili_vertical_universal.v5\",\"tensors\":[]}";
    size_t mlen = strlen(manifest);
    uint64_t m_off = SV_SLQW_HEADER_SIZE;
    uint64_t p_off = ((m_off + mlen + 63ULL) / 64ULL) * 64ULL;
    size_t total = (size_t)(p_off + payload_len);
    uint8_t *buf = (uint8_t *)calloc(1, total);
    if (buf == NULL) return -1;
    uint32_t m_crc = sv_crc32_ieee((const uint8_t *)manifest, mlen);
    uint32_t p_crc = sv_crc32_ieee(payload, payload_len);
    write_u32_le(buf + 0, SV_SLQW_MAGIC);
    write_u32_le(buf + 4, SV_SLQW_VERSION_V5);
    write_u32_le(buf + 8, SV_SLQW_HEADER_SIZE);
    write_u32_le(buf + 12, 2U);
    write_u32_le(buf + 20, 60U);
    write_u32_le(buf + 24, 5376U);
    write_u32_le(buf + 28, 262144U);
    write_u64_le(buf + 84, m_off);
    write_u64_le(buf + 92, (uint64_t)mlen);
    write_u64_le(buf + 100, p_off);
    write_u64_le(buf + 108, (uint64_t)payload_len);
    write_u32_le(buf + 116, p_crc);
    write_u32_le(buf + 128, m_crc);
    write_u32_le(buf + 164, family_id);
    write_u32_le(buf + 168, attn_mask);
    write_u32_le(buf + 172, ssm_kind);
    write_u32_le(buf + 176, ffn_act);
    write_u32_le(buf + 180, n_global_attn_layers);
    write_u32_le(buf + 184, n_ssm_layers);
    write_u32_le(buf + 188, swa_window);
    write_u32_le(buf + 192, global_head_dim);
    memcpy(buf + m_off, manifest, mlen);
    if (payload_len > 0) memcpy(buf + p_off, payload, payload_len);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) { free(buf); return -1; }
    ssize_t w = write(fd, buf, total);
    close(fd);
    free(buf);
    return (w == (ssize_t)total) ? 0 : -1;
}

static int build_temp_slqw5(
    const char *path, const uint8_t *payload, size_t payload_len,
    uint32_t family_id, uint32_t attn_mask, uint32_t ssm_kind, uint32_t ffn_act) {
    return build_temp_slqw5_ext(
        path, payload, payload_len, family_id, attn_mask, ssm_kind, ffn_act,
        10U, 0U, 1024U, 512U);
}

static int test_v5_container_and_adapters_a1_a4(void) {
    /* 1. .slqw v5 header parse + invalid metadata fail-closed checks */
    char tmpl[] = "/tmp/sv_v5_XXXXXX";
    char *dir = mkdtemp(tmpl);
    if (dir == NULL) return fail_msg("mkdtemp v5 failed");
    char p_ok[256], p_eka1[256], p_bad_fam[256], p_bad_fam11[256], p_bad_res[256];
    char p_bad_mask[256], p_bad_mla_mask[256], p_bad_mla_ghd[256];
    char p_bad_mla_nglob[256], p_bad_lsum[256];
    snprintf(p_ok, sizeof(p_ok), "%s/ok_v5.slqw", dir);
    snprintf(p_eka1, sizeof(p_eka1), "%s/eka1_v5.slqw", dir);
    snprintf(p_bad_fam, sizeof(p_bad_fam), "%s/bad_fam.slqw", dir);
    snprintf(p_bad_fam11, sizeof(p_bad_fam11), "%s/bad_fam11.slqw", dir);
    snprintf(p_bad_res, sizeof(p_bad_res), "%s/bad_res.slqw", dir);
    snprintf(p_bad_mask, sizeof(p_bad_mask), "%s/bad_mask.slqw", dir);
    snprintf(p_bad_mla_mask, sizeof(p_bad_mla_mask), "%s/bad_mla_mask.slqw", dir);
    snprintf(p_bad_mla_ghd, sizeof(p_bad_mla_ghd), "%s/bad_mla_ghd.slqw", dir);
    snprintf(p_bad_mla_nglob, sizeof(p_bad_mla_nglob), "%s/bad_mla_nglob.slqw", dir);
    snprintf(p_bad_lsum, sizeof(p_bad_lsum), "%s/bad_lsum.slqw", dir);
    uint8_t pay[128];
    for (size_t i = 0; i < sizeof(pay); ++i) pay[i] = (uint8_t)(i ^ 0x5AU);
    if (build_temp_slqw5(p_ok, pay, sizeof(pay), SV_FAMILY_GEMMA4_DENSE,
                         SV_ATTN_MASK_GLOBAL | SV_ATTN_MASK_SWA | SV_ATTN_MASK_K_EQ_V,
                         SV_SSM_NONE, SV_ACT_GEGLU) != 0) {
        return fail_msg("build_temp_slqw5 ok failed");
    }
    sv_slqw_mmap_t mm;
    if (sv_slqw_open(p_ok, &mm) != SV_OK) return fail_msg("open v5 failed");
    if (mm.hdr.version != SV_SLQW_VERSION_V5 || mm.hdr.family_id != SV_FAMILY_GEMMA4_DENSE ||
        mm.hdr.ffn_act != SV_ACT_GEGLU || mm.hdr.swa_window != 1024U || mm.hdr.global_head_dim != 512U) {
        sv_slqw_close(&mm);
        return fail_msg("v5 header routing fields mismatch");
    }
    sv_slqw_close(&mm);

    /* EKA-1 A3-MLA + LatentMoE + Mamba-2 (family_id=10, attn_mask=0x25, global_head_dim=320) */
    const uint32_t eka1_mask = SV_ATTN_MASK_GLOBAL | SV_ATTN_MASK_K_EQ_V | SV_ATTN_MASK_MLA;
    if (build_temp_slqw5_ext(p_eka1, pay, sizeof(pay), SV_FAMILY_EKA1_MLA_LATENT_MOE,
                             eka1_mask, SV_SSM_MAMBA2, SV_ACT_SILU, 6U, 23U, 0U, 320U) != 0) {
        return fail_msg("build_temp_slqw5_ext eka1 failed");
    }
    if (sv_slqw_open(p_eka1, &mm) != SV_OK) return fail_msg("open v5 eka1 failed");
    if (mm.hdr.version != SV_SLQW_VERSION_V5 || mm.hdr.family_id != SV_FAMILY_EKA1_MLA_LATENT_MOE ||
        mm.hdr.attn_mask != 0x25U || mm.hdr.ssm_kind != SV_SSM_MAMBA2 || mm.hdr.ffn_act != SV_ACT_SILU ||
        mm.hdr.n_global_attn_layers != 6U || mm.hdr.n_ssm_layers != 23U ||
        mm.hdr.swa_window != 0U || mm.hdr.global_head_dim != 320U) {
        sv_slqw_close(&mm);
        return fail_msg("v5 eka1 header routing fields mismatch");
    }
    sv_slqw_close(&mm);

    if (build_temp_slqw5(p_bad_fam, pay, sizeof(pay), 99U, SV_ATTN_MASK_GLOBAL, SV_SSM_NONE, SV_ACT_SILU) != 0) {
        return fail_msg("build bad_fam failed");
    }
    if (sv_slqw_open(p_bad_fam, &mm) != SV_ERR_BAD_HEADER) return fail_msg("v5 bad family_id not rejected");

    if (build_temp_slqw5(p_bad_fam11, pay, sizeof(pay), 11U, SV_ATTN_MASK_GLOBAL, SV_SSM_NONE, SV_ACT_SILU) != 0) {
        return fail_msg("build bad_fam11 failed");
    }
    if (sv_slqw_open(p_bad_fam11, &mm) != SV_ERR_BAD_HEADER) return fail_msg("v5 family_id=11 (> SV_FAMILY_MAX=10) not rejected");

    if (build_temp_slqw5(p_bad_res, pay, sizeof(pay), SV_FAMILY_NEMOTRON_H_MOE, SV_ATTN_MASK_GLOBAL, SV_SSM_MAMBA2, SV_ACT_RELU2) != 0) {
        return fail_msg("build bad_res v5 failed");
    }
    {
        int fd = open(p_bad_res, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        uint8_t one = 1U;
        if (fd < 0 || pwrite(fd, &one, 1, 200) != 1) { if (fd >= 0) close(fd); return fail_msg("pwrite v5 bad_res"); }
        close(fd);
    }
    if (sv_slqw_open(p_bad_res, &mm) != SV_ERR_BAD_HEADER) return fail_msg("v5 nonzero reserved byte not rejected");

    /* Undefined bit 6 (0x40) in attn_mask must fail closed */
    if (build_temp_slqw5(p_bad_mask, pay, sizeof(pay), SV_FAMILY_GEMMA4_DENSE, 0x40U, SV_SSM_NONE, SV_ACT_GEGLU) != 0) {
        return fail_msg("build bad_mask v5 failed");
    }
    if (sv_slqw_open(p_bad_mask, &mm) != SV_ERR_BAD_HEADER) return fail_msg("v5 attn_mask bit6 (0x40) not rejected");

    /* MLA archive missing K_EQ_V bit (0x21 = 33 instead of 0x25 = 37) must fail closed */
    if (build_temp_slqw5_ext(p_bad_mla_mask, pay, sizeof(pay), SV_FAMILY_EKA1_MLA_LATENT_MOE,
                             SV_ATTN_MASK_GLOBAL | SV_ATTN_MASK_MLA, SV_SSM_MAMBA2, SV_ACT_SILU,
                             6U, 23U, 0U, 320U) != 0) {
        return fail_msg("build bad_mla_mask v5 failed");
    }
    if (sv_slqw_open(p_bad_mla_mask, &mm) != SV_ERR_BAD_HEADER) return fail_msg("v5 MLA attn_mask=0x21 (missing K_EQ_V) not rejected");

    /* MLA archive with zero global_head_dim must fail closed */
    if (build_temp_slqw5_ext(p_bad_mla_ghd, pay, sizeof(pay), SV_FAMILY_EKA1_MLA_LATENT_MOE,
                             eka1_mask, SV_SSM_MAMBA2, SV_ACT_SILU, 6U, 23U, 0U, 0U) != 0) {
        return fail_msg("build bad_mla_ghd v5 failed");
    }
    if (sv_slqw_open(p_bad_mla_ghd, &mm) != SV_ERR_BAD_HEADER) return fail_msg("v5 MLA global_head_dim=0 not rejected");

    /* MLA archive with zero n_global_attn_layers must fail closed */
    if (build_temp_slqw5_ext(p_bad_mla_nglob, pay, sizeof(pay), SV_FAMILY_EKA1_MLA_LATENT_MOE,
                             eka1_mask, SV_SSM_MAMBA2, SV_ACT_SILU, 0U, 23U, 0U, 320U) != 0) {
        return fail_msg("build bad_mla_nglob v5 failed");
    }
    if (sv_slqw_open(p_bad_mla_nglob, &mm) != SV_ERR_BAD_HEADER) return fail_msg("v5 MLA n_global_attn_layers=0 not rejected");

    /* Cross-family layer sum n_global + n_ssm > num_layers (60) must fail closed */
    if (build_temp_slqw5_ext(p_bad_lsum, pay, sizeof(pay), SV_FAMILY_GOEDEL_GDN_DENSE,
                             SV_ATTN_MASK_GLOBAL, SV_SSM_GDN, SV_ACT_SILU, 20U, 45U, 0U, 256U) != 0) {
        return fail_msg("build bad_lsum v5 failed");
    }
    if (sv_slqw_open(p_bad_lsum, &mm) != SV_ERR_BAD_HEADER) return fail_msg("v5 n_global+n_ssm > num_layers not rejected");

    unlink(p_ok); unlink(p_eka1); unlink(p_bad_fam); unlink(p_bad_fam11);
    unlink(p_bad_res); unlink(p_bad_mask); unlink(p_bad_mla_mask); unlink(p_bad_mla_ghd);
    unlink(p_bad_mla_nglob); unlink(p_bad_lsum); rmdir(dir);

    /* 2. Adapter A1: GeGLU, ReLU^2, ClampedSwiGLU, Logit Softcap + NaN/param guards */
    float g[4] = {-2.0f, 0.0f, 1.5f, 10.0f};
    float u[4] = {1.0f, 2.0f, -1.0f, 12.0f};
    float b[4] = {0.25f, -0.5f, 0.0f, 0.5f};
    float o[4];
    if (sv_geglu_mul_cpu(g, u, o, 4U) != SV_OK || !isfinite(o[0])) return fail_msg("A1 geglu failed");
    if (sv_relu2_cpu(g, o, 4U) != SV_OK || fabsf(o[0]) > 1e-6f || fabsf(o[2] - 2.25f) > 1e-5f) return fail_msg("A1 relu2 failed");
    if (sv_clamped_swiglu_cpu(g, u, b, b, o, 1U, 4U, 1.702f, 7.0f) != SV_OK) return fail_msg("A1 clamped_swiglu failed");
    if (sv_logit_softcap_cpu(g, o, 4U, 20.0f) != SV_OK || fabsf(o[3] - 20.0f * tanhf(0.5f)) > 1e-5f) return fail_msg("A1 softcap failed");
    if (sv_logit_softcap_cpu(g, o, 4U, 0.0f) != SV_ERR_INVALID_ARG) return fail_msg("A1 softcap cap=0 not rejected");
    float bad_nan[4] = {1.0f, NAN, 0.0f, 0.0f};
    if (sv_geglu_mul_cpu(bad_nan, u, o, 4U) != SV_ERR_NAN_INPUT) return fail_msg("A1 geglu NaN not rejected");
    if (sv_relu2_cpu(bad_nan, o, 4U) != SV_ERR_NAN_INPUT) return fail_msg("A1 relu2 NaN not rejected");
    if (sv_clamped_swiglu_cpu(bad_nan, u, NULL, NULL, o, 1U, 4U, 1.702f, 7.0f) != SV_ERR_NAN_INPUT) return fail_msg("A1 cswiglu NaN not rejected");
    if (sv_logit_softcap_cpu(bad_nan, o, 4U, 20.0f) != SV_ERR_NAN_INPUT) return fail_msg("A1 softcap NaN not rejected");

    /* 3. Adapter A2: Mamba-2 diagonal-decay SSM step + stability & non-mutation checks */
    float m2_x[8] = {0.5f, -0.25f, 0.3f, 0.1f, -0.4f, 0.2f, 0.7f, -0.6f};
    float m2_b[8] = {0.1f, 0.2f, -0.1f, 0.3f, -0.2f, 0.15f, 0.25f, -0.05f};
    float m2_c[8] = {0.4f, -0.3f, 0.2f, 0.1f, 0.5f, -0.4f, 0.1f, 0.2f};
    float m2_dt[4] = {0.05f, 0.10f, 0.02f, 0.08f};
    float m2_a[4] = {-1.0f, -2.0f, -0.5f, -1.5f};
    float m2_d[4] = {1.0f, 0.5f, 0.25f, 0.75f};
    float m2_st[32];
    memset(m2_st, 0, sizeof(m2_st));
    float m2_out[8];
    if (sv_mamba2_recurrent_step_cpu(m2_x, m2_b, m2_c, m2_dt, m2_a, m2_d, m2_st, m2_out, 1U, 4U, 2U, 2U, 4U) != SV_OK) {
        return fail_msg("A2 mamba2 valid step failed");
    }
    float st_snap = m2_st[0];
    float bad_a[4] = {-1.0f, +0.1f, -0.5f, -1.5f};
    if (sv_mamba2_recurrent_step_cpu(m2_x, m2_b, m2_c, m2_dt, bad_a, m2_d, m2_st, m2_out, 1U, 4U, 2U, 2U, 4U) != SV_ERR_UNSTABLE_DECAY) {
        return fail_msg("A2 positive A not rejected");
    }
    if (m2_st[0] != st_snap) return fail_msg("A2 failed step mutated state");
    float bad_dt[4] = {-0.01f, 0.1f, 0.1f, 0.1f};
    if (sv_mamba2_recurrent_step_cpu(m2_x, m2_b, m2_c, bad_dt, m2_a, m2_d, m2_st, m2_out, 1U, 4U, 2U, 2U, 4U) != SV_ERR_UNSTABLE_DECAY) {
        return fail_msg("A2 negative dt not rejected");
    }
    /* Mid-loop FP32 overflow must fail closed with ZERO partial state or out mutation */
    {
        float ov_x[2] = {1.0f, 1e30f};
        float ov_b[2] = {1.0f, 1e20f};
        float ov_c[2] = {1.0f, 1.0f};
        float ov_dt[1] = {1.0f};
        float ov_a[1] = {-1.0f};
        float ov_st[4] = {2.0f, 3.0f, 4.0f, 5.0f};
        float ov_out[2] = {-7.0f, -8.0f};
        if (sv_mamba2_recurrent_step_cpu(ov_x, ov_b, ov_c, ov_dt, ov_a, NULL, ov_st, ov_out, 1U, 1U, 1U, 2U, 2U) != SV_ERR_NAN_INPUT) {
            return fail_msg("A2 mid-loop overflow not rejected");
        }
        if (ov_st[0] != 2.0f || ov_st[1] != 3.0f || ov_st[2] != 4.0f || ov_st[3] != 5.0f || ov_out[0] != -7.0f || ov_out[1] != -8.0f) {
            return fail_msg("A2 mid-loop overflow partially mutated state/out");
        }
        /* Output accumulator overflow check */
        float acc_x[1] = {0.0f};
        float acc_b[2] = {0.0f, 0.0f};
        float acc_c[2] = {1e20f, 1e20f};
        float acc_st[2] = {1e20f, 1e20f};
        float acc_out[1] = {-9.0f};
        if (sv_mamba2_recurrent_step_cpu(acc_x, acc_b, acc_c, ov_dt, ov_a, NULL, acc_st, acc_out, 1U, 1U, 1U, 1U, 2U) != SV_ERR_NAN_INPUT) {
            return fail_msg("A2 acc overflow not rejected");
        }
        if (acc_st[0] != 1e20f || acc_st[1] != 1e20f || acc_out[0] != -9.0f) {
            return fail_msg("A2 acc overflow mutated state/out");
        }
        /* Deterministic priority: -18 (NaN) always beats -19 (unstable decay) */
        float mix_x[2] = {1.0f, NAN};
        float mix_a[1] = {+1.0f};
        if (sv_mamba2_recurrent_step_cpu(mix_x, ov_b, ov_c, ov_dt, mix_a, NULL, ov_st, ov_out, 1U, 1U, 1U, 2U, 2U) != SV_ERR_NAN_INPUT) {
            return fail_msg("A2 NaN-before-decay priority failed");
        }
    }

    /* 4. Adapter A3: NoPE rot_dim=0 + SWA ring-buffer + k_eq_v + k_bias + attn_sink + softcap */
    float nope_v[16];
    for (int i = 0; i < 16; ++i) nope_v[i] = (float)i * 0.25f;
    if (sv_rope_apply_bh_cpu(nope_v, NULL, NULL, 1U, 1U, 1U, 16U, 0U) != SV_OK) return fail_msg("A3 NoPE rot_dim=0 failed");
    for (int i = 0; i < 16; ++i) {
        if (nope_v[i] != (float)i * 0.25f) return fail_msg("A3 NoPE mutated input");
    }
    const size_t hd3 = 32U, cap3 = 4U;
    float q3[2 * 32], k3_raw[4 * 32], kb3[32], sinks3[2] = {0.5f, -0.25f}, rpb3[2 * 4], out3[2 * 32];
    for (size_t i = 0; i < 2 * hd3; ++i) q3[i] = 0.2f * sinf(0.17f * (float)(i + 1));
    for (size_t i = 0; i < cap3 * hd3; ++i) k3_raw[i] = 0.4f * cosf(0.13f * (float)(i + 2));
    for (size_t i = 0; i < hd3; ++i) kb3[i] = (i & 1U) ? 2.0f : -2.0f;
    for (size_t i = 0; i < 8U; ++i) rpb3[i] = -0.1f * (float)i;
    uint8_t kq3[4 * 16], ksc3[4 * 2];
    if (sv_nvfp4_pack_cpu(k3_raw, kq3, ksc3, cap3, hd3) != SV_OK) return fail_msg("A3 nvfp4 pack failed");
    if (sv_nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, NULL, NULL, kb3, sinks3, rpb3, out3,
            2U, 1U, hd3, 2U, 4U, cap3, 1, 1.0f / sqrtf((float)hd3), 20.0f) != SV_OK) {
        return fail_msg("A3 gqa_v5 k_eq_v + SWA ring + sink failed");
    }
    for (size_t i = 0; i < 2 * hd3; ++i) {
        if (!isfinite(out3[i])) return fail_msg("A3 gqa_v5 non-finite output");
    }
    ksc3[0] = 255U;
    if (sv_nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, NULL, NULL, kb3, sinks3, rpb3, out3,
            2U, 1U, hd3, 2U, 4U, cap3, 1, 0.25f, 0.0f) != SV_ERR_NAN_SCALE) {
        return fail_msg("A3 0xFF scale not rejected");
    }
    /* seq_len > kv_ring_cap when kv_ring_cap > 0 must fail closed */
    ksc3[0] = 120U;
    if (sv_nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, NULL, NULL, kb3, sinks3, NULL, out3,
            2U, 1U, hd3, 0U, cap3 + 1U, cap3, 1, 0.25f, 0.0f) != SV_ERR_INVALID_ARG) {
        return fail_msg("A3 seq_len > kv_ring_cap not rejected");
    }
    /* Non-finite attention logit overflow & late-head NaN scale fail closed with ZERO out mutation */
    {
        float big_rpb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 3e38f, 0.0f, 0.0f, 0.0f};
        float big_q[2 * 32];
        for (size_t i = 0; i < hd3; ++i) big_q[i] = q3[i];
        for (size_t i = hd3; i < 2 * hd3; ++i) big_q[i] = 1e37f;
        for (size_t i = 0; i < 2 * hd3; ++i) out3[i] = -7.25f;
        if (sv_nvfp4_gqa_v5_decode_cpu(
                big_q, kq3, ksc3, NULL, NULL, NULL, NULL, big_rpb, out3,
                2U, 1U, hd3, 0U, 1U, cap3, 1, 1e10f, 0.0f) != SV_ERR_NAN_INPUT) {
            return fail_msg("A3 non-finite logit overflow not rejected");
        }
        for (size_t i = 0; i < 2 * hd3; ++i) {
            if (out3[i] != -7.25f) return fail_msg("A3 late-head logit overflow mutated out");
        }
        /* Late-step NaN scale must not mutate out either */
        uint8_t ksc_save = ksc3[cap3 * 2U - 1U];
        ksc3[cap3 * 2U - 1U] = 255U;
        if (sv_nvfp4_gqa_v5_decode_cpu(
                q3, kq3, ksc3, NULL, NULL, kb3, sinks3, rpb3, out3,
                2U, 1U, hd3, 2U, 4U, cap3, 1, 0.25f, 0.0f) != SV_ERR_NAN_SCALE) {
            return fail_msg("A3 late-step 0xFF scale not rejected");
        }
        ksc3[cap3 * 2U - 1U] = ksc_save;
        for (size_t i = 0; i < 2 * hd3; ++i) {
            if (out3[i] != -7.25f) return fail_msg("A3 late-step 0xFF scale mutated out");
        }
    }

    /* 5. Adapter A4: D4/4D4*+H64 (1.5625 bpw, 25B/128) & D4_SHIFT256_H128 (2.0625 bpw, 33B/128) */
    const size_t M4 = 8U, K4 = 256U;
    float *w4 = (float *)malloc(M4 * K4 * sizeof(float));
    float *x4 = (float *)malloc(K4 * sizeof(float));
    uint8_t *p4s = (uint8_t *)malloc(M4 * (K4 / 128U) * 25U);
    uint8_t *p4h = (uint8_t *)malloc(M4 * (K4 / 128U) * 33U);
    float *dq4 = (float *)malloc(K4 * sizeof(float));
    float *y4s = (float *)malloc(M4 * sizeof(float));
    float *y4h = (float *)malloc(M4 * sizeof(float));
    for (size_t i = 0; i < M4 * K4; ++i) w4[i] = 0.3f * sinf(0.023f * (float)(i + 1));
    for (size_t i = 0; i < K4; ++i) x4[i] = 0.4f * cosf(0.041f * (float)(i + 3));
    if (sv_d4_4d4star_pack_cpu(w4, p4s, M4 * (K4 / 128U)) != SV_OK) return fail_msg("A4 d4star pack failed");
    if (sv_dequant_d4_4d4star_h64_rows_cpu(p4s, dq4, 1U, K4) != SV_OK) return fail_msg("A4 d4star dequant failed");
    if (sv_gemv_d4_4d4star_h64_cpu(p4s, x4, y4s, M4, K4) != SV_OK) return fail_msg("A4 d4star gemv failed");
    float dot4 = 0.0f;
    for (size_t i = 0; i < K4; ++i) dot4 += dq4[i] * x4[i];
    if (fabsf(dot4 - y4s[0]) > 1e-4f) return fail_msg("A4 d4star dequant vs gemv parity failed");
    if (sv_d4_shift256_h128_pack_cpu(w4, p4h, M4 * (K4 / 128U)) != SV_OK) return fail_msg("A4 d4h128 pack failed");
    if (sv_gemv_d4_shift256_h128_cpu(p4h, x4, y4h, M4, K4) != SV_OK) return fail_msg("A4 d4h128 gemv failed");
    uint8_t save_sc = p4s[(M4 - 1U) * (K4 / 128U) * 25U];
    p4s[(M4 - 1U) * (K4 / 128U) * 25U] = 0x7FU;
    for (size_t i = 0; i < M4; ++i) y4s[i] = -6.5f;
    if (sv_gemv_d4_4d4star_h64_cpu(p4s, x4, y4s, M4, K4) != SV_ERR_NAN_SCALE) return fail_msg("A4 d4star late-row 0x7F not rejected");
    for (size_t i = 0; i < M4; ++i) {
        if (y4s[i] != -6.5f) return fail_msg("A4 d4star late-row 0x7F mutated y");
    }
    p4s[(M4 - 1U) * (K4 / 128U) * 25U] = save_sc;
    save_sc = p4s[25U];
    p4s[25U] = 0x7FU;
    for (size_t i = 0; i < K4; ++i) dq4[i] = -5.5f;
    if (sv_dequant_d4_4d4star_h64_rows_cpu(p4s, dq4, 1U, K4) != SV_ERR_NAN_SCALE) return fail_msg("A4 d4star deq late-grp 0x7F not rejected");
    for (size_t i = 0; i < K4; ++i) {
        if (dq4[i] != -5.5f) return fail_msg("A4 d4star deq late-grp 0x7F mutated dst");
    }
    p4s[25U] = save_sc;
    if (sv_dequant_d4_4d4star_h64_rows_cpu(p4s, dq4, SIZE_MAX, K4) != SV_ERR_OVERFLOW) return fail_msg("A4 d4star overflow not rejected");
    /* malloc byte-size multiplication overflow guards in A4 CPU GEMV/GEMM */
    {
        size_t big_k = ((SIZE_MAX / sizeof(float)) + 128U) & ~(size_t)127U;
        if (sv_gemv_d4_4d4star_h64_cpu(p4s, x4, y4s, 1U, big_k) != SV_ERR_OVERFLOW) return fail_msg("A4 d4star gemv K overflow not rejected");
        if (sv_gemm_d4_4d4star_h64_cpu(p4s, x4, y4s, 4U, 1U, (SIZE_MAX / 8U) & ~(size_t)127U) != SV_ERR_OVERFLOW) return fail_msg("A4 d4star gemm B*K*4 overflow not rejected");
        if (sv_gemv_d4_shift256_h128_cpu(p4h, x4, y4h, 1U, big_k) != SV_ERR_OVERFLOW) return fail_msg("A4 d4h128 gemv K overflow not rejected");
    }
    w4[0] = NAN;
    if (sv_d4_4d4star_pack_cpu(w4, p4s, 1U) != SV_ERR_NAN_INPUT) return fail_msg("A4 d4star pack NaN not rejected");
    if (sv_d4_shift256_h128_pack_cpu(w4, p4h, 1U) != SV_ERR_NAN_INPUT) return fail_msg("A4 d4h128 pack NaN not rejected");
    p4h[(M4 - 1U) * (K4 / 128U) * 33U] = 0xFFU;
    for (size_t i = 0; i < M4; ++i) y4h[i] = -4.25f;
    if (sv_gemv_d4_shift256_h128_cpu(p4h, x4, y4h, M4, K4) != SV_ERR_NAN_SCALE) return fail_msg("A4 d4h128 late-row 0xFF not rejected");
    for (size_t i = 0; i < M4; ++i) {
        if (y4h[i] != -4.25f) return fail_msg("A4 d4h128 late-row 0xFF mutated y");
    }
    free(w4); free(x4); free(p4s); free(p4h); free(dq4); free(y4s); free(y4h);
    return 0;
}

int main(void) {
    if (test_slqw_mmap_and_neg_controls() != 0) return 1;
    if (test_kernels_and_center2() != 0) return 1;
    if (test_v5_container_and_adapters_a1_a4() != 0) return 1;
    printf("PASS: test_sili_vertical (slqw v4/v5 + neg controls + E8/D4/GL128/packed_q5 + A1..A4 + Center-2)\n");
    return 0;
}
