/* SPDX-License-Identifier: Apache-2.0 */
#ifndef SILI_VERTICAL_H
#define SILI_VERTICAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact .slqw v4/v5 binary constants (bit-compatible with SiliQwen-4 v4 container) */
#define SV_SLQW_MAGIC          0x534C5157U /* "SLQW" */
#define SV_SLQW_VERSION_V4     4U
#define SV_SLQW_VERSION_V5     5U
#define SV_SLQW_V4_HEADER_SIZE 256U
#define SV_SLQW_HEADER_SIZE    256U
#define SV_SLQW_MAX_JSON_BYTES (64ULL * 1024ULL * 1024ULL)
#define SV_SLQW_MAX_FILE_BYTES (32ULL * 1024ULL * 1024ULL * 1024ULL)

/* Codec IDs */
#define SV_CODEC_D4_4D4STAR_H64   1U
#define SV_CODEC_D4_4D4_H64       2U
#define SV_CODEC_E8_H64           3U
#define SV_CODEC_MXFP8_G32        4U
#define SV_CODEC_FP32_RAW         5U
#define SV_CODEC_INT64_RAW        6U
#define SV_CODEC_E8_PLE_OFFLINE   7U
#define SV_CODEC_D4_SHIFT256_H64  8U
#define SV_CODEC_D4_SHIFT256_H128 9U

/* .slqw v5 universal routing metadata constants */
#define SV_FAMILY_QWEN4_MOE          1U
#define SV_FAMILY_GEMMA4_DENSE       2U
#define SV_FAMILY_GEMMA4_MOE         3U
#define SV_FAMILY_GPT_OSS_MOE        4U
#define SV_FAMILY_MUSE_GLIMMER_DENSE 5U
#define SV_FAMILY_MISTRAL_DENSE      6U
#define SV_FAMILY_NEMOTRON_H_MOE     7U
#define SV_FAMILY_INKLING2_LOOP_MOE   8U
#define SV_FAMILY_GOEDEL_GDN_DENSE    9U
#define SV_FAMILY_EKA1_MLA_LATENT_MOE 10U
#define SV_FAMILY_MAX                 10U

#define SV_ATTN_MASK_GLOBAL     (1U << 0)
#define SV_ATTN_MASK_SWA        (1U << 1)
#define SV_ATTN_MASK_K_EQ_V     (1U << 2)
#define SV_ATTN_MASK_KBIAS_SINK (1U << 3)
#define SV_ATTN_MASK_NOPE       (1U << 4)
#define SV_ATTN_MASK_MLA        (1U << 5)
#define SV_ATTN_MASK_VALID      0x3FU

#define SV_SSM_NONE   0U
#define SV_SSM_GDN    1U
#define SV_SSM_MAMBA2 2U

#define SV_ACT_SILU           1U
#define SV_ACT_GEGLU          2U
#define SV_ACT_RELU2          3U
#define SV_ACT_CLAMPED_SWIGLU 4U

/* Structured error codes (0 = OK, negative = fail-closed error) */
#define SV_OK                    0
#define SV_ERR_INVALID_ARG      -1
#define SV_ERR_OPEN_FAILED      -2
#define SV_ERR_NOT_REGULAR      -3
#define SV_ERR_SYMLINK          -4
#define SV_ERR_OVERFLOW         -5
#define SV_ERR_BAD_MAGIC        -6
#define SV_ERR_BAD_VERSION      -7
#define SV_ERR_BAD_HEADER       -8
#define SV_ERR_BAD_BOUNDS       -9
#define SV_ERR_BAD_CRC32        -10
#define SV_ERR_MMAP_FAILED      -11
#define SV_ERR_ADVISE_FAILED    -12
#define SV_ERR_ALLOC_FAILED     -13
#define SV_ERR_CUDA_UNAVAILABLE -14
#define SV_ERR_CUDA_RUNTIME     -15
#define SV_ERR_DIM_MISMATCH     -16
#define SV_ERR_NAN_SCALE        -17
#define SV_ERR_NAN_INPUT        -18
#define SV_ERR_UNSTABLE_DECAY   -19

/* CPU feature bitmask (returns -1 on sentinel/probe failure) */
#define SV_CPU_FEAT_AVX2   (1 << 0)
#define SV_CPU_FEAT_FMA    (1 << 1)
#define SV_CPU_FEAT_AVX512 (1 << 2)

typedef struct sv_slqw_header_t {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t sku_id;
    uint32_t flags;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t moe_intermediate_size;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t ple_layer_idx;
    uint32_t ple_num_heads;
    uint32_t ple_head_dim;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
    uint32_t routed_vram_experts;
    uint32_t routed_cpu_experts;
    uint32_t num_tensors;
    uint64_t manifest_offset;
    uint64_t manifest_bytes;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    uint32_t payload_crc32;
    uint32_t iris_step_fmix32;
    uint32_t iris_full_fmix32;
    uint32_t manifest_crc32;
    uint8_t  payload_sha256[32];
    /* .slqw v5 universal routing metadata (bytes 164..195; zeroed for v4) */
    uint32_t family_id;
    uint32_t attn_mask;
    uint32_t ssm_kind;
    uint32_t ffn_act;
    uint32_t n_global_attn_layers;
    uint32_t n_ssm_layers;
    uint32_t swa_window;
    uint32_t global_head_dim;
} sv_slqw_header_t;

typedef struct sv_slqw_mmap_t {
    int              fd;
    uint8_t         *base;
    uint64_t         file_size;
    sv_slqw_header_t hdr;
} sv_slqw_mmap_t;

/* Center-2 Lean 4.36.0 CausalEndocrineGate exact integer ABI (Q = 1024, 0 floats) */
typedef struct sv_endocrine_params_t {
    uint32_t decay_alpha;
    uint32_t h_max;
    uint32_t b_min;
    uint32_t alarm_theta;
    uint32_t rho_step;
    uint32_t rho_max;
    uint32_t c_base;
    uint32_t c_safe;
} sv_endocrine_params_t;

typedef struct sv_endocrine_state_t {
    uint32_t h_tonic;
    uint32_t h_phasic;
    uint32_t lora_norm;
} sv_endocrine_state_t;

typedef struct sv_telemetry_input_t {
    uint32_t surprise;
    uint32_t headroom;
    uint32_t alarm;
    uint32_t req_pathway;
    uint32_t center1_reward; /* Explicitly ignored by Center-2 (Theorem 4 isolation) */
} sv_telemetry_input_t;

typedef struct sv_endocrine_step_out_t {
    sv_endocrine_state_t next_state;
    uint32_t             g_somatic;
    uint32_t             g_safe;
    uint32_t             g_plast;
    uint32_t             g_risky;
    uint32_t             lora_delta;
} sv_endocrine_step_out_t;

/* --- Hardware feature & CRC/IRIS utilities --- */
int      sv_cpu_features(void);
int      sv_cuda_available(void);
uint32_t sv_crc32_ieee(const uint8_t *data, size_t len);
uint32_t sv_iris_fmix32(uint32_t h);

/* --- Safe .slqw v4 mmap reader & Linux page-cache hooks --- */
int sv_slqw_open(const char *path, sv_slqw_mmap_t *out);
void sv_slqw_close(sv_slqw_mmap_t *m);
int sv_slqw_verify_payload_crc32(const sv_slqw_mmap_t *m);
int sv_slqw_prefetch_range(const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length);
int sv_slqw_drop_page_cache(const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length);
const uint8_t *sv_slqw_slice_ptr(const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length);
int sv_slqw_touch_pages_sum(const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length, uint64_t *out_checksum);

/* --- C11 AVX2/FMA fused quantized kernels (zero full-matrix materialization) --- */
void sv_fwht64_f32_cpu(const float *x_in, float *x_out, size_t n_blocks);
int  sv_gl128_transform_f32_cpu(const float *gl_mats, const float *x_in, float *x_out, size_t n_heads);

int sv_gemv_d4_shift256_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K);
int sv_gemv_e8_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K, int apply_h64);
int sv_gemv_e8_ple_gl128_cpu(
    const uint8_t *w_packed, const float *gl_mats, const float *x, float *y, size_t M, size_t K);
int sv_tiled_lm_head_cpu(
    const uint8_t *w_packed, uint32_t codec_id, const float *x,
    float *y_logits, size_t V, size_t K, size_t tile_rows,
    int32_t *out_argmax, float *out_max_logit);

/* --- C11 AVX2/FMA packed_q5 (5,845 B/tok) KV pack/unpack & fused sparse attention --- */
int sv_nvfp4_pack_cpu(const float *x, uint8_t *q_u8, uint8_t *sc_u8, size_t n_vecs, size_t hd);
int sv_nvfp4_unpack_cpu(const uint8_t *q_u8, const uint8_t *sc_u8, float *out, size_t n_vecs, size_t hd);
int sv_d4_shift256_pack_cpu(const float *x, uint8_t *out_packed, size_t n_groups64);
int sv_packed_q5_sparse_attn_cpu(
    const float *q,             /* [n_q_heads, hd] */
    const float *q_idx,         /* [idx_hd] (multiple of 64) */
    const uint8_t *idx_k_blk4,  /* [n_blk, (idx_hd/64)*17] D4_SHIFT256+H64 */
    const uint8_t *k_q,         /* [T, n_kv_heads, hd/2] NVFP4 */
    const uint8_t *k_sc,        /* [T, n_kv_heads, hd/16] uE5M3 */
    const uint8_t *v_q,         /* [T, n_kv_heads, hd/2] NVFP4 */
    const uint8_t *v_sc,        /* [T, n_kv_heads, hd/16] uE5M3 */
    float *out,                 /* [n_q_heads, hd] */
    int32_t *selected_blocks,   /* [top_k_blocks] optional out (may be NULL) */
    size_t T,
    size_t n_q_heads,
    size_t n_kv_heads,
    size_t hd,
    size_t idx_hd,
    size_t top_k_blocks);

/* --- Center-2 Branchless Lean-Extracted C11 Gate & Exact-Int DetReduce --- */
void sv_causal_endocrine_step_c11(
    const sv_endocrine_params_t *p,
    const sv_endocrine_state_t *st,
    const sv_telemetry_input_t *inp,
    sv_endocrine_step_out_t *out);

/* Two's-complement mod-2^64 DetReduce sum (0-bit permutation invariance across any ordering).
 * Matches exact mathematical Z whenever sum(vals) lies in [INT64_MIN, INT64_MAX]. */
int64_t sv_detreduce_sum_i64_c11(const int64_t *vals, size_t n);

/* --- CUDA Ampere sm_86 fused kernels (graceful SV_ERR_CUDA_UNAVAILABLE if built CPU-only) --- */
int sv_gemv_d4_shift256_h64_cuda(
    const uint8_t *w_packed_host, const float *x_host, float *y_host,
    size_t M, size_t K, int iters, double *out_kernel_ms);
int sv_gemv_e8_h64_cuda(
    const uint8_t *w_packed_host, const float *x_host, float *y_host,
    size_t M, size_t K, int apply_h64, int iters, double *out_kernel_ms);
int sv_gemv_e8_ple_gl128_cuda(
    const uint8_t *w_packed_host, const float *gl_mats_host, const float *x_host, float *y_host,
    size_t M, size_t K, int iters, double *out_kernel_ms);
int sv_tiled_lm_head_cuda(
    const uint8_t *w_packed_host, uint32_t codec_id, const float *x_host,
    float *y_logits_host, size_t V, size_t K, size_t tile_rows,
    int32_t *out_argmax, float *out_max_logit, int iters, double *out_kernel_ms);
int sv_packed_q5_sparse_attn_cuda(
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
    double *out_kernel_ms);

/* Bounded compute soak kernel on GPU (returns kernel_ms; caller checks NVML temp < 85C) */
int sv_cuda_soak_burst(size_t n_elems, int inner_iters, double *out_ms);

/* Query CUDA free/total bytes & clean device context reset.
 * WARNING: sv_cuda_reset() invokes cudaDeviceReset() on the active device and
 * must ONLY be called after all foreign/PyTorch CUDA contexts have been torn down. */
int sv_cuda_mem_info(uint64_t *free_bytes, uint64_t *total_bytes);
int sv_cuda_reset(void);

/* --- End-to-End .slqw v4 Transformer C11 CPU Kernels (AVX2/FMA + OpenMP) --- */
int sv_validate_mxfp8_scales_cpu(const uint8_t *w_packed, size_t n_groups);
int sv_validate_fp8_scales_cpu(const uint8_t *w_packed, size_t n_groups, size_t group_stride);
int sv_gemv_mxfp8_g32_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K);
int sv_gemm_mxfp8_g32_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t B, size_t M, size_t K);
int sv_gemm_e8_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t B, size_t M, size_t K, int apply_h64);
int sv_gemm_d4_shift256_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t B, size_t M, size_t K);
int sv_dequant_mxfp8_g32_rows_cpu(
    const uint8_t *src, float *dst, size_t n_rows, size_t cols);
int sv_dequant_d4_shift256_h64_rows_cpu(
    const uint8_t *src, float *dst, size_t n_rows, size_t cols);
int sv_gather_embed_mxfp8_cpu(
    const sv_slqw_mmap_t *m, uint64_t table_offset, size_t vocab_size, size_t dim,
    const int64_t *token_ids, size_t n_tokens, float *out);
int sv_gather_ple_d4_cpu(
    const sv_slqw_mmap_t *m, const uint64_t *shard_offsets, size_t n_shards,
    size_t rows_per_shard, size_t total_rows, size_t head_dim,
    const int64_t *row_ids, size_t n_rows, float *out);
int sv_rms_norm_cpu(
    const float *x, const float *weight, float *out,
    size_t n_rows, size_t dim, size_t group_size, float eps, int add_one);
int sv_silu_mul_cpu(const float *gate, const float *up, float *out, size_t n);
int sv_silu_mul_chunked_cpu(const float *gate_up, float *out, size_t n_rows, size_t interm);
int sv_rope_apply_bh_cpu(
    float *x, const float *cos_tab, const float *sin_tab,
    size_t B, size_t H, size_t S, size_t head_dim, size_t rot_dim);
int sv_moe_cold_experts_d4_cpu(
    const sv_slqw_mmap_t *m,
    uint64_t gu_base_off, uint64_t gu_bpe,
    uint64_t dn_base_off, uint64_t dn_bpe,
    size_t num_experts_total,
    const int32_t *expert_ids, const float *expert_weights, size_t n_experts,
    const float *x_in, float *out_accum, size_t hdim, size_t interm);
int sv_moe_single_expert_batch_d4_cpu(
    const sv_slqw_mmap_t *m,
    uint64_t gu_off, uint64_t gu_bpe,
    uint64_t dn_off, uint64_t dn_bpe,
    const float *x_batch, const float *weights_batch, float *out_batch,
    size_t n_tok, size_t hdim, size_t interm);

/* --- End-to-End .slqw v4 Zero-Copy Device-Pointer CUDA sm_86 Kernels --- */
int sv_cuda_memcpy_h2d_from_mmap(
    const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length,
    uint64_t dst_devptr, int drop_page_cache);
int sv_cuda_fwht64_devptr(
    uint64_t x_in_dp, uint64_t x_out_dp, size_t n_blocks, uint64_t stream_ptr);
int sv_cuda_gemm_e8_on_xrot_devptr(
    uint64_t w_packed_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr);
int sv_cuda_linear_e8_h64_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, int apply_h64, uint64_t stream_ptr);
int sv_cuda_linear_d4_shift256_h64_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr);
int sv_cuda_linear_mxfp8_g32_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr);
int sv_cuda_tiled_lm_head_devptr(
    uint64_t w_packed_dp, uint32_t codec_id, uint64_t x_dp, uint64_t x_rot_dp,
    uint64_t y_logits_dp, size_t V, size_t K, size_t tile_rows, uint64_t stream_ptr);
int sv_cuda_rms_norm_devptr(
    uint64_t x_dp, uint64_t weight_dp, uint64_t out_dp,
    size_t n_rows, size_t dim, size_t group_size, float eps, int add_one, uint64_t stream_ptr);
int sv_cuda_silu_mul_devptr(
    uint64_t gate_dp, uint64_t up_dp, uint64_t out_dp, size_t n, uint64_t stream_ptr);
int sv_cuda_silu_mul_chunked_devptr(
    uint64_t gate_up_dp, uint64_t out_dp, size_t n_rows, size_t interm, uint64_t stream_ptr);
int sv_cuda_rope_apply_bh_devptr(
    uint64_t x_dp, uint64_t cos_dp, uint64_t sin_dp,
    size_t B, size_t H, size_t S, size_t head_dim, size_t rot_dim, uint64_t stream_ptr);
int sv_cuda_gdn_recurrent_step_devptr(
    uint64_t q_dp, uint64_t k_dp, uint64_t v_dp, uint64_t g_dp, uint64_t beta_dp,
    uint64_t state_dp, uint64_t out_dp,
    size_t B, size_t nk, size_t nv, size_t dk, size_t dv, uint64_t stream_ptr);
int sv_cuda_moe_hot_dispatch_d4_devptr(
    uint64_t hot_gu_dp, uint64_t hot_dn_dp,
    uint64_t gu_bpe, uint64_t dn_bpe,
    const int32_t *hot_slots, const float *hot_weights, size_t n_hot, size_t n_hot_slots,
    uint64_t x_rot_dp, uint64_t scratch_gu_dp, uint64_t scratch_h_dp, uint64_t scratch_hrot_dp,
    uint64_t out_dp, size_t hdim, size_t interm, uint64_t stream_ptr);
int sv_cuda_nvfp4_pack_devptr(
    uint64_t x_dp, uint64_t q_u8_dp, uint64_t sc_u8_dp,
    size_t n_vecs, size_t hd, uint64_t stream_ptr);
int sv_cuda_nvfp4_gqa_decode_devptr(
    uint64_t q_dp, uint64_t k_q_dp, uint64_t k_sc_dp, uint64_t v_q_dp, uint64_t v_sc_dp,
    uint64_t sel_blocks_dp, uint64_t out_dp,
    size_t n_q_heads, size_t n_kv_heads, size_t hd,
    size_t k_sel_blocks, size_t tail_start, size_t tail_len, uint64_t stream_ptr);

/* --- .slqw v5 Universal Adapters A1..A4 (C11 CPU + CUDA sm_86 <= 48 regs, 0 spill) --- */
/* A1: GeGLU (gelu_pytorch_tanh), ReLU^2, ClampedSwiGLU (+optional bias), Logit Softcap */
int sv_geglu_mul_cpu(const float *gate, const float *up, float *out, size_t n);
int sv_relu2_cpu(const float *x, float *out, size_t n);
int sv_clamped_swiglu_cpu(
    const float *gate, const float *up, const float *gate_bias, const float *up_bias,
    float *out, size_t n_rows, size_t interm, float alpha, float limit);
int sv_logit_softcap_cpu(const float *x, float *out, size_t n, float cap);
int sv_cuda_geglu_mul_devptr(
    uint64_t gate_dp, uint64_t up_dp, uint64_t out_dp, size_t n, uint64_t stream_ptr);
int sv_cuda_relu2_devptr(
    uint64_t x_dp, uint64_t out_dp, size_t n, uint64_t stream_ptr);
int sv_cuda_clamped_swiglu_devptr(
    uint64_t gate_dp, uint64_t up_dp, uint64_t gate_bias_dp, uint64_t up_bias_dp,
    uint64_t out_dp, size_t n_rows, size_t interm, float alpha, float limit, uint64_t stream_ptr);
int sv_cuda_logit_softcap_devptr(
    uint64_t x_dp, uint64_t out_dp, size_t n, float cap, uint64_t stream_ptr);

/* A2: Mamba-2 diagonal-decay FP32 SSM recurrent step ([B, H, D, N], fail-closed A<=0, dt>=0) */
int sv_mamba2_recurrent_step_cpu(
    const float *x, const float *b_in, const float *c_in,
    const float *dt, const float *a_diag, const float *d_skip,
    float *state, float *out,
    size_t B, size_t H, size_t ng, size_t D, size_t N);
int sv_cuda_mamba2_recurrent_step_devptr(
    uint64_t x_dp, uint64_t b_dp, uint64_t c_dp,
    uint64_t dt_dp, uint64_t a_dp, uint64_t d_skip_dp,
    uint64_t state_dp, uint64_t out_dp,
    size_t B, size_t H, size_t ng, size_t D, size_t N, uint64_t stream_ptr);

/* A3: Universal NVFP4 GQA v5 decode (SWA ring-buffer, k_eq_v, 0-bpw k_bias, attn_sink, rel_pos_bias, softcap) */
int sv_nvfp4_gqa_v5_decode_cpu(
    const float *q,
    const uint8_t *k_q, const uint8_t *k_sc,
    const uint8_t *v_q, const uint8_t *v_sc,
    const float *k_bias, const float *attn_sinks, const float *rel_pos_bias,
    float *out,
    size_t n_q_heads, size_t n_kv_heads, size_t hd,
    size_t start_pos, size_t seq_len, size_t kv_ring_cap,
    int k_eq_v, float attn_scale, float logit_softcap);
int sv_cuda_nvfp4_gqa_v5_decode_devptr(
    uint64_t q_dp,
    uint64_t k_q_dp, uint64_t k_sc_dp,
    uint64_t v_q_dp, uint64_t v_sc_dp,
    uint64_t k_bias_dp, uint64_t attn_sinks_dp, uint64_t rel_pos_bias_dp,
    uint64_t out_dp,
    size_t n_q_heads, size_t n_kv_heads, size_t hd,
    size_t start_pos, size_t seq_len, size_t kv_ring_cap,
    int k_eq_v, float attn_scale, float logit_softcap, uint64_t stream_ptr);

/* A4: D4/4D4*+H64 (1.5625 bpw, 25 B / 128 weights) & D4_SHIFT256_H128 (2.0625 bpw, 33 B / 128 weights) */
int sv_d4_4d4star_pack_cpu(const float *x, uint8_t *out_packed, size_t n_groups128);
int sv_dequant_d4_4d4star_h64_rows_cpu(const uint8_t *src, float *dst, size_t n_rows, size_t cols);
int sv_gemv_d4_4d4star_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K);
int sv_gemm_d4_4d4star_h64_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t B, size_t M, size_t K);
int sv_d4_shift256_h128_pack_cpu(const float *x, uint8_t *out_packed, size_t n_groups128);
int sv_gemv_d4_shift256_h128_cpu(
    const uint8_t *w_packed, const float *x, float *y, size_t M, size_t K);
int sv_cuda_linear_d4_4d4star_h64_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr);
int sv_cuda_linear_d4_shift256_h128_devptr(
    uint64_t w_packed_dp, uint64_t x_dp, uint64_t x_rot_dp, uint64_t y_dp,
    size_t B, size_t M, size_t K, uint64_t stream_ptr);

#ifdef __cplusplus
}
#endif

#endif /* SILI_VERTICAL_H */
