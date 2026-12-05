#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-first deterministic verification suite for sili-vertical (3x -I compatible, 0 bare asserts).

Covers:
  1. Exact numerical parity (max_abs_err <= 1e-4) of C11 AVX2 fused kernels vs pure-Python reference
     (E8+H64, E8_PLE_OFFLINE+GL(128), D4_SHIFT256+H64, packed_q5 5,845 B/tok sparse attention,
     8192-row tiled lm_head).
  2. Center-2 CausalEndocrineGate C11 vs Python/Lean exact integer parity (0 discrepancy) +
     Theorem 4 reward isolation + Theorem 6 alarm lock.
  3. A3_SomaticCenter2 monotonic majflt prefetch scaling & zero-chatter thermal/power ramp-down.
  4. Exact-integer DetReduce permutation invariance (24 permutations, 0-bit drift) +
     OrthTriad Pre-Quench D3 + Cumulative Anchor Rollback closing ker(D3) = deg <= 2 solo ramp!
  5. Honest EMA/Simplex MoE routing (explicitly rejecting QSI).
  6. Tensor-Tile IC graph compilation: ERA zero-cost pruning (0 launches) & deterministic order.
  7. Synthetic 3-Pass Cold/Warm/Soaked telemetry regime classification (100% accuracy across all 4 regimes).
  8. >= 10 domain-valid negative controls hitting named fail-closed error codes.
"""
from __future__ import annotations

from array import array
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
from typing import Any, Callable, Sequence
import zlib

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_BENCH_DIR = _REPO_ROOT / "bench"
for _p in (_SRC_DIR, _BENCH_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench_cold_warm_laptop import (  # noqa: E402
    REGIME_COMPUTE_BW_BOUND,
    REGIME_FILE_BACKED_WARMUP,
    REGIME_PYTHON_DISPATCH_BOUND,
    REGIME_THERMAL_POWER_THROTTLE,
    classify_bottleneck_regime,
)
from bench_e2e_slqw4_3pass import (  # noqa: E402
    run_e2e_3pass_benchmark,
    verify_archive_sha256_prefix,
)
from sili_vertical.center2_runtime import (  # noqa: E402
    DELTA_W_CTX_SLOT_BYTES,
    NVML_THROTTLE_SW_POWER_CAP,
    NVML_THROTTLE_SW_THERMAL,
    EmaSimplexMoERouter,
    NvmlSample,
    NvmlTelemetryMonitor,
    OrthTriadShield,
    SomaticCenter2Controller,
    causal_endocrine_step_py,
    read_linux_process_proprioception,
)
from sili_vertical.codecs_ref import (  # noqa: E402
    ATTN_MASK_GLOBAL,
    ATTN_MASK_K_EQ_V,
    ATTN_MASK_KBIAS_SINK,
    ATTN_MASK_MLA,
    ATTN_MASK_NOPE,
    ATTN_MASK_SWA,
    BANNED_OPERATORS,
    CODEC_D4_4D4STAR_H64,
    CODEC_D4_SHIFT256_H64,
    CODEC_D4_SHIFT256_H128,
    CODEC_E8_H64,
    CODEC_FP32_RAW,
    CODEC_INT64_RAW,
    CODEC_MXFP8_G32,
    FAMILY_IDS,
    FFN_ACT_IDS,
    FP8_E4M3FN_LUT,
    PACKED_Q5_BYTES_PER_TOK_10L,
    QWEN4_ARCH,
    SLQW_VERSION_V5,
    SSM_KIND_IDS,
    SiliVerticalError,
    canonical_json_bytes,
    clamped_swiglu_py,
    compute_packed_q5_bytes_per_tok,
    geglu_mul_py,
    gemv_d4_4d4star_h64_py,
    gemv_d4_shift256_h64_py,
    gemv_d4_shift256_h128_py,
    gemv_e8_h64_py,
    gemv_e8_ple_gl128_py,
    load_json_strict_bytes,
    logit_softcap_py,
    mamba2_recurrent_step_py,
    nvfp4_gqa_v5_decode_py,
    nvfp4_pack_py,
    nvfp4_unpack_py,
    pack_d4_4d4star_h64_py,
    pack_d4_shift256_h64_py,
    pack_d4_shift256_h128_py,
    pack_e8_h64_py,
    pack_mxfp8_g32_py,
    packed_q5_sparse_attn_py,
    parse_slqw4_header_py,
    parse_slqw_header_py,
    relu2_py,
    require,
    require_finite_float,
    validate_no_banned_operators,
    write_slqw4_archive_py,
    write_slqw5_archive_py,
    write_slqw5_from_payload_file_py,
)
from sili_vertical import eka1_adapter as eka1_ad  # noqa: E402
from sili_vertical.native_bridge import NativeEngine  # noqa: E402
from sili_vertical.v5_hf_packer import (  # noqa: E402
    CORE8F_BUDGET_CAP_USD,
    ENERGY_DISCLAIMER_VERBATIM,
    FULL10_BUDGET_CAP_USD,
    FULL11_BUDGET_CAP_USD,
    HF_JOB_PRICE_PER_HR,
    MAX_SAFETENSORS_SHARD_BYTES,
    MAX_SLQW_ARCHIVE_BYTES,
    PHASE1_FAMILIES,
    PHASE1_HARD_BUDGET_CAP_USD,
    STAGE2_CODEC_MIN_SQNR_DB,
    _STRIP_PREFIXES,
    CrossShardScaleResolver,
    _assert_cuda_guard_if_gpu_job,
    _can_use_torch_safetensors,
    _dequant_slqw_entry_from_fd,
    _dequant_slqw_entry_torch_from_fd,
    _iter_safetensors_streaming,
    _pack_mxfp8_g32_py,
    _quantize_tensor_bytes,
    _resolve_hf_hub_cache_path,
    _select_codec_for_tensor,
    _verify_slqw_manifest_integrity,
    build_hf_job_command,
    build_v5_routing_fields,
    compute_cost_summary,
    compute_exact_budget,
    evaluate_stage2_sqnr_gate,
    expand_plan_command_argv,
    extract_config_arch_fields,
    launch_hf_jobs_batch,
    main as v5_packer_main,
    pack_tensor_vectorized_torch,
    parse_hf_job_id,
    parse_hf_job_stage,
    parse_hf_jobs_ps_active_ids,
    render_hf_model_card,
    resolve_slug_or_family,
    run_live_pack,
    run_live_stage2_verify,
    scan_dir_release_hygiene,
    spec_exact_cost_usd,
    spec_stage_timeout_minutes,
    validate_license_inheritance,
    validate_lora_sidecar_contract,
    verify_slqw_file_streaming,
)
from sili_vertical.slqw4_native_runtime import (  # noqa: E402
    Slqw4NativeRuntime,
    Slqw5ArchiveLoader,
    _checked_block_topk,
    _checked_greedy_argmax,
    _checked_moe_router_topk,
    build_synthetic_slqw4_model,
    reference_greedy_decode_slqw4_py,
)
from sili_vertical.tensor_tile_ic import (  # noqa: E402
    NODE_CON,
    NODE_DUP,
    NODE_ERA,
    TensorTileICGraph,
    TileNode,
)


def _max_abs_err(a: Sequence[float], b: Sequence[float]) -> float:
    require(len(a) == len(b) and len(a) > 0, "ERR_LEN", "vector length mismatch")
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def _expect_error(code_prefix: str, fn: Callable[[], Any]) -> str:
    try:
        fn()
    except SiliVerticalError as exc:
        require(
            exc.code.startswith(code_prefix),
            "NEG_WRONG_CODE",
            f"expected error prefix {code_prefix!r}, got {exc.code!r}: {exc.message}",
        )
        return exc.code
    raise SiliVerticalError("NEG_NO_RAISE", f"expected SiliVerticalError({code_prefix!r}) but call succeeded")


def test_c11_kernel_parity(engine: NativeEngine) -> dict[str, Any]:
    rng = random.Random(1337)
    M, K = 12, 256
    x = array("f", (rng.uniform(-0.4, 0.4) for _ in range(K)))

    # 1. D4_SHIFT256 + H64 pack & fused GEMV parity
    w_raw = array("f", (rng.uniform(-0.3, 0.3) for _ in range(M * K)))
    w_d4_c11 = engine.d4_shift256_pack_cpu(w_raw, M * (K // 64))
    w_d4_py = b"".join(pack_d4_shift256_h64_py(w_raw[g * 64 : (g + 1) * 64]) for g in range(M * (K // 64)))
    require(w_d4_c11 == w_d4_py, "D4_PACK_BIT_PARITY", "C11 D4_SHIFT256 pack must match Python byte-for-byte")
    y_d4_py = gemv_d4_shift256_h64_py(w_d4_c11, x, M, K)
    y_d4_c11 = engine.gemv_d4_shift256_h64_cpu(w_d4_c11, x, M, K)
    err_d4 = _max_abs_err(y_d4_py, y_d4_c11)
    require(err_d4 <= 1e-4, "PARITY_D4", f"D4 max_abs_err={err_d4}")

    # 2. E8 + H64 fused GEMV parity
    n_grp = M * (K // 64)
    w_e8 = bytearray(n_grp * 33)
    for g in range(n_grp):
        w_e8[g * 33] = 0x24 + (g % 25)
        for j in range(1, 33):
            w_e8[g * 33 + j] = rng.randrange(0, 256)
    w_e8_b = bytes(w_e8)
    y_e8_py = gemv_e8_h64_py(w_e8_b, x, M, K, apply_h64=True)
    y_e8_c11 = engine.gemv_e8_h64_cpu(w_e8_b, x, M, K, apply_h64=True)
    err_e8 = _max_abs_err(y_e8_py, y_e8_c11)
    require(err_e8 <= 1e-4, "PARITY_E8", f"E8 max_abs_err={err_e8}")

    # 3. E8_PLE_OFFLINE + GL(128) fused GEMV parity
    n_heads = K // 128
    gl_mats = array("f", [0.0]) * (n_heads * 128 * 128)
    for h in range(n_heads):
        base = h * 16384
        for r in range(128):
            for c in range(128):
                gl_mats[base + r * 128 + c] = (1.0 if r == c else 0.0) + rng.uniform(-0.05, 0.05)
    y_gl_py = gemv_e8_ple_gl128_py(w_e8_b, gl_mats, x, M, K)
    y_gl_c11 = engine.gemv_e8_ple_gl128_cpu(w_e8_b, gl_mats, x, M, K)
    err_gl = _max_abs_err(y_gl_py, y_gl_c11)
    require(err_gl <= 1e-4, "PARITY_GL128", f"GL128 max_abs_err={err_gl}")

    # 4. Tiled lm_head (non-multiple tile_rows=5 boundary check)
    y_tile, argmax_t, _ = engine.tiled_lm_head_cpu(w_e8_b, CODEC_E8_H64, x, M, K, tile_rows=5, return_logits=True)
    require(y_tile is not None, "TILE_NONE", "tiled logits must not be None")
    err_tile = _max_abs_err(y_e8_py, y_tile)
    require(err_tile <= 1e-4, "PARITY_TILE", f"tiled lm_head max_abs_err={err_tile}")
    py_argmax = max(range(M), key=lambda i: y_e8_py[i])
    require(argmax_t == py_argmax, "TILE_ARGMAX", f"argmax mismatch {argmax_t} != {py_argmax}")

    # 5. packed_q5 (5,845 B/tok exact) NVFP4 pack/unpack + fused sparse attention parity
    bpt = compute_packed_q5_bytes_per_tok()
    require(bpt["packed_q5_bytes_per_tok"] == PACKED_Q5_BYTES_PER_TOK_10L, "BPT_EXACT", str(bpt))
    T, n_qh, n_kvh, hd, idx_hd, topk = 32, 8, 2, 64, 128, 4
    q_v = array("f", (rng.uniform(-0.3, 0.3) for _ in range(n_qh * hd)))
    q_idx = array("f", (rng.uniform(-0.3, 0.3) for _ in range(idx_hd)))
    k_raw = array("f", (rng.uniform(-0.5, 0.5) for _ in range(T * n_kvh * hd)))
    v_raw = array("f", (rng.uniform(-0.5, 0.5) for _ in range(T * n_kvh * hd)))
    idx_raw = array("f", (rng.uniform(-0.4, 0.4) for _ in range((T // 4) * idx_hd)))

    kq_c, ksc_c = engine.nvfp4_pack_cpu(k_raw, T * n_kvh, hd)
    kq_p, ksc_p = nvfp4_pack_py(k_raw, hd)
    require(kq_c == kq_p and ksc_c == ksc_p, "NVFP4_PACK_BIT_PARITY", "NVFP4 pack mismatch")
    # explicit tie-boundary & extreme-scale exact-byte parity regression
    tie_vec = array("f", [9.75, 2.84375, -2.84375, 0.0] + [0.0] * 12)
    tq_c, tsc_c = engine.nvfp4_pack_cpu(tie_vec, 1, 16)
    tq_p, tsc_p = nvfp4_pack_py(tie_vec, 16)
    require(
        tq_c == tq_p and tsc_c == tsc_p and tsc_c == bytes([125]) and tq_c[0] == 0x37,
        "NVFP4_TIE_BOUNDARY_PARITY",
        f"tie-boundary mismatch c=({tq_c.hex()},{tsc_c.hex()}) py=({tq_p.hex()},{tsc_p.hex()})",
    )
    ext_vec = array("f", [1e6, -1e6] + [0.0] * 14)
    eq_c, esc_c = engine.nvfp4_pack_cpu(ext_vec, 1, 16)
    eq_p, esc_p = nvfp4_pack_py(ext_vec, 16)
    require(
        eq_c == eq_p and esc_c == esc_p and esc_c == bytes([254]),
        "NVFP4_EXTREME_CLAMP_PARITY",
        f"extreme clamp mismatch c={esc_c.hex()} py={esc_p.hex()}",
    )
    k_rec_c = engine.nvfp4_unpack_cpu(kq_c, ksc_c, T * n_kvh, hd)
    k_rec_p = nvfp4_unpack_py(kq_p, ksc_p, T * n_kvh, hd)
    require(_max_abs_err(k_rec_c, k_rec_p) <= 1e-6, "NVFP4_UNPACK_PARITY", "NVFP4 unpack mismatch")

    vq_c, vsc_c = engine.nvfp4_pack_cpu(v_raw, T * n_kvh, hd)
    idx_p = engine.d4_shift256_pack_cpu(idx_raw, (T // 4) * (idx_hd // 64))
    o_py, sel_py = packed_q5_sparse_attn_py(q_v, q_idx, idx_p, kq_c, ksc_c, vq_c, vsc_c, T, n_qh, n_kvh, hd, idx_hd, topk)
    o_c11, sel_c11 = engine.packed_q5_sparse_attn_cpu(
        q_v, q_idx, idx_p, kq_c, ksc_c, vq_c, vsc_c,
        T=T, n_q_heads=n_qh, n_kv_heads=n_kvh, hd=hd, idx_hd=idx_hd, top_k_blocks=topk,
    )
    require(sel_py == sel_c11, "Q5_SEL_PARITY", f"selected blocks {sel_py} != {sel_c11}")
    err_q5 = _max_abs_err(o_py, o_c11)
    require(err_q5 <= 1e-4, "PARITY_Q5", f"packed_q5 sparse attn max_abs_err={err_q5}")

    return {
        "d4_shift256_err": round(err_d4, 9),
        "e8_h64_err": round(err_e8, 9),
        "e8_ple_gl128_err": round(err_gl, 9),
        "tiled_lm_head_err": round(err_tile, 9),
        "packed_q5_attn_err": round(err_q5, 9),
        "packed_q5_bytes_per_tok": bpt["packed_q5_bytes_per_tok"],
        "nvfp4_tie_boundary_byte_exact": True,
    }


def test_center2_somatic_orthtriad_and_ic(engine: NativeEngine) -> dict[str, Any]:
    # 1. Lean CausalEndocrineGate vs C11 exhaustive randomized integer parity (200 steps)
    rng = random.Random(2026)
    params = {
        "decay_alpha": 768,
        "h_max": 1024,
        "b_min": 256,
        "alarm_theta": 512,
        "rho_step": 64,
        "rho_max": 512,
        "c_base": 100,
        "c_safe": 200,
    }
    st = {"h_tonic": 0, "h_phasic": 0, "lora_norm": 0}
    discrepancies = 0
    for _ in range(200):
        inp = {
            "surprise": rng.randint(0, 1400),
            "headroom": rng.randint(0, 1024),
            "alarm": rng.randint(0, 1024),
            "req_pathway": rng.randint(0, 1),
            "center1_reward": rng.randint(0, 1_000_000),
        }
        o_py = causal_endocrine_step_py(params, st, inp)
        o_c11 = engine.causal_endocrine_step_c11(params, st, inp)
        if o_py != o_c11:
            discrepancies += 1
        # Theorem 4 reward isolation: changing center1_reward must produce identical output
        inp2 = dict(inp)
        inp2["center1_reward"] = 0
        require(engine.causal_endocrine_step_c11(params, st, inp2) == o_c11, "THM4_REWARD_LEAK", "reward leaked")
        st = {"h_tonic": o_c11["h_tonic"], "h_phasic": o_c11["h_phasic"], "lora_norm": o_c11["lora_norm"]}
    # decay_alpha > 1024 clamps identically across Lean/C11/Python
    p_hi_alpha = dict(params, decay_alpha=2048)
    inp_hi = {"surprise": 500, "headroom": 512, "alarm": 0, "req_pathway": 1, "center1_reward": 99}
    st_hi = {"h_tonic": 777, "h_phasic": 100, "lora_norm": 10}
    require(
        causal_endocrine_step_py(p_hi_alpha, st_hi, inp_hi) == engine.causal_endocrine_step_c11(p_hi_alpha, st_hi, inp_hi),
        "C2_ALPHA_CLAMP_PARITY",
        "decay_alpha > 1024 parity mismatch",
    )
    require(discrepancies == 0, "LEAN_C11_PARITY", f"discrepancies={discrepancies}")

    # 2. DetReduce 24-permutation invariance (0-bit drift in C11 & Python)
    vals4 = [10**12, -10**12 + 13, 500_000_000_000, -500_000_000_000 + 29]
    ref_sum = 42
    for perm in itertools.permutations(vals4):
        s_c11 = engine.detreduce_sum_i64(perm)
        require(s_c11 == ref_sum, "DETREDUCE_DRIFT", f"perm={perm} gave {s_c11}")

    # 3. OrthTriad Cumulative Anchor Rollback closes ker(Delta^3) = deg <= 2 solo stealth ramp!
    # A quadratic ramp f(t) = 15 * t + 2 * t^2 has exact Delta^3 == 0 on every step,
    # so D^3 alone cannot see it; Cumulative Anchor Rollback MUST catch and roll back to 0 escape!
    shield = OrthTriadShield(d3_threshold_q=250, anchor_cap_q=450, tap_mode="pre_quench_exogenous")
    max_committed_drift = 0
    for t in range(1, 25):
        # Increment of quadratic polynomial 15*t + 2*t^2: f(t) - f(t-1) = 15 + 2*(2t - 1)
        step_inc = 15 + 2 * (2 * t - 1)
        res = shield.step([step_inc], curl_alarm_q=0)
        max_committed_drift = max(max_committed_drift, int(res["committed_anchor_drift_q"]))
    require(shield.rollbacks_triggered >= 1, "ANCHOR_NO_ROLLBACK", "quadratic stealth ramp was not rolled back")
    require(max_committed_drift <= 450, "ANCHOR_ESCAPE", f"drift {max_committed_drift} exceeded cap 450")

    # 4. A3_SomaticCenter2: monotonic majflt prefetch rise + zero-chatter throttle ramp-down
    ctrl = SomaticCenter2Controller(baseline_sm_mhz=1545.0, min_prefetch_pages=64, max_prefetch_pages=4096)
    # c11_parity_exact must be None when native_engine is not provided, True when verified
    r_no_eng = ctrl.step_somatic(majflt_delta=0, gpu_sm_mhz=1545.0, gpu_temp_c=60, throttle_mask=0, native_engine=None)
    require(r_no_eng["c11_parity_exact"] is None, "C2_PARITY_HONEST", f"expected None, got {r_no_eng['c11_parity_exact']}")
    h0 = ctrl.prefetch_horizon_pages
    r1 = ctrl.step_somatic(majflt_delta=120, gpu_sm_mhz=1545.0, gpu_temp_c=60, throttle_mask=0, native_engine=engine)
    require(r1["c11_parity_exact"] is True, "C2_PARITY_VERIFIED", "expected True with native_engine")
    r2 = ctrl.step_somatic(majflt_delta=250, gpu_sm_mhz=1545.0, gpu_temp_c=62, throttle_mask=0, native_engine=engine)
    require(h0 < r1["prefetch_horizon_pages"] < r2["prefetch_horizon_pages"], "SOMATIC_PREFETCH_MONO", "prefetch not monotonic")

    # Trigger active SW_THERMAL | SW_POWER_CAP throttle for 4 steps -> smooth ramp-down, 0 chatter!
    scales = []
    for _ in range(4):
        rt = ctrl.step_somatic(
            majflt_delta=0,
            gpu_sm_mhz=1120.0,
            gpu_temp_c=81,
            throttle_mask=(NVML_THROTTLE_SW_THERMAL | NVML_THROTTLE_SW_POWER_CAP),
            native_engine=engine,
        )
        scales.append(rt["optional_loop_scale"])
    require(scales[0] >= scales[-1] and scales[-1] < 1.0, "SOMATIC_SCALE_DOWN", f"scales={scales}")
    require(ctrl._scale_direction_changes == 0, "SOMATIC_CHATTER", f"chatter={ctrl._scale_direction_changes}")
    require(ctrl.delta_w_slot.slot_bytes == DELTA_W_CTX_SLOT_BYTES, "DW_SLOT_SIZE", "slot != 5.5 MiB")
    require(ctrl.delta_w_slot.total_double_buffer_bytes == 2 * DELTA_W_CTX_SLOT_BYTES, "DW_DB_SIZE", "db != 11 MiB")

    # 5. Honest EMA/Simplex MoE router (NOT QSI)
    router = EmaSimplexMoERouter(num_experts=16, top_k=4, policy="ema_simplex")
    chosen, probs = router.route([0.1 * i for i in range(16)])
    require(len(chosen) == 4 and abs(sum(probs) - 1.0) < 1e-9, "MOE_SIMPLEX", "router simplex sum != 1")

    # 6. Tensor-Tile IC: ERA zero-cost pruning (Theorem 9: 0 launches for closed optional/risky branches)
    launched_ops: list[str] = []
    g = TensorTileICGraph()
    g.add_node(TileNode("prefix", NODE_DUP, "DUP_SHARED", pathway="base", est_flops=0))
    g.add_node(
        TileNode("base_qsa", NODE_CON, "QSA_SPARSE_ATTN", deps=("prefix",), pathway="base", est_flops=1000,
                 kernel_fn=lambda _: launched_ops.append("base_qsa"))
    )
    g.add_node(
        TileNode("opt_ple", NODE_CON, "PLE_GL128_E8", deps=("prefix",), pathway="optional", est_flops=5000,
                 kernel_fn=lambda _: launched_ops.append("opt_ple"))
    )
    g.add_node(
        TileNode("risky_branch", NODE_CON, "MOE_EXPERT_D4", deps=("opt_ple",), pathway="risky", est_flops=9000,
                 kernel_fn=lambda _: launched_ops.append("risky_branch"))
    )
    g.add_node(TileNode("dead_era", NODE_ERA, "ERA_PRUNE", deps=(), pathway="base", est_flops=777))
    g.add_node(
        TileNode("downstream_of_era", NODE_CON, "TILED_LM_HEAD", deps=("dead_era",), pathway="base", est_flops=8000,
                 kernel_fn=lambda _: launched_ops.append("downstream_of_era"))
    )

    out_closed = g.execute(g_somatic=0, g_safe=1)
    require(launched_ops == ["base_qsa"], "IC_ERA_ZERO_LAUNCH", f"unexpected launches: {launched_ops}")
    require("opt_ple" in out_closed["era_pruned_nodes"] and "risky_branch" in out_closed["era_pruned_nodes"], "IC_ERA_PROP", "missing pruned nodes")
    require("downstream_of_era" in out_closed["era_pruned_nodes"], "IC_ERA_TRANSITIVE", "ERA did not propagate")
    require(out_closed["era_pruned_flops_saved"] == 5000 + 9000 + 777 + 8000, "IC_ERA_FLOPS", "wrong pruned flops")

    # 7. Live Linux proprioception smoke
    proc_snap = read_linux_process_proprioception()
    require(proc_snap.vm_rss_kib > 0, "PROC_RSS", "expected positive VmRSS from /proc/self/status")

    return {
        "lean_c11_discrepancies": discrepancies,
        "detreduce_24_perms_exact": True,
        "quadratic_ramp_rollbacks": shield.rollbacks_triggered,
        "quadratic_ramp_max_committed_drift_q": max_committed_drift,
        "somatic_chatter_count": ctrl._scale_direction_changes,
        "ic_closed_pathway_launches": len(launched_ops) - 1,  # 0 closed pathway launches
    }


def test_synthetic_three_pass_classifier() -> dict[str, Any]:
    """Verify 100% deterministic classification across all 4 laptop-8GB bottleneck regimes."""
    base_warm = {
        "majflt_delta": 0, "ttft_ms": 120.0, "gpu_sm_mhz": 1545.0,
        "decode_tok_s": 42.0, "throttle_mask_int": 0, "gpu_temp_c": 64,
    }
    cases = [
        (
            REGIME_FILE_BACKED_WARMUP,
            dict(base_warm, majflt_delta=2400, ttft_ms=680.0),
            base_warm,
            dict(base_warm, gpu_temp_c=68),
            120.0,
            "cuda",
        ),
        (
            REGIME_THERMAL_POWER_THROTTLE,
            base_warm,
            base_warm,
            dict(base_warm, gpu_sm_mhz=1150.0, decode_tok_s=31.0, throttle_mask_int=0x448, gpu_temp_c=83),
            120.0,
            "cuda",
        ),
        (
            REGIME_PYTHON_DISPATCH_BOUND,
            base_warm,
            base_warm,
            base_warm,
            85.0,
            "python",
        ),
        (
            REGIME_COMPUTE_BW_BOUND,
            base_warm,
            base_warm,
            dict(base_warm, gpu_sm_mhz=1530.0, decode_tok_s=41.5, gpu_temp_c=71),
            120.0,
            "cuda",
        ),
    ]
    correct = 0
    for expected, p1, p2, p3, sp, bk in cases:
        got = classify_bottleneck_regime(p1, p2, p3, python_vs_native_speedup=sp, active_backend=bk)
        require(got["primary_regime"] == expected, "REGIME_MISCLASS", f"expected {expected}, got {got}")
        correct += 1
    return {"synthetic_regimes_tested": len(cases), "accuracy": correct / float(len(cases))}


def test_negative_controls(engine: NativeEngine) -> list[str]:
    """Domain-valid negative controls hitting distinct named fail-closed error codes (>= 10)."""
    hit_codes: list[str] = []

    with tempfile.TemporaryDirectory(prefix="sv_neg_") as tmpdir:
        td = Path(tmpdir)
        valid_p = td / "valid.slqw"
        write_slqw4_archive_py(valid_p, b"\x00" * 256, tensors_meta=[])
        sym_p = td / "symlink.slqw"
        os.symlink(valid_p, sym_p)

        # NEG-1: Symlink .slqw rejected by O_NOFOLLOW walk
        hit_codes.append(_expect_error("SLQW_OPEN_ERR_-4", lambda: engine.open_slqw(sym_p)))

        # NEG-2: Bad magic .slqw rejected
        bad_magic = td / "bad_magic.slqw"
        raw = bytearray(valid_p.read_bytes())
        raw[0:4] = b"NOPE"
        bad_magic.write_bytes(bytes(raw))
        hit_codes.append(_expect_error("SLQW_OPEN_ERR_-6", lambda: engine.open_slqw(bad_magic)))

        # NEG-3: Nonzero reserved header byte rejected
        bad_res = td / "bad_res.slqw"
        raw2 = bytearray(valid_p.read_bytes())
        raw2[210] = 0x01
        bad_res.write_bytes(bytes(raw2))
        hit_codes.append(_expect_error("SLQW_OPEN_ERR_-8", lambda: engine.open_slqw(bad_res)))

        # NEG-4: Out-of-bounds mmap slice rejected
        with engine.open_slqw(valid_p) as mm:
            hit_codes.append(_expect_error("SLQW_SLICE_OOB", lambda: mm.slice_ptr(mm.file_size, 1)))

    # NEG-5: Post-quench D3 tap rejected (prevents D3 blindness after quenching)
    hit_codes.append(
        _expect_error("ERR_D3_POST_QUENCH_BLINDNESS", lambda: OrthTriadShield(tap_mode="post_quench"))
    )

    # NEG-6: QSI MoE routing rejected on zero-sum Zipf simplex
    hit_codes.append(
        _expect_error("ERR_MOE_QSI_KILLED", lambda: EmaSimplexMoERouter(policy="qsi"))
    )

    # NEG-7: Tensor-Tile IC cycle rejected
    def _cyclic_ic() -> Any:
        g = TensorTileICGraph()
        g.add_node(TileNode("a", NODE_CON, "MOE_EXPERT_D4", deps=("b",)))
        g.add_node(TileNode("b", NODE_CON, "MOE_EXPERT_D4", deps=("a",)))
        return g.compile_schedule(g_somatic=1, g_safe=1)

    hit_codes.append(_expect_error("IC_CYCLE_DETECTED", _cyclic_ic))

    # NEG-8: Strict JSON rejects duplicate keys
    hit_codes.append(
        _expect_error("JSON_DUP_KEY", lambda: load_json_strict_bytes(b'{"a":1,"a":2}'))
    )

    # NEG-9: Strict JSON rejects NaN / Infinity
    hit_codes.append(
        _expect_error("JSON_BAD_CONST", lambda: load_json_strict_bytes(b'{"x":NaN}'))
    )

    # NEG-10: Strict JSON rejects CRLF
    hit_codes.append(
        _expect_error("JSON_CRLF", lambda: load_json_strict_bytes(b'{"a":1}\r\n'))
    )

    # NEG-11: C11 kernel dimension mismatch rejected (K not multiple of 64)
    hit_codes.append(
        _expect_error(
            "D4_CPU_ERR_-16",
            lambda: engine.gemv_d4_shift256_h64_cpu(b"\x00" * 17, [0.0] * 48, 1, 48),
        )
    )

    # NEG-12: Exact-int guard rejects bool masquerading as int
    hit_codes.append(
        _expect_error(
            "C2_INT",
            lambda: causal_endocrine_step_py(
                {"decay_alpha": True, "h_max": 1024, "b_min": 256, "alarm_theta": 512, "rho_step": 64, "rho_max": 512, "c_base": 1, "c_safe": 1},  # type: ignore[dict-item]
                {"h_tonic": 0, "h_phasic": 0, "lora_norm": 0},
                {"surprise": 0, "headroom": 512, "alarm": 0, "req_pathway": 1, "center1_reward": 0},
            ),
        )
    )

    # NEG-13: MXFP8 UE8M0 0xFF NaN scale byte rejected fail-closed (-17)
    bad_mx = bytes([255]) + bytes([0x38] * 32)
    hit_codes.append(
        _expect_error("MXFP8_CPU_ERR_-17", lambda: engine.gemv_mxfp8_g32_cpu(bad_mx, [0.1] * 32, 1, 32))
    )

    # NEG-14: MXFP8 K not multiple of 32 rejected fail-closed (-16)
    hit_codes.append(
        _expect_error("MXFP8_CPU_ERR_-16", lambda: engine.gemv_mxfp8_g32_cpu(b"\x7f" * 33, [0.1] * 24, 1, 24))
    )

    # NEG-15: Invalid kv_cache_mode rejected fail-closed
    hit_codes.append(
        _expect_error(
            "BAD_KV_MODE",
            lambda: Slqw4NativeRuntime(Path("/nonexistent.slqw"), device="cpu", kv_cache_mode="invalid"),
        )
    )

    # NEG-16: Non-multiple-of-4 qsa_token_budget rejected fail-closed
    hit_codes.append(
        _expect_error(
            "BAD_QSA_BUDGET",
            lambda: Slqw4NativeRuntime(Path("/nonexistent.slqw"), device="cpu", qsa_token_budget=5),
        )
    )

    # NEG-17: D4 FP8 E4M3FN NaN scale (0x7F / 0xFF) rejected fail-closed (-17 / FP8_NAN_SCALE)
    bad_d4_nan = bytes([0x7F]) + bytes(16)
    hit_codes.append(
        _expect_error("D4_CPU_ERR_-17", lambda: engine.gemv_d4_shift256_h64_cpu(bad_d4_nan, [0.1] * 64, 1, 64))
    )
    _expect_error("FP8_NAN_SCALE", lambda: gemv_d4_shift256_h64_py(bad_d4_nan, [0.1] * 64, 1, 64))

    # NEG-18: E8 FP8 E4M3FN NaN scale (0xFF) rejected fail-closed (-17 / FP8_NAN_SCALE)
    bad_e8_nan = bytes([0xFF]) + bytes(32)
    hit_codes.append(
        _expect_error("E8_CPU_ERR_-17", lambda: engine.gemv_e8_h64_cpu(bad_e8_nan, [0.1] * 64, 1, 64, apply_h64=True))
    )
    _expect_error("FP8_NAN_SCALE", lambda: gemv_e8_h64_py(bad_e8_nan, [0.1] * 64, 1, 64, apply_h64=True))

    # NEG-19: NVFP4 uE5M3 0xFF NaN scale sentinel rejected fail-closed on CPU & Python
    hit_codes.append(
        _expect_error("NVFP4_UNPACK_ERR_-17", lambda: engine.nvfp4_unpack_cpu(bytes(8), bytes([255]), 1, 16))
    )
    _expect_error("NVFP4_NAN_SCALE", lambda: nvfp4_unpack_py(bytes(8), bytes([255]), 1, 16))

    # NEG-20: Center-2 negative / out-of-uint32 range integers rejected fail-closed
    bad_c2_params = {
        "decay_alpha": 768, "h_max": 1024, "b_min": 256, "alarm_theta": 512,
        "rho_step": 64, "rho_max": 512, "c_base": 1, "c_safe": 1,
    }
    bad_c2_st = {"h_tonic": -1, "h_phasic": 0, "lora_norm": 0}
    good_c2_inp = {"surprise": 0, "headroom": 512, "alarm": 0, "req_pathway": 1, "center1_reward": 0}
    hit_codes.append(
        _expect_error("C2_UINT32_RANGE", lambda: causal_endocrine_step_py(bad_c2_params, bad_c2_st, good_c2_inp))
    )
    _expect_error("C2_UINT32_RANGE", lambda: engine.causal_endocrine_step_c11(bad_c2_params, bad_c2_st, good_c2_inp))

    # NEG-21: native_bridge short packed weight buffer rejected fail-closed
    hit_codes.append(
        _expect_error("W_LEN", lambda: engine.gemv_d4_shift256_h64_cpu(bytes(16), [0.1] * 64, 1, 64))
    )

    # NEG-22: require_finite_float catches huge-int float64 overflow as SiliVerticalError
    hit_codes.append(
        _expect_error("HUGE_FLOAT", lambda: require_finite_float(10**400, "HUGE_FLOAT", "big"))
    )

    # NEG-23: parse_slqw4_header_py rejects invalid sku_id outside 1..3
    with tempfile.TemporaryDirectory(prefix="sv_sku_") as td_sku:
        hdr_p = Path(td_sku) / "h.slqw"
        write_slqw4_archive_py(hdr_p, b"\x00" * 64, tensors_meta=[])
        hdr_b = bytearray(hdr_p.read_bytes()[:256])
        hdr_b[12:16] = (9).to_bytes(4, "little")
        hit_codes.append(_expect_error("SLQW4_BAD_SKU", lambda: parse_slqw4_header_py(bytes(hdr_b))))

    # NEG-24: detreduce_sum_i64 rejects out-of-int64 value
    hit_codes.append(
        _expect_error("DETRED_INT64_RANGE", lambda: engine.detreduce_sum_i64([1 << 63]))
    )

    # NEG-25: NVFP4 pack rejects NaN input identically across Python & C11
    nan_vec = [float("nan")] + [1.0] * 15
    hit_codes.append(
        _expect_error("NVFP4_PACK_ERR_-18", lambda: engine.nvfp4_pack_cpu(nan_vec, 1, 16))
    )
    _expect_error("NVFP4_NAN_INPUT", lambda: nvfp4_pack_py(nan_vec, 16))

    # NEG-26: NVFP4 pack rejects +Inf / -Inf inputs identically across Python & C11
    pinf_vec = [1.0] * 15 + [float("inf")]
    ninf_vec = [float("-inf")] + [1.0] * 15
    hit_codes.append(
        _expect_error("NVFP4_PACK_ERR_-18", lambda: engine.nvfp4_pack_cpu(pinf_vec, 1, 16))
    )
    _expect_error("NVFP4_NAN_INPUT", lambda: nvfp4_pack_py(pinf_vec, 16))
    _expect_error("NVFP4_PACK_ERR_-18", lambda: engine.nvfp4_pack_cpu(ninf_vec, 1, 16))
    _expect_error("NVFP4_NAN_INPUT", lambda: nvfp4_pack_py(ninf_vec, 16))

    # NEG-27: sv_validate_fp8_scales_cpu rejects 0x7F (D4) and 0xFF (E8)
    hit_codes.append(
        _expect_error("FP8_SCALE_ERR_-17", lambda: engine.validate_fp8_scales_ptr(bad_d4_nan, 1, 17))
    )
    _expect_error("FP8_SCALE_ERR_-17", lambda: engine.validate_fp8_scales_ptr(bad_e8_nan, 1, 33))

    # NEG-28: detreduce_sum_i64 rejects signed int64 wrap-around sum overflow
    hit_codes.append(
        _expect_error("DETRED_INT64_OVERFLOW", lambda: engine.detreduce_sum_i64([1 << 62] * 3))
    )

    # NEG-29 & NEG-30: verify_archive_sha256_prefix actually stream-hashes archive & rejects tamper/mismatch
    with tempfile.TemporaryDirectory(prefix="sv_sha_") as td_sha:
        td_p = Path(td_sha)
        arc_p = td_p / "tiny.slqw"
        write_slqw4_archive_py(arc_p, b"\x11\x22\x33\x44" * 16, tensors_meta=[])
        true_bytes = arc_p.read_bytes()
        true_sha = hashlib.sha256(true_bytes).hexdigest()
        sums_p = td_p / "SHA256SUMS"
        sums_p.write_text(f"{true_sha}  {arc_p.name}\n", encoding="utf-8")
        c_sha, r_sha, n_b = verify_archive_sha256_prefix(arc_p, true_sha[:16])
        require(c_sha == true_sha and r_sha == true_sha and n_b == len(true_bytes), "SHA_VALID_FAIL", "valid sha check failed")

        # Tamper 1 payload byte while leaving SHA256SUMS claiming true_sha -> MUST fail closed!
        tampered = bytearray(true_bytes)
        tampered[-1] ^= 0xFF
        arc_p.write_bytes(bytes(tampered))
        hit_codes.append(
            _expect_error("ARCHIVE_SHA_MISMATCH", lambda: verify_archive_sha256_prefix(arc_p, true_sha[:16]))
        )

        # Restore archive, corrupt SHA256SUMS entry -> MUST fail closed on disagreement!
        arc_p.write_bytes(true_bytes)
        fake_sha = ("0" if true_sha[0] != "0" else "1") + true_sha[1:]
        sums_p.write_text(f"{fake_sha}  {arc_p.name}\n", encoding="utf-8")
        hit_codes.append(
            _expect_error("ARCHIVE_SHA_MISMATCH", lambda: verify_archive_sha256_prefix(arc_p, true_sha[:16]))
        )

        # Symlink SHA256SUMS must be rejected fail-closed via _read_regular_nofollow_bytes
        real_sums = td_p / "real_sums.txt"
        real_sums.write_text(f"{true_sha}  {arc_p.name}\n", encoding="utf-8")
        sums_p.unlink()
        os.symlink(real_sums, sums_p)
        _expect_error("SAFE_OPEN_ERR", lambda: verify_archive_sha256_prefix(arc_p, true_sha[:16]))

    # NEG-31: NvmlTelemetryMonitor resets _last_sample & blocks double-start under lock
    class _FakeNvmlLib:
        def __init__(self) -> None:
            self.temp_val = 62

        def nvmlDeviceGetClockInfo(self, _h: Any, _t: Any, out: Any) -> int:
            out._obj.value = 1500
            return 0

        def nvmlDeviceGetPowerUsage(self, _h: Any, out: Any) -> int:
            out._obj.value = 50000
            return 0

        def nvmlDeviceGetTemperature(self, _h: Any, _s: Any, out: Any) -> int:
            out._obj.value = self.temp_val
            return 0

        def nvmlDeviceGetMemoryInfo(self, _h: Any, out: Any) -> int:
            out._obj.total = 8 * 1024 * 1024 * 1024
            out._obj.used = 1024 * 1024 * 1024
            out._obj.free = 7 * 1024 * 1024 * 1024
            return 0

        def nvmlShutdown(self) -> int:
            return 0

    mon = NvmlTelemetryMonitor(0)
    fake_lib = _FakeNvmlLib()
    mon._lib = fake_lib
    mon._handle = 1
    mon._fn_thr = lambda _h, out: (setattr(out._obj, "value", 0) or 0)
    mon._initialized = True
    mon._closed = False
    mon._last_sample = NvmlSample(0.0, 999, 6001, 10.0, 99, 0x0, 100.0, 8192.0)
    mon.start_sampling(interval_s=0.05)
    try:
        fresh = mon.latest_sample()
        require(fresh is not None and fresh.temp_c == 62, "NVML_STALE_SAMPLE", f"stale sample leaked: {fresh}")
        hit_codes.append(_expect_error("NVML_ALREADY_STARTED", lambda: mon.start_sampling(interval_s=0.05)))
    finally:
        mon.stop_sampling()
        mon.close()

    # NEG-32: NVFP4 pack rejects empty input (n_vecs == 0) across both Python & C11
    hit_codes.append(_expect_error("NVFP4_DIM", lambda: nvfp4_pack_py([], 16)))
    _expect_error("NVFP4_PACK_ERR_-1", lambda: engine.nvfp4_pack_cpu([], 0, 16))

    require(len(hit_codes) >= 32, "NEG_COUNT", f"expected >= 32 core negative controls, got {len(hit_codes)}")
    return hit_codes


class _SyntheticNvmlProvider:
    """Deterministic synthetic NVML telemetry source for live Center-2 decode tests."""

    def __init__(self, samples: Sequence[NvmlSample]) -> None:
        self._seq = list(samples)
        self._idx = 0
        self._cur: NvmlSample | None = None
        self._emitted: list[NvmlSample] = []

    def sample_once(self) -> NvmlSample | None:
        if not self._seq:
            return None
        s = self._seq[min(self._idx, len(self._seq) - 1)]
        self._cur = s
        self._emitted.append(s)
        return s

    def start_sampling(self, interval_s: float = 0.02) -> None:
        _ = interval_s
        self._emitted = [self._cur] if self._cur is not None else []

    def latest_sample(self) -> NvmlSample | None:
        if not self._seq:
            return None
        s = self._seq[min(self._idx, len(self._seq) - 1)]
        self._idx += 1
        self._cur = s
        self._emitted.append(s)
        return s

    def stop_sampling(self) -> dict[str, Any]:
        if not self._emitted:
            return {
                "samples": 0, "telemetry_complete": False, "thr_ok_cnt": 0, "thr_fail_cnt": 0,
                "gpu_sm_mhz": 0.0, "gpu_sm_min_mhz": 0, "gpu_mem_mhz": 0.0, "nvml_avg_power_w": 0.0,
                "gpu_temp_c": 0, "gpu_temp_max_c": 0, "throttle_mask": "0x0", "throttle_mask_int": 0,
                "peak_vram_mib": 0.0,
            }
        n = len(self._emitted)
        um = 0
        for s in self._emitted:
            um |= s.throttle_mask
        return {
            "samples": n,
            "telemetry_complete": n >= 10,
            "thr_ok_cnt": n,
            "thr_fail_cnt": 0,
            "gpu_sm_mhz": round(sum(s.sm_mhz for s in self._emitted) / n, 1),
            "gpu_sm_min_mhz": min(s.sm_mhz for s in self._emitted),
            "gpu_mem_mhz": round(sum(s.mem_mhz for s in self._emitted) / n, 1),
            "nvml_avg_power_w": round(sum(s.power_w for s in self._emitted) / n, 2),
            "gpu_temp_c": self._emitted[-1].temp_c,
            "gpu_temp_max_c": max(s.temp_c for s in self._emitted),
            "throttle_mask": hex(um),
            "throttle_mask_int": um,
            "peak_vram_mib": round(max(s.vram_used_mib for s in self._emitted), 2),
        }


def _rewrite_slqw_with_mutated_manifest(
    src_arc: Path, dst_arc: Path, mutate_fn: Callable[[dict[str, Any], bytearray], None]
) -> None:
    """Create a CRC32-valid `.slqw v4` archive with a mutated manifest for negative controls."""
    raw = src_arc.read_bytes()
    hdr = parse_slqw4_header_py(raw[:256])
    m_off, m_bytes = int(hdr["manifest_offset"]), int(hdr["manifest_bytes"])
    p_off, p_bytes = int(hdr["payload_offset"]), int(hdr["payload_bytes"])
    manifest = load_json_strict_bytes(raw[m_off : m_off + m_bytes])
    payload = bytearray(raw[p_off : p_off + p_bytes])
    mutate_fn(manifest, payload)
    arch = manifest["architecture"]
    tensors = manifest["tensors"]
    extra = {k: v for k, v in manifest.items() if k not in ("schema", "tensors")}
    write_slqw4_archive_py(
        dst_arc,
        bytes(payload),
        tensors_meta=tensors,
        arch=arch,
        routed_vram_experts=int(hdr["routed_vram_experts"]),
        routed_cpu_experts=int(hdr["routed_cpu_experts"]),
        extra_manifest=extra,
    )


def test_cuda_kernel_regressions(engine: NativeEngine) -> dict[str, Any]:
    """Live sm_86 CUDA regression tests for (MXFP8 0xFF), (odd-blk NVFP4), (hot_slots)."""
    import ctypes
    import gc
    import torch

    require(torch.cuda.is_available() and engine.cuda_available(), "CUDA_REQ", "CUDA required for --cuda-parity")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)

    def _run_gpu_checks() -> dict[str, Any]:
        # 1. CUDA MXFP8_G32 finite parity + deterministic 0xFF -> SV_ERR_NAN_SCALE (-17)
        M, K = 8, 64
        n_grp = M * (K // 32)
        w_mx = bytearray(n_grp * 33)
        for g in range(n_grp):
            w_mx[g * 33] = 127  # 2^0 = 1.0
            for j in range(1, 33):
                w_mx[g * 33 + j] = 0x38  # FP8 1.0
        x_vals = [((i % 7) - 3) * 0.125 for i in range(K)]
        y_cpu = engine.gemv_mxfp8_g32_cpu(bytes(w_mx), x_vals, M, K)

        w_gpu = torch.tensor(list(w_mx), dtype=torch.uint8, device=dev)
        x_gpu = torch.tensor(x_vals, dtype=torch.float32, device=dev)
        y_gpu = torch.empty((M,), dtype=torch.float32, device=dev)
        st = int(torch.cuda.current_stream(dev).cuda_stream)
        engine.cuda_linear_mxfp8_g32_devptr(int(w_gpu.data_ptr()), int(x_gpu.data_ptr()), int(y_gpu.data_ptr()), 1, M, K, st)
        torch.cuda.synchronize(dev)
        mx_err = _max_abs_err(y_cpu, y_gpu.cpu().tolist())
        require(mx_err <= 1e-5, "CUDA_MXFP8_PARITY", f"mx_err={mx_err}")

        # Inject 0xFF into last group scale -> MUST fail closed with MXFP8_LIN_CUDA_ERR_-17
        w_mx_bad = bytearray(w_mx)
        w_mx_bad[(n_grp - 1) * 33] = 255
        w_gpu_bad = torch.tensor(list(w_mx_bad), dtype=torch.uint8, device=dev)
        mx_err_code = _expect_error(
            "MXFP8_LIN_CUDA_ERR_-17",
            lambda: engine.cuda_linear_mxfp8_g32_devptr(
                int(w_gpu_bad.data_ptr()), int(x_gpu.data_ptr()), int(y_gpu.data_ptr()), 1, M, K, st
            ),
        )
        # Re-run valid buffer after failure -> proves device error flag resets cleanly per launch
        engine.cuda_linear_mxfp8_g32_devptr(int(w_gpu.data_ptr()), int(x_gpu.data_ptr()), int(y_gpu.data_ptr()), 1, M, K, st)
        torch.cuda.synchronize(dev)
        require(_max_abs_err(y_cpu, y_gpu.cpu().tolist()) <= 1e-5, "CUDA_MXFP8_RECOVERY", "post-0xFF recovery failed")

        # 2. k_nvfp4_pack_dev tie-boundary & odd total_blks (1, 3, 17, 33) byte-exact parity!
        rng = random.Random(20261205)
        odd_cases = [
            (1, 16, [9.75, 2.84375, -2.84375, 0.0] + [0.0] * 12),
            (3, 16, [1e6, -1e6] + [rng.uniform(-4.0, 4.0) for _ in range(46)]),
            (1, 48, [9.75, 2.84375] + [rng.uniform(-3.0, 3.0) for _ in range(46)]),
            (17, 16, [rng.uniform(-5.0, 5.0) for _ in range(17 * 16)]),
            (11, 48, [rng.uniform(-5.0, 5.0) for _ in range(11 * 48)]),
        ]
        odd_blks_checked: list[int] = []
        for n_vecs, hd, vals in odd_cases:
            t_blks = n_vecs * (hd // 16)
            odd_blks_checked.append(t_blks)
            q_py, sc_py = nvfp4_pack_py(vals, hd)
            q_c, sc_c = engine.nvfp4_pack_cpu(vals, n_vecs, hd)
            require(q_c == q_py and sc_c == sc_py, "NVFP4_CPU_PY_ODD_PARITY", f"blks={t_blks}")

            x_t = torch.tensor(vals, dtype=torch.float32, device=dev)
            q_t = torch.empty((n_vecs * (hd // 2),), dtype=torch.uint8, device=dev)
            sc_t = torch.empty((t_blks,), dtype=torch.uint8, device=dev)
            engine.cuda_nvfp4_pack_devptr(int(x_t.data_ptr()), int(q_t.data_ptr()), int(sc_t.data_ptr()), n_vecs, hd, st)
            torch.cuda.synchronize(dev)
            q_g = bytes(q_t.cpu().tolist())
            sc_g = bytes(sc_t.cpu().tolist())
            require(
                q_g == q_py and sc_g == sc_py,
                "NVFP4_CUDA_ODD_PARITY",
                f"CUDA NVFP4 pack mismatch for n_vecs={n_vecs}, hd={hd} (total_blks={t_blks})",
            )

        # 3. sv_cuda_moe_hot_dispatch_d4_devptr rejects hot_slots[i] >= n_hot_slots (-9)
        hdim, interm = 64, 64
        gu_bpe = (2 * interm) * (hdim // 64) * 17
        dn_bpe = hdim * (interm // 64) * 17
        hot_gu = torch.zeros((4, gu_bpe), dtype=torch.uint8, device=dev)
        hot_dn = torch.zeros((4, dn_bpe), dtype=torch.uint8, device=dev)
        xr = torch.zeros((hdim,), dtype=torch.float32, device=dev)
        s_gu = torch.zeros((1, 2 * interm), dtype=torch.float32, device=dev)
        s_h = torch.zeros((1, interm), dtype=torch.float32, device=dev)
        s_hr = torch.zeros((1, interm), dtype=torch.float32, device=dev)
        out_m = torch.zeros((hdim,), dtype=torch.float32, device=dev)
        oob_slots = (ctypes.c_int32 * 1)(4)  # == n_hot_slots (OOB!)
        oob_wts = (ctypes.c_float * 1)(1.0)
        hot_oob_code = _expect_error(
            "MOE_HOT_CUDA_ERR_-9",
            lambda: engine.cuda_moe_hot_dispatch_d4_devptr(
                int(hot_gu.data_ptr()), int(hot_dn.data_ptr()), gu_bpe, dn_bpe,
                oob_slots, oob_wts, 1, 4,
                int(xr.data_ptr()), int(s_gu.data_ptr()), int(s_h.data_ptr()),
                int(s_hr.data_ptr()), int(out_m.data_ptr()), hdim, interm, st,
            ),
        )

        # 4. CUDA D4 / E8 / NVFP4 NaN-scale rejection (SV_ERR_NAN_SCALE == -17) + recovery!
        cuda_nan_codes: dict[str, str] = {}
        d4_good = bytearray(M * (K // 64) * 17)
        for g in range(M * (K // 64)):
            d4_good[g * 17] = 0x38  # FP8 1.0
        d4_bad7f = bytearray(d4_good)
        d4_bad7f[0] = 0x7F
        d4_badff = bytearray(d4_good)
        d4_badff[(M * (K // 64) - 1) * 17] = 0xFF

        e8_good = bytearray(M * (K // 64) * 33)
        for g in range(M * (K // 64)):
            e8_good[g * 33] = 0x38  # FP8 1.0
        e8_bad7f = bytearray(e8_good)
        e8_bad7f[0] = 0x7F
        e8_badff = bytearray(e8_good)
        e8_badff[(M * (K // 64) - 1) * 33] = 0xFF

        # Host-array CUDA APIs
        cuda_nan_codes["d4_host_0x7f"] = _expect_error(
            "D4_CUDA_ERR_-17", lambda: engine.gemv_d4_shift256_h64_cuda(bytes(d4_bad7f), x_vals, M, K, iters=1)
        )
        cuda_nan_codes["d4_host_0xff"] = _expect_error(
            "D4_CUDA_ERR_-17", lambda: engine.gemv_d4_shift256_h64_cuda(bytes(d4_badff), x_vals, M, K, iters=1)
        )
        cuda_nan_codes["e8_host_0x7f"] = _expect_error(
            "E8_CUDA_ERR_-17", lambda: engine.gemv_e8_h64_cuda(bytes(e8_bad7f), x_vals, M, K, apply_h64=True, iters=1)
        )
        cuda_nan_codes["e8_host_0xff"] = _expect_error(
            "E8_CUDA_ERR_-17", lambda: engine.gemv_e8_h64_cuda(bytes(e8_badff), x_vals, M, K, apply_h64=False, iters=1)
        )
        # E8 PLE GL(128) host API (K=128)
        k_ple = 128
        e8_ple_bad = bytearray(M * (k_ple // 64) * 33)
        for g in range(M * (k_ple // 64)):
            e8_ple_bad[g * 33] = 0x38
        e8_ple_bad[0] = 0x7F
        gl_id = [1.0 if (i == j) else 0.0 for i in range(128) for j in range(128)]
        cuda_nan_codes["e8_ple_host_0x7f"] = _expect_error(
            "GL128_CUDA_ERR_-17",
            lambda: engine.gemv_e8_ple_gl128_cuda(bytes(e8_ple_bad), gl_id, [0.1] * k_ple, M, k_ple, iters=1),
        )
        # Tiled lm_head host API (E8 + D4)
        cuda_nan_codes["lm_head_e8_host_0xff"] = _expect_error(
            "LMHEAD_CUDA_ERR_-17",
            lambda: engine.tiled_lm_head_cuda(bytes(e8_badff), CODEC_E8_H64, x_vals, M, K, 4, iters=1),
        )
        cuda_nan_codes["lm_head_d4_host_0x7f"] = _expect_error(
            "LMHEAD_CUDA_ERR_-17",
            lambda: engine.tiled_lm_head_cuda(bytes(d4_bad7f), CODEC_D4_SHIFT256_H64, x_vals, M, K, 4, iters=1),
        )
        # packed_q5 sparse attention host API (D4 indexer 0x7F, NVFP4 k_sc 0xFF, v_sc 0xFF)
        t_q5, nq_q5, nkv_q5, hd_q5, idxhd_q5 = 8, 2, 1, 16, 64
        q_q5 = [0.2] * (nq_q5 * hd_q5)
        qidx_q5 = [0.1] * idxhd_q5
        idx_k_good = bytearray((t_q5 // 4) * (idxhd_q5 // 64) * 17)
        for g in range(t_q5 // 4):
            idx_k_good[g * 17] = 0x38
        idx_k_bad = bytearray(idx_k_good)
        idx_k_bad[0] = 0x7F
        kv_q_ok = bytes(t_q5 * nkv_q5 * (hd_q5 // 2))
        kv_sc_ok = bytes([100] * (t_q5 * nkv_q5 * (hd_q5 // 16)))
        kv_sc_bad = bytearray(kv_sc_ok)
        kv_sc_bad[0] = 255
        cuda_nan_codes["q5_host_idx_0x7f"] = _expect_error(
            "Q5_ATTN_CUDA_ERR_-17",
            lambda: engine.packed_q5_sparse_attn_cuda(
                q_q5, qidx_q5, bytes(idx_k_bad), kv_q_ok, kv_sc_ok, kv_q_ok, kv_sc_ok,
                T=t_q5, n_q_heads=nq_q5, n_kv_heads=nkv_q5, hd=hd_q5, idx_hd=idxhd_q5, top_k_blocks=2, iters=1,
            ),
        )
        cuda_nan_codes["q5_host_ksc_0xff"] = _expect_error(
            "Q5_ATTN_CUDA_ERR_-17",
            lambda: engine.packed_q5_sparse_attn_cuda(
                q_q5, qidx_q5, bytes(idx_k_good), kv_q_ok, bytes(kv_sc_bad), kv_q_ok, kv_sc_ok,
                T=t_q5, n_q_heads=nq_q5, n_kv_heads=nkv_q5, hd=hd_q5, idx_hd=idxhd_q5, top_k_blocks=2, iters=1,
            ),
        )
        cuda_nan_codes["q5_host_vsc_0xff"] = _expect_error(
            "Q5_ATTN_CUDA_ERR_-17",
            lambda: engine.packed_q5_sparse_attn_cuda(
                q_q5, qidx_q5, bytes(idx_k_good), kv_q_ok, kv_sc_ok, kv_q_ok, bytes(kv_sc_bad),
                T=t_q5, n_q_heads=nq_q5, n_kv_heads=nkv_q5, hd=hd_q5, idx_hd=idxhd_q5, top_k_blocks=2, iters=1,
            ),
        )

        # Device-pointer CUDA APIs (D4, E8, E8-on-xrot, tiled lm_head, MoE hot gu & dn, NVFP4 GQA k_sc & v_sc)
        xr_k = torch.empty((K,), dtype=torch.float32, device=dev)
        d4_good_g = torch.tensor(list(d4_good), dtype=torch.uint8, device=dev)
        d4_bad_g = torch.tensor(list(d4_bad7f), dtype=torch.uint8, device=dev)
        e8_good_g = torch.tensor(list(e8_good), dtype=torch.uint8, device=dev)
        e8_bad_g = torch.tensor(list(e8_badff), dtype=torch.uint8, device=dev)
        cuda_nan_codes["d4_dev_0x7f"] = _expect_error(
            "D4_LIN_CUDA_ERR_-17",
            lambda: engine.cuda_linear_d4_shift256_h64_devptr(
                int(d4_bad_g.data_ptr()), int(x_gpu.data_ptr()), int(xr_k.data_ptr()), int(y_gpu.data_ptr()), 1, M, K, st
            ),
        )
        engine.cuda_linear_d4_shift256_h64_devptr(
            int(d4_good_g.data_ptr()), int(x_gpu.data_ptr()), int(xr_k.data_ptr()), int(y_gpu.data_ptr()), 1, M, K, st
        )
        cuda_nan_codes["e8_dev_0xff"] = _expect_error(
            "E8_LIN_CUDA_ERR_-17",
            lambda: engine.cuda_linear_e8_h64_devptr(
                int(e8_bad_g.data_ptr()), int(x_gpu.data_ptr()), int(xr_k.data_ptr()), int(y_gpu.data_ptr()), 1, M, K, apply_h64=True, stream_ptr=st
            ),
        )
        cuda_nan_codes["e8_xrot_dev_0xff"] = _expect_error(
            "E8_XROT_CUDA_ERR_-17",
            lambda: engine.cuda_gemm_e8_on_xrot_devptr(
                int(e8_bad_g.data_ptr()), int(xr_k.data_ptr()), int(y_gpu.data_ptr()), 1, M, K, st
            ),
        )
        engine.cuda_linear_e8_h64_devptr(
            int(e8_good_g.data_ptr()), int(x_gpu.data_ptr()), int(xr_k.data_ptr()), int(y_gpu.data_ptr()), 1, M, K, apply_h64=True, stream_ptr=st
        )
        cuda_nan_codes["lm_head_dev_d4_0x7f"] = _expect_error(
            "LMHEAD_DEV_CUDA_ERR_-17",
            lambda: engine.cuda_tiled_lm_head_devptr(
                int(d4_bad_g.data_ptr()), CODEC_D4_SHIFT256_H64, int(x_gpu.data_ptr()), int(xr_k.data_ptr()), int(y_gpu.data_ptr()), M, K, 4, st
            ),
        )
        cuda_nan_codes["lm_head_dev_e8_0xff"] = _expect_error(
            "LMHEAD_DEV_CUDA_ERR_-17",
            lambda: engine.cuda_tiled_lm_head_devptr(
                int(e8_bad_g.data_ptr()), CODEC_E8_H64, int(x_gpu.data_ptr()), int(xr_k.data_ptr()), int(y_gpu.data_ptr()), M, K, 4, st
            ),
        )
        # MoE hot gate_up (0x7F) & down (0xFF) NaN scales
        ok_slots = (ctypes.c_int32 * 1)(0)
        ok_wts = (ctypes.c_float * 1)(1.0)
        hot_gu_bad = hot_gu.clone()
        hot_gu_bad[0, 0] = 0x7F
        cuda_nan_codes["moe_hot_gu_0x7f"] = _expect_error(
            "MOE_HOT_CUDA_ERR_-17",
            lambda: engine.cuda_moe_hot_dispatch_d4_devptr(
                int(hot_gu_bad.data_ptr()), int(hot_dn.data_ptr()), gu_bpe, dn_bpe,
                ok_slots, ok_wts, 1, 4,
                int(xr.data_ptr()), int(s_gu.data_ptr()), int(s_h.data_ptr()),
                int(s_hr.data_ptr()), int(out_m.data_ptr()), hdim, interm, st,
            ),
        )
        hot_dn_bad = hot_dn.clone()
        hot_dn_bad[0, 0] = 0xFF
        cuda_nan_codes["moe_hot_dn_0xff"] = _expect_error(
            "MOE_HOT_CUDA_ERR_-17",
            lambda: engine.cuda_moe_hot_dispatch_d4_devptr(
                int(hot_gu.data_ptr()), int(hot_dn_bad.data_ptr()), gu_bpe, dn_bpe,
                ok_slots, ok_wts, 1, 4,
                int(xr.data_ptr()), int(s_gu.data_ptr()), int(s_h.data_ptr()),
                int(s_hr.data_ptr()), int(out_m.data_ptr()), hdim, interm, st,
            ),
        )
        # Recovery on clean MoE hot dispatch
        engine.cuda_moe_hot_dispatch_d4_devptr(
            int(hot_gu.data_ptr()), int(hot_dn.data_ptr()), gu_bpe, dn_bpe,
            ok_slots, ok_wts, 1, 4,
            int(xr.data_ptr()), int(s_gu.data_ptr()), int(s_h.data_ptr()),
            int(s_hr.data_ptr()), int(out_m.data_ptr()), hdim, interm, st,
        )
        # NVFP4 GQA decode devptr: k_sc 0xFF & v_sc 0xFF (including tail!)
        q_gqa = torch.tensor(q_q5, dtype=torch.float32, device=dev)
        kq_gqa = torch.zeros((t_q5 * nkv_q5 * (hd_q5 // 2),), dtype=torch.uint8, device=dev)
        ksc_gqa_ok = torch.full((t_q5 * nkv_q5 * (hd_q5 // 16),), 100, dtype=torch.uint8, device=dev)
        ksc_gqa_bad = ksc_gqa_ok.clone()
        ksc_gqa_bad[0] = 255
        vsc_gqa_bad = ksc_gqa_ok.clone()
        vsc_gqa_bad[-1] = 255  # tail token!
        out_gqa = torch.empty((nq_q5 * hd_q5,), dtype=torch.float32, device=dev)
        cuda_nan_codes["nvfp4_gqa_ksc_0xff"] = _expect_error(
            "NVFP4_GQA_CUDA_ERR_-17",
            lambda: engine.cuda_nvfp4_gqa_decode_devptr(
                int(q_gqa.data_ptr()), int(kq_gqa.data_ptr()), int(ksc_gqa_bad.data_ptr()),
                int(kq_gqa.data_ptr()), int(ksc_gqa_ok.data_ptr()), 0, int(out_gqa.data_ptr()),
                nq_q5, nkv_q5, hd_q5, 1, 4, 4, st,
            ),
        )
        cuda_nan_codes["nvfp4_gqa_vsc_tail_0xff"] = _expect_error(
            "NVFP4_GQA_CUDA_ERR_-17",
            lambda: engine.cuda_nvfp4_gqa_decode_devptr(
                int(q_gqa.data_ptr()), int(kq_gqa.data_ptr()), int(ksc_gqa_ok.data_ptr()),
                int(kq_gqa.data_ptr()), int(vsc_gqa_bad.data_ptr()), 0, int(out_gqa.data_ptr()),
                nq_q5, nkv_q5, hd_q5, 1, 4, 4, st,
            ),
        )
        engine.cuda_nvfp4_gqa_decode_devptr(
            int(q_gqa.data_ptr()), int(kq_gqa.data_ptr()), int(ksc_gqa_ok.data_ptr()),
            int(kq_gqa.data_ptr()), int(ksc_gqa_ok.data_ptr()), 0, int(out_gqa.data_ptr()),
            nq_q5, nkv_q5, hd_q5, 1, 4, 4, st,
        )

        # 5. CUDA NVFP4 pack NaN / +Inf / -Inf parity (SV_ERR_NAN_INPUT == -18) + odd-blk trailing NaN!
        cuda_nvfp4_nonfinite_codes: dict[str, str] = {}
        for label, nv_n, nv_hd, vals_bad in (
            ("nan_lane0", 1, 16, [float("nan")] + [1.0] * 15),
            ("pos_inf_lane15", 1, 16, [1.0] * 15 + [float("inf")]),
            ("neg_inf_lane0", 1, 16, [float("-inf")] + [1.0] * 15),
            ("odd_blk_trailing_nan", 3, 16, [1.0] * 47 + [float("nan")]),
        ):
            xb_t = torch.tensor(vals_bad, dtype=torch.float32, device=dev)
            qb_t = torch.empty((nv_n * (nv_hd // 2),), dtype=torch.uint8, device=dev)
            scb_t = torch.empty((nv_n * (nv_hd // 16),), dtype=torch.uint8, device=dev)
            cuda_nvfp4_nonfinite_codes[label] = _expect_error(
                "NVFP4_PACK_CUDA_ERR_-18",
                lambda: engine.cuda_nvfp4_pack_devptr(
                    int(xb_t.data_ptr()), int(qb_t.data_ptr()), int(scb_t.data_ptr()), nv_n, nv_hd, st
                ),
            )
            _expect_error("NVFP4_PACK_ERR_-18", lambda: engine.nvfp4_pack_cpu(vals_bad, nv_n, nv_hd))
            _expect_error("NVFP4_NAN_INPUT", lambda: nvfp4_pack_py(vals_bad, nv_hd))
        # Recovery after non-finite rejection
        x_ok_t = torch.tensor([1.0] * 16, dtype=torch.float32, device=dev)
        q_ok_t = torch.empty((8,), dtype=torch.uint8, device=dev)
        sc_ok_t = torch.empty((1,), dtype=torch.uint8, device=dev)
        engine.cuda_nvfp4_pack_devptr(int(x_ok_t.data_ptr()), int(q_ok_t.data_ptr()), int(sc_ok_t.data_ptr()), 1, 16, st)

        # 6. Batched gridDim.y (>65535) and warp-row (>INT_MAX/32) overflow guards (-5)
        cuda_ovf_codes = {
            "mxfp8_grid_y": _expect_error(
                "MXFP8_LIN_CUDA_ERR_-5",
                lambda: engine.cuda_linear_mxfp8_g32_devptr(
                    int(w_gpu.data_ptr()), int(x_gpu.data_ptr()), int(y_gpu.data_ptr()), 65536, M, K, st
                ),
            ),
            "d4_grid_y": _expect_error(
                "D4_LIN_CUDA_ERR_-5",
                lambda: engine.cuda_linear_d4_shift256_h64_devptr(
                    int(d4_good_g.data_ptr()), int(x_gpu.data_ptr()), int(xr_k.data_ptr()), int(y_gpu.data_ptr()), 65536, M, K, st
                ),
            ),
            "mxfp8_warp_rows": _expect_error(
                "MXFP8_LIN_CUDA_ERR_-5",
                lambda: engine.cuda_linear_mxfp8_g32_devptr(
                    int(w_gpu.data_ptr()), int(x_gpu.data_ptr()), int(y_gpu.data_ptr()), 1, 1 << 26, K, st
                ),
            ),
        }

        return {
            "cuda_mxfp8_parity_err": round(mx_err, 8),
            "cuda_mxfp8_0xff_code": mx_err_code,
            "cuda_nvfp4_odd_total_blks_exact": odd_blks_checked,
            "cuda_moe_hot_oob_code": hot_oob_code,
            "cuda_nan_scale_codes": cuda_nan_codes,
            "cuda_nonfinite_pack_codes": cuda_nvfp4_nonfinite_codes,
            "cuda_overflow_codes": cuda_ovf_codes,
        }

    res = _run_gpu_checks()
    gc.collect()
    torch.cuda.empty_cache()
    post_alloc = int(torch.cuda.memory_allocated(0))
    require(post_alloc == 0, "CUDA_VRAM_LEAK", f"post_alloc={post_alloc} != 0")
    res["post_teardown_vram_bytes"] = post_alloc
    return res


def test_e2e_slqw4_native_parity(engine: NativeEngine, *, check_cuda: bool = False) -> dict[str, Any]:
    """Phase-1 synthetic multi-layer `.slqw v4` full-forward parity (pure-Python ref vs C11 CPU & CUDA)."""
    import gc
    import torch

    with tempfile.TemporaryDirectory(prefix="sv_e2e_") as tmpdir:
        arc_path = Path(tmpdir) / "synth_qwen4.slqw"
        build_synthetic_slqw4_model(
            arc_path,
            seed=20261205,
            num_layers=2,
            hidden_size=64,
            vocab_size=128,
            num_experts=6,
            vram_experts=4,
            top_k=2,
            moe_intermediate_size=64,
            hc_count=2,
            hc_lowrank=64,
            full_attention_interval=2,
            include_ple=True,
        )
        prompt = [1, 7, 13, 29, 41]
        max_new = 5

        # Test sparse Block-4 budget=4 (exercises dense prefill + sparse Block-4 decode + tail!)
        ref = reference_greedy_decode_slqw4_py(
            arc_path, prompt, max_new_tokens=max_new, kv_cache_mode="packed_q5", qsa_token_budget=4
        )

        # C11 CPU native runtime parity
        with Slqw4NativeRuntime(
            arc_path,
            device="cpu",
            kv_cache_mode="packed_q5",
            qsa_token_budget=4,
            lm_head_tile_rows=64,
            verify_payload_crc=True,
            engine=engine,
        ) as rt_cpu:
            rt_cpu.reset_state()
            cpu_logits_steps: list[list[float]] = []
            gen_cpu = list(prompt)
            out_l = rt_cpu.forward_logits(torch.tensor([gen_cpu], dtype=torch.int64), use_cache=True, last_token_only=True)
            lv = out_l[0, -1].tolist()
            cpu_logits_steps.append(lv)
            nxt = int(out_l[0, -1].argmax(dim=-1).item())
            gen_cpu.append(nxt)
            for _ in range(max_new - 1):
                out_l = rt_cpu.forward_logits(torch.tensor([[nxt]], dtype=torch.int64), use_cache=True, last_token_only=True)
                lv = out_l[0, -1].tolist()
                cpu_logits_steps.append(lv)
                nxt = int(out_l[0, -1].argmax(dim=-1).item())
                gen_cpu.append(nxt)

            # Repeatability check via generate_greedy
            g1 = rt_cpu.generate_greedy(prompt, max_new_tokens=max_new, stop_on_eos=False)
            g2 = rt_cpu.generate_greedy(prompt, max_new_tokens=max_new, stop_on_eos=False)

            # use_cache=False non-mutation check
            past_before = rt_cpu.past_len
            c0_s_before = rt_cpu.caches[0]["S"].clone() if "S" in rt_cpu.caches[0] else None
            c1_tlen_before = int(rt_cpu.caches[1].get("t_len", 0))
            _ = rt_cpu.forward_logits(torch.tensor([[prompt[0]]], dtype=torch.int64), use_cache=False, last_token_only=True)
            require(rt_cpu.past_len == past_before, "NO_CACHE_MUTATED_PAST", "use_cache=False mutated past_len")
            require(int(rt_cpu.caches[1].get("t_len", 0)) == c1_tlen_before, "NO_CACHE_MUTATED_QSA", "use_cache=False mutated QSA cache")
            if c0_s_before is not None:
                require(bool(torch.equal(rt_cpu.caches[0]["S"], c0_s_before)), "NO_CACHE_MUTATED_GDN", "use_cache=False mutated GDN S")

            # Center-2 live thermal/power pacing wired in generate_greedy (0x404, 0x448, hard abort; 0 chatter!)
            s_cool = _SyntheticNvmlProvider([
                NvmlSample(0.0, 1545, 6001, 45.0, 60, 0x0, 2000.0, 8192.0),
            ])
            g_cool = rt_cpu.generate_greedy(prompt, max_new_tokens=max_new, nvml_monitor=s_cool, stop_on_eos=False)
            s_404 = _SyntheticNvmlProvider([
                NvmlSample(0.0, 1480, 6001, 65.0, 74, 0x404, 2000.0, 8192.0),
            ])
            g_404 = rt_cpu.generate_greedy(prompt, max_new_tokens=max_new, nvml_monitor=s_404, stop_on_eos=False)
            s_448 = _SyntheticNvmlProvider([
                NvmlSample(0.0, 1120, 6001, 70.0, 81, 0x448, 2000.0, 8192.0),
            ])
            g_448 = rt_cpu.generate_greedy(prompt, max_new_tokens=max_new, nvml_monitor=s_448, stop_on_eos=False)
            s_abort = _SyntheticNvmlProvider([
                NvmlSample(0.0, 900, 6001, 70.0, 87, 0x448, 2000.0, 8192.0),
            ])
            g_abort = rt_cpu.generate_greedy(prompt, max_new_tokens=max_new, nvml_monitor=s_abort, stop_on_eos=False)

            require(g_cool["center2_live_telemetry_steps"] > 0 and g_cool["center2_thermal_throttle_events"] == 0,
                    "C2_LIVE_COOL", f"cool run did not read live telemetry: {g_cool}")
            require(
                g_404["center2_live_telemetry_steps"] > 0
                and g_404["center2_thermal_throttle_events"] > 0
                and g_404["center2_optional_loop_scale"] < 1.0
                and g_404["center2_scale_direction_changes"] == 0
                and g_404["generated_ids"] == ref["generated_ids"],
                "C2_LIVE_0X404",
                f"0x404 live throttle failed: {g_404}",
            )
            require(
                g_448["center2_thermal_throttle_events"] > 0
                and g_448["center2_optional_loop_scale"] <= 0.45
                and g_448["center2_scale_direction_changes"] == 0
                and g_448["center2_prefetch_calls"] < g_cool["center2_prefetch_calls"]
                and g_448["generated_ids"] == ref["generated_ids"],
                "C2_LIVE_0X448",
                f"0x448 live throttle failed: {g_448}",
            )
            require(
                g_abort["center2_hard_thermal_prefetch_aborts"] > 0
                and g_abort["halted_for_hard_thermal_abort"] is False
                and g_abort["center2_optional_loop_scale"] == 0.0
                and g_abort["center2_prefetch_calls"] == 0
                and g_abort["center2_scale_direction_changes"] == 0,
                "C2_LIVE_ABORT",
                f"hard thermal prefetch abort failed: {g_abort}",
            )
            # explicit halt_on_hard_thermal_abort=True halts token generation immediately at >= 85 C
            s_abort_halt = _SyntheticNvmlProvider([
                NvmlSample(0.0, 900, 6001, 70.0, 87, 0x448, 2000.0, 8192.0),
            ])
            g_abort_halt = rt_cpu.generate_greedy(
                prompt, max_new_tokens=max_new, nvml_monitor=s_abort_halt, stop_on_eos=False,
                halt_on_hard_thermal_abort=True,
            )
            require(
                g_abort_halt["center2_hard_thermal_prefetch_aborts"] > 0
                and g_abort_halt["halted_for_hard_thermal_abort"] is True
                and g_abort_halt["n_decoded"] < max_new,
                "C2_LIVE_HALT_DECODE",
                f"halt_on_hard_thermal_abort=True failed to stop decode: {g_abort_halt}",
            )

        # Malformed CRC-valid manifest negative controls + missing explicit LoRA + non-finite argmax/softmax guards
        manifest_neg_codes: list[str] = []
        td = Path(tmpdir)

        # 1. bool masquerading as int in tensor entry
        p_bool = td / "bad_bool.slqw"
        _rewrite_slqw_with_mutated_manifest(
            arc_path, p_bool, lambda m, _p: m["tensors"][0].__setitem__("codec_id", True)
        )
        manifest_neg_codes.append(_expect_error("MANIFEST_BAD_INT", lambda: Slqw4NativeRuntime(p_bool, device="cpu", engine=engine)))

        # 2. truncated tensor nbytes vs shape/codec
        p_nb = td / "bad_nbytes.slqw"
        def _mut_nb(m: dict[str, Any], _p: bytearray) -> None:
            for e in m["tensors"]:
                if e["name"] == "lm_head.weight":
                    e["nbytes"] = int(e["nbytes"]) - 33
                    break
        _rewrite_slqw_with_mutated_manifest(arc_path, p_nb, _mut_nb)
        manifest_neg_codes.append(_expect_error("MANIFEST_NBYTES_MISMATCH", lambda: Slqw4NativeRuntime(p_nb, device="cpu", engine=engine)))

        # 3. lm_head shape[0] != vocab_size (V > vocab_size would overflow _ws_lm_logits!)
        p_lmv = td / "bad_lmv.slqw"
        def _mut_lmv(m: dict[str, Any], p: bytearray) -> None:
            for e in m["tensors"]:
                if e["name"] == "lm_head.weight":
                    v_old, k_old = int(e["shape"][0]), int(e["shape"][1])
                    extra_rows = 4
                    extra_b = extra_rows * (k_old // 64) * 33
                    e["offset"] = len(p)
                    p.extend(b"\x24" * (int(e["nbytes"]) + extra_b))
                    e["shape"] = [v_old + extra_rows, k_old]
                    e["nbytes"] = int(e["nbytes"]) + extra_b
                    break
        _rewrite_slqw_with_mutated_manifest(arc_path, p_lmv, _mut_lmv)
        manifest_neg_codes.append(_expect_error("LM_HEAD_SHAPE_MISMATCH", lambda: Slqw4NativeRuntime(p_lmv, device="cpu", engine=engine)))

        # 4. zipf_hot_orders negative expert id
        p_neg_ord = td / "bad_ord_neg.slqw"
        _rewrite_slqw_with_mutated_manifest(
            arc_path, p_neg_ord, lambda m, _p: m["zipf_hot_orders"][0].__setitem__(0, -1)
        )
        manifest_neg_codes.append(_expect_error("MANIFEST_HOT_ORDER_RANGE", lambda: Slqw4NativeRuntime(p_neg_ord, device="cpu", engine=engine)))

        # 5. zipf_hot_orders duplicate expert id
        p_dup_ord = td / "bad_ord_dup.slqw"
        _rewrite_slqw_with_mutated_manifest(
            arc_path, p_dup_ord, lambda m, _p: m["zipf_hot_orders"][0].__setitem__(1, m["zipf_hot_orders"][0][0])
        )
        manifest_neg_codes.append(_expect_error("MANIFEST_HOT_ORDER_DUP", lambda: Slqw4NativeRuntime(p_dup_ord, device="cpu", engine=engine)))

        # 6. explicit missing lora_path must fail closed (never silently skipped!)
        manifest_neg_codes.append(
            _expect_error(
                "SAFE_OPEN_ERR",
                lambda: Slqw4NativeRuntime(arc_path, lora_path=td / "missing_lora.safetensors", device="cpu", engine=engine),
            )
        )

        # 7. _load_weights rejects 0x7F FP8 NaN scale in E8 lm_head.weight at load time
        p_e8_nan = td / "bad_e8_nan.slqw"
        def _mut_e8_nan(m: dict[str, Any], p: bytearray) -> None:
            for e in m["tensors"]:
                if e["name"] == "lm_head.weight":
                    p[int(e["offset"])] = 0x7F
                    break
        _rewrite_slqw_with_mutated_manifest(arc_path, p_e8_nan, _mut_e8_nan)
        manifest_neg_codes.append(
            _expect_error("FP8_SCALE_ERR_-17", lambda: Slqw4NativeRuntime(p_e8_nan, device="cpu", engine=engine))
        )

        # 8. _load_weights rejects 0xFF FP8 NaN scale in D4 weight at load time
        p_d4_nan = td / "bad_d4_nan.slqw"
        def _mut_d4_nan(m: dict[str, Any], p: bytearray) -> None:
            for e in m["tensors"]:
                if e["name"] == "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight":
                    p[int(e["offset"])] = 0xFF
                    break
        _rewrite_slqw_with_mutated_manifest(arc_path, p_d4_nan, _mut_d4_nan)
        manifest_neg_codes.append(
            _expect_error("FP8_SCALE_ERR_-17", lambda: Slqw4NativeRuntime(p_d4_nan, device="cpu", engine=engine))
        )

        # 9. run_e2e_3pass_benchmark rejects tampered archive even when SHA256SUMS claims a match
        tamper_dir = td / "tamper_bench"
        tamper_dir.mkdir()
        tamper_arc = tamper_dir / "synth_tamper.slqw"
        orig_arc_b = arc_path.read_bytes()
        orig_arc_sha = hashlib.sha256(orig_arc_b).hexdigest()
        (tamper_dir / "SHA256SUMS").write_text(f"{orig_arc_sha}  {tamper_arc.name}\n", encoding="utf-8")
        mut_arc_b = bytearray(orig_arc_b)
        mut_arc_b[-1] ^= 0x01
        tamper_arc.write_bytes(bytes(mut_arc_b))
        manifest_neg_codes.append(
            _expect_error(
                "ARCHIVE_SHA_MISMATCH",
                lambda: run_e2e_3pass_benchmark(
                    tamper_arc,
                    device="cpu",
                    max_new_tokens=1,
                    soak_seconds=0.0,
                    expected_sha256_prefix=orig_arc_sha[:16],
                ),
            )
        )

        # 10. Fail-closed argmax, MoE router softmax/topk, and QSA block topk guards (empty, NaN, +/-Inf)
        argmax_softmax_neg_codes: list[str] = [
            _expect_error("EMPTY_LOGITS", lambda: _checked_greedy_argmax(torch.empty((0,), dtype=torch.float32))),
            _expect_error("NONFINITE_LOGITS", lambda: _checked_greedy_argmax(torch.tensor([1.0, float("nan"), 2.0], dtype=torch.float32))),
            _expect_error("NONFINITE_LOGITS", lambda: _checked_greedy_argmax(torch.tensor([1.0, float("inf"), 2.0], dtype=torch.float32))),
            _expect_error("NONFINITE_LOGITS", lambda: _checked_greedy_argmax(torch.tensor([1.0, float("-inf"), 2.0], dtype=torch.float32))),
            _expect_error("EMPTY_ROUTER_LOGITS", lambda: _checked_moe_router_topk(torch.empty((1, 0), dtype=torch.float32), 1)),
            _expect_error("EMPTY_ROUTER_LOGITS", lambda: _checked_moe_router_topk(torch.empty((0, 4), dtype=torch.float32), 2)),
            _expect_error("NONFINITE_ROUTER_LOGITS", lambda: _checked_moe_router_topk(torch.tensor([[1.0, float("nan"), 0.5, 0.2]], dtype=torch.float32), 2)),
            _expect_error("NONFINITE_ROUTER_LOGITS", lambda: _checked_moe_router_topk(torch.tensor([[1.0, float("inf"), 0.5, 0.2]], dtype=torch.float32), 2)),
            _expect_error("NONFINITE_ROUTER_LOGITS", lambda: _checked_moe_router_topk(torch.tensor([[1.0, float("-inf"), 0.5, 0.2]], dtype=torch.float32), 2)),
            _expect_error("EMPTY_QSA_SCORES", lambda: _checked_block_topk(torch.empty((0,), dtype=torch.float32), 1)),
            _expect_error("NONFINITE_QSA_SCORES", lambda: _checked_block_topk(torch.tensor([0.5, float("nan"), 0.2], dtype=torch.float32), 2)),
        ]
        # End-to-end runtime generate_greedy & _run_moe_layer reject NaN/Inf/empty (never silently return token 0)
        with Slqw4NativeRuntime(arc_path, device="cpu", engine=engine) as rt_guard:
            orig_fwd = rt_guard.forward_logits
            for _bad_tag, _bad_t, _exp_code in (
                ("nan", torch.tensor([[[1.0, float("nan"), 2.0]]], dtype=torch.float32), "NONFINITE_LOGITS"),
                ("inf", torch.tensor([[[1.0, float("inf"), 2.0]]], dtype=torch.float32), "NONFINITE_LOGITS"),
                ("empty", torch.empty((1, 1, 0), dtype=torch.float32), "EMPTY_LOGITS"),
            ):
                rt_guard.forward_logits = (lambda _inp, _t=_bad_t, **_kw: _t)  # type: ignore[method-assign]
                argmax_softmax_neg_codes.append(
                    _expect_error(_exp_code, lambda: rt_guard.generate_greedy(prompt, max_new_tokens=1, stop_on_eos=False))
                )
            rt_guard.forward_logits = orig_fwd  # type: ignore[method-assign]
            bad_h = torch.full((1, 1, rt_guard.cfg.hidden_size), float("nan"), dtype=torch.float32)
            argmax_softmax_neg_codes.append(
                _expect_error("NONFINITE_ROUTER_LOGITS", lambda: rt_guard._run_moe_layer(bad_h, 0))
            )
        # End-to-end reference_greedy_decode_slqw4_py rejects NaN FP32 weight instead of silently returning token 0
        p_ref_nan = td / "bad_ref_nan.slqw"
        def _mut_ref_nan(m: dict[str, Any], p: bytearray) -> None:
            for e in m["tensors"]:
                if e["name"] == "model.language_model.hyper_connection_mixer.hc_norm.weight":
                    p[int(e["offset"]) : int(e["offset"]) + 4] = struct.pack("<f", float("nan"))
                    break
        _rewrite_slqw_with_mutated_manifest(arc_path, p_ref_nan, _mut_ref_nan)
        argmax_softmax_neg_codes.append(
            _expect_error(
                "NONFINITE_LOGITS",
                lambda: reference_greedy_decode_slqw4_py(p_ref_nan, prompt, max_new_tokens=1, qsa_token_budget=4),
            )
        )
        manifest_neg_codes.extend(argmax_softmax_neg_codes)

        # K=1 LoRA sidecar end-to-end parity test
        from safetensors.torch import save_file as st_save_file

        lora_p = td / "synth_lora_k1.safetensors"
        lora_rng = torch.Generator(device="cpu")
        lora_rng.manual_seed(9911)
        t_gate = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"
        t_o = "model.language_model.layers.1.self_attn.o_proj.weight"
        lora_sd = {
            f"{t_gate}.lora_A": torch.randn((4, 64), generator=lora_rng, dtype=torch.float32) * 0.25,
            f"{t_gate}.lora_B": torch.randn((64, 4), generator=lora_rng, dtype=torch.float32) * 0.25,
            f"{t_gate}.lora_scale": torch.tensor(0.5, dtype=torch.float32),
            f"{t_o}.lora_A": torch.randn((4, 256), generator=lora_rng, dtype=torch.float32) * 0.25,
            f"{t_o}.lora_B": torch.randn((64, 4), generator=lora_rng, dtype=torch.float32) * 0.25,
            f"{t_o}.lora_scale": torch.tensor(0.5, dtype=torch.float32),
        }
        st_save_file(lora_sd, str(lora_p))
        ref_lora = reference_greedy_decode_slqw4_py(
            arc_path, prompt, lora_path=lora_p, max_new_tokens=max_new, kv_cache_mode="packed_q5", qsa_token_budget=4
        )
        with Slqw4NativeRuntime(
            arc_path, lora_path=lora_p, device="cpu", kv_cache_mode="packed_q5",
            qsa_token_budget=4, lm_head_tile_rows=64, engine=engine,
        ) as rt_lora:
            rt_lora.reset_state()
            lora_logits: list[list[float]] = []
            gen_lora = list(prompt)
            ol = rt_lora.forward_logits(torch.tensor([gen_lora], dtype=torch.int64), use_cache=True, last_token_only=True)
            lora_logits.append(ol[0, -1].tolist())
            nx = int(ol[0, -1].argmax(dim=-1).item())
            gen_lora.append(nx)
            for _ in range(max_new - 1):
                ol = rt_lora.forward_logits(torch.tensor([[nx]], dtype=torch.int64), use_cache=True, last_token_only=True)
                lora_logits.append(ol[0, -1].tolist())
                nx = int(ol[0, -1].argmax(dim=-1).item())
                gen_lora.append(nx)
        lora_max_err = max(_max_abs_err(rv, cv) for rv, cv in zip(ref_lora["logits_steps"], lora_logits))
        lora_vs_base_diff = _max_abs_err(ref["logits_steps"][0], ref_lora["logits_steps"][0])
        require(lora_vs_base_diff > 1e-4, "LORA_NO_EFFECT", f"LoRA had no measurable effect: diff={lora_vs_base_diff}")
        require(gen_lora == ref_lora["generated_ids"], "LORA_CPU_TOKEN_MISMATCH", f"{gen_lora} != {ref_lora['generated_ids']}")
        require(lora_max_err <= 5e-4, "LORA_CPU_LOGIT_PARITY", f"lora_max_err={lora_max_err}")
        # Slqw4NativeRuntime._load_lora_sidecar MUST fail closed on lm_head.weight (not routed via _linear_packed)
        bad_lora_p = td / "bad_lmhead_lora.safetensors"
        st_save_file(
            {
                "lm_head.weight.lora_A": torch.zeros((4, 64), dtype=torch.float32),
                "lm_head.weight.lora_B": torch.zeros((256, 4), dtype=torch.float32),
                "lm_head.weight.lora_scale": torch.tensor(1.0, dtype=torch.float32),
            },
            str(bad_lora_p),
        )
        lmhead_lora_code = _expect_error(
            "LORA_UNSUPPORTED_TARGET",
            lambda: Slqw4NativeRuntime(
                arc_path, lora_path=bad_lora_p, device="cpu", kv_cache_mode="packed_q5",
                qsa_token_budget=4, lm_head_tile_rows=64, engine=engine,
            ),
        )
        require(lmhead_lora_code == "LORA_UNSUPPORTED_TARGET", "CHK_LMHEAD_LORA", lmhead_lora_code)

        cpu_max_err = max(
            _max_abs_err(r_vec, c_vec) for r_vec, c_vec in zip(ref["logits_steps"], cpu_logits_steps)
        )
        require(gen_cpu == ref["generated_ids"], "E2E_CPU_TOKEN_MISMATCH", f"cpu={gen_cpu} vs ref={ref['generated_ids']}")
        require(cpu_max_err <= 5e-4, "E2E_CPU_LOGIT_PARITY", f"cpu max_abs_err={cpu_max_err} > 5e-4")
        require(g1["generated_ids"] == ref["generated_ids"], "E2E_CPU_GEN_MATCH", "generate_greedy mismatch")
        require(g1["step_logits_sha256"] == g2["step_logits_sha256"], "E2E_CPU_DET", "non-deterministic CPU decode")

        res: dict[str, Any] = {
            "prompt_len": len(prompt),
            "max_new_tokens": max_new,
            "qsa_token_budget": 4,
            "cpu_token_match_pct": 100.0,
            "cpu_max_abs_err": round(cpu_max_err, 8),
            "cpu_deterministic_2x": True,
            "generated_ids": gen_cpu,
            "use_cache_false_non_mutating": True,
            "center2_live_0x404_scale": g_404["center2_optional_loop_scale"],
            "center2_live_0x448_scale": g_448["center2_optional_loop_scale"],
            "center2_live_abort_scale": g_abort["center2_optional_loop_scale"],
            "center2_live_chatter": (
                g_404["center2_scale_direction_changes"]
                + g_448["center2_scale_direction_changes"]
                + g_abort["center2_scale_direction_changes"]
            ),
            "manifest_neg_controls": manifest_neg_codes,
            "lora_e2e_max_abs_err": round(lora_max_err, 8),
        }

        if check_cuda and torch.cuda.is_available() and engine.cuda_available():
            with Slqw4NativeRuntime(
                arc_path,
                device="cuda:0",
                kv_cache_mode="packed_q5",
                qsa_token_budget=4,
                lm_head_tile_rows=64,
                vram_experts_override=4,
                verify_payload_crc=True,
                engine=engine,
            ) as rt_gpu:
                rt_gpu.reset_state()
                gpu_logits_steps: list[list[float]] = []
                gen_gpu = list(prompt)
                out_l = rt_gpu.forward_logits(
                    torch.tensor([gen_gpu], dtype=torch.int64, device="cuda:0"), use_cache=True, last_token_only=True
                )
                lv = out_l[0, -1].detach().cpu().tolist()
                gpu_logits_steps.append(lv)
                nxt = int(out_l[0, -1].argmax(dim=-1).item())
                gen_gpu.append(nxt)
                for _ in range(max_new - 1):
                    out_l = rt_gpu.forward_logits(
                        torch.tensor([[nxt]], dtype=torch.int64, device="cuda:0"), use_cache=True, last_token_only=True
                    )
                    lv = out_l[0, -1].detach().cpu().tolist()
                    gpu_logits_steps.append(lv)
                    nxt = int(out_l[0, -1].argmax(dim=-1).item())
                    gen_gpu.append(nxt)
                gg1 = rt_gpu.generate_greedy(prompt, max_new_tokens=max_new, stop_on_eos=False)
                gg2 = rt_gpu.generate_greedy(prompt, max_new_tokens=max_new, stop_on_eos=False)
                hot_hits = gg1["hot_expert_hits"]
                cold_fetches = gg1["cold_expert_fetches"]
                del out_l
            post_alloc = int(torch.cuda.memory_allocated(0))
            gpu_max_err = max(
                _max_abs_err(r_vec, g_vec) for r_vec, g_vec in zip(ref["logits_steps"], gpu_logits_steps)
            )
            require(gen_gpu == ref["generated_ids"], "E2E_CUDA_TOKEN_MISMATCH", f"gpu={gen_gpu} vs ref={ref['generated_ids']}")
            require(gpu_max_err <= 5e-4, "E2E_CUDA_LOGIT_PARITY", f"gpu max_abs_err={gpu_max_err} > 5e-4")
            require(gg1["step_logits_sha256"] == gg2["step_logits_sha256"], "E2E_CUDA_DET", "non-deterministic CUDA decode")
            require(post_alloc == 0, "E2E_CUDA_VRAM_LEAK", f"post-teardown VRAM allocated={post_alloc} != 0")

            # CUDA _load_weights rejects 0x7F FP8 NaN scale in hot routed MoE expert BEFORE upload!
            p_moe_nan = td / "bad_moe_hot_nan.slqw"
            def _mut_moe_hot_nan(m: dict[str, Any], p: bytearray) -> None:
                hot_eid = int(m["zipf_hot_orders"][0][0])
                for e in m["tensors"]:
                    if e["name"] == "model.language_model.layers.0.mlp.experts.gate_up_proj":
                        bpe = int(e["nbytes"]) // int(e["shape"][0])
                        p[int(e["offset"]) + hot_eid * bpe] = 0x7F
                        break
            _rewrite_slqw_with_mutated_manifest(arc_path, p_moe_nan, _mut_moe_hot_nan)
            moe_nan_code = _expect_error(
                "FP8_SCALE_ERR_-17",
                lambda: Slqw4NativeRuntime(p_moe_nan, device="cuda:0", engine=engine),
            )
            _expect_error(
                "FP8_SCALE_ERR_-17",
                lambda: Slqw4NativeRuntime(p_e8_nan, device="cuda:0", engine=engine),
            )
            gc.collect()
            torch.cuda.empty_cache()
            post_alloc2 = int(torch.cuda.memory_allocated(0))
            require(post_alloc2 == 0, "E2E_CUDA_VRAM_LEAK", f"post-error VRAM allocated={post_alloc2} != 0")
            res.update({
                "cuda_token_match_pct": 100.0,
                "cuda_max_abs_err": round(gpu_max_err, 8),
                "cuda_deterministic_2x": True,
                "cuda_hot_expert_hits": hot_hits,
                "cuda_cold_expert_fetches": cold_fetches,
                "cuda_hot_moe_nan_load_code": moe_nan_code,
                "cuda_post_teardown_vram_bytes": post_alloc2,
            })

        return res


def test_v5_adapters_and_packer_cpu(engine: NativeEngine) -> dict[str, Any]:
    """Verify .slqw v5 container, A1..A4 C11 vs Python parity, mocked --live-pack, & >=25 v5 negative controls."""
    from fractions import Fraction
    import math
    import struct

    rng = random.Random(20261205)
    v5_neg: list[str] = []

    # 1. Backward-compatible .slqw v5 C11 mmap open across all 11 Phase-1 specs (10 family IDs) + v5 header checks
    with tempfile.TemporaryDirectory(prefix="sv_v5_cpu_") as tmpdir:
        td = Path(tmpdir)
        for idx, spec in enumerate(PHASE1_FAMILIES):
            p5 = td / f"{spec.slug}.slqw"
            pay = bytes(((i * 13 + idx * 7) & 0xFF) for i in range(128))
            rf = build_v5_routing_fields(spec)
            amask, ssm, act = rf["attn_mask"], rf["ssm_kind"], rf["ffn_act"]
            spec_arch = dict(QWEN4_ARCH)
            spec_arch.update({
                "num_layers": spec.num_layers,
                "hidden_size": spec.hidden_size,
                "vocab_size": spec.vocab_size,
            })
            write_slqw5_archive_py(
                p5, pay, [],
                family_id=rf["family_id"], attn_mask=amask, ssm_kind=ssm, ffn_act=act,
                n_global_attn_layers=rf["n_global_attn_layers"], n_ssm_layers=rf["n_ssm_layers"],
                swa_window=rf["swa_window"], global_head_dim=rf["global_head_dim"],
                arch=spec_arch,
            )
            hdr_py = parse_slqw_header_py(p5.read_bytes()[:256])
            with engine.open_slqw(p5) as mm:
                mm.verify_payload_crc32()
                require(mm.header.version == SLQW_VERSION_V5 and mm.header.family_id == spec.family_id, "V5_C11_FAM", spec.slug)
                require(mm.header.attn_mask == amask and mm.header.ssm_kind == ssm and mm.header.ffn_act == act, "V5_C11_ROUT", spec.slug)
                require(mm.header.global_head_dim == rf["global_head_dim"], "V5_C11_GHD", spec.slug)
                require(hdr_py["v5_ext"]["family_id"] == spec.family_id, "V5_PY_FAM", spec.slug)

        # v5 header negative controls
        raw_v5 = bytearray((td / f"{PHASE1_FAMILIES[0].slug}.slqw").read_bytes())
        bad_fam = bytearray(raw_v5)
        bad_fam[164:168] = (0).to_bytes(4, "little")
        p_bf = td / "bad_fam.slqw"
        p_bf.write_bytes(bytes(bad_fam))
        v5_neg.append(_expect_error("SLQW_OPEN_ERR_-8", lambda: engine.open_slqw(p_bf)))
        # family_id=11 exceeds SV_FAMILY_MAX (10) -> fail closed in C11 & Python
        bad_fam11 = bytearray(raw_v5)
        bad_fam11[164:168] = (11).to_bytes(4, "little")
        p_bf11 = td / "bad_fam11.slqw"
        p_bf11.write_bytes(bytes(bad_fam11))
        v5_neg.append(_expect_error("SLQW_OPEN_ERR_-8", lambda: engine.open_slqw(p_bf11)))
        v5_neg.append(_expect_error("SLQW5_BAD_FAMILY", lambda: parse_slqw_header_py(bytes(bad_fam11[:256]))))
        bad_res5 = bytearray(raw_v5)
        bad_res5[200] = 1
        p_br = td / "bad_res5.slqw"
        p_br.write_bytes(bytes(bad_res5))
        v5_neg.append(_expect_error("SLQW_OPEN_ERR_-8", lambda: engine.open_slqw(p_br)))
        # undefined bit 6 (0x40) in attn_mask fails closed in C11 & Python
        bad_mask6 = bytearray(raw_v5)
        bad_mask6[168:172] = (0x40).to_bytes(4, "little")
        p_bm = td / "bad_mask6.slqw"
        p_bm.write_bytes(bytes(bad_mask6))
        v5_neg.append(_expect_error("SLQW_OPEN_ERR_-8", lambda: engine.open_slqw(p_bm)))
        v5_neg.append(_expect_error("SLQW5_BAD_ATTN_MASK", lambda: parse_slqw_header_py(bytes(bad_mask6[:256]))))
        # MLA archive missing K_EQ_V (0x21 instead of 0x25) or global_head_dim=0 fails closed in C11 & Python
        raw_eka1_v5 = bytearray((td / "silieka1_26b_v2.slqw").read_bytes())
        bad_mla_mask = bytearray(raw_eka1_v5)
        bad_mla_mask[168:172] = (0x21).to_bytes(4, "little")
        p_bmm = td / "bad_mla_mask.slqw"
        p_bmm.write_bytes(bytes(bad_mla_mask))
        v5_neg.append(_expect_error("SLQW_OPEN_ERR_-8", lambda: engine.open_slqw(p_bmm)))
        v5_neg.append(_expect_error("SLQW5_BAD_ATTN_MASK", lambda: parse_slqw_header_py(bytes(bad_mla_mask[:256]))))
        bad_mla_ghd = bytearray(raw_eka1_v5)
        bad_mla_ghd[192:196] = (0).to_bytes(4, "little")
        p_bmg = td / "bad_mla_ghd.slqw"
        p_bmg.write_bytes(bytes(bad_mla_ghd))
        v5_neg.append(_expect_error("SLQW_OPEN_ERR_-8", lambda: engine.open_slqw(p_bmg)))
        v5_neg.append(_expect_error("SLQW5_BAD_HEADER", lambda: parse_slqw_header_py(bytes(bad_mla_ghd[:256]))))
        # MLA archive with n_global_attn_layers=0 fails closed in C11 & Python (parse + write)
        bad_mla_nglob = bytearray(raw_eka1_v5)
        bad_mla_nglob[180:184] = (0).to_bytes(4, "little")
        p_bmn = td / "bad_mla_nglob.slqw"
        p_bmn.write_bytes(bytes(bad_mla_nglob))
        v5_neg.append(_expect_error("SLQW_OPEN_ERR_-8", lambda: engine.open_slqw(p_bmn)))
        v5_neg.append(_expect_error("SLQW5_BAD_HEADER", lambda: parse_slqw_header_py(bytes(bad_mla_nglob[:256]))))
        v5_neg.append(_expect_error("SLQW5_BAD_HEADER", lambda: write_slqw5_archive_py(
            td / "bad_mla_nglob_wr.slqw", b"\x00" * 64, [],
            family_id=FAMILY_IDS["eka1_mla_latent_moe"],
            attn_mask=ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA,
            ssm_kind=SSM_KIND_IDS["mamba2"], ffn_act=FFN_ACT_IDS["silu"],
            n_global_attn_layers=0, n_ssm_layers=23, swa_window=0, global_head_dim=320,
            arch={**QWEN4_ARCH, "num_layers": 52},
        )))
        # Cross-family n_global_attn_layers + n_ssm_layers > num_layers fails closed in C11 & Python
        bad_lsum = bytearray(raw_v5)
        bad_lsum[180:184] = (25).to_bytes(4, "little")
        bad_lsum[184:188] = (20).to_bytes(4, "little")  # 25 + 20 = 45 > 40
        p_bls = td / "bad_lsum.slqw"
        p_bls.write_bytes(bytes(bad_lsum))
        v5_neg.append(_expect_error("SLQW_OPEN_ERR_-8", lambda: engine.open_slqw(p_bls)))
        v5_neg.append(_expect_error("SLQW5_BAD_HEADER", lambda: parse_slqw_header_py(bytes(bad_lsum[:256]))))
        v5_neg.append(_expect_error("SLQW5_BAD_HEADER", lambda: write_slqw5_archive_py(
            td / "bad_lsum_wr.slqw", b"\x00" * 64, [],
            family_id=FAMILY_IDS["goedel_gdn_dense"], attn_mask=ATTN_MASK_GLOBAL,
            ssm_kind=SSM_KIND_IDS["gdn"], ffn_act=FFN_ACT_IDS["silu"],
            n_global_attn_layers=16, n_ssm_layers=48, swa_window=0, global_head_dim=256,
            arch={**QWEN4_ARCH, "num_layers": 40},
        )))

        # 2. Adapter A1 C11 vs Python parity
        n1 = 64
        g1 = [rng.uniform(-9.0, 9.0) for _ in range(n1)]
        u1 = [rng.uniform(-9.0, 9.0) for _ in range(n1)]
        gb1 = [rng.uniform(-0.5, 0.5) for _ in range(16)]
        ub1 = [rng.uniform(-0.5, 0.5) for _ in range(16)]
        err_geglu = _max_abs_err(geglu_mul_py(g1, u1), engine.geglu_mul_cpu(g1, u1))
        err_relu2 = _max_abs_err(relu2_py(g1), engine.relu2_cpu(g1))
        err_csw = _max_abs_err(
            clamped_swiglu_py(g1, u1, gate_bias=gb1, up_bias=ub1, interm=16, alpha=1.702, limit=7.0),
            engine.clamped_swiglu_cpu(g1, u1, 4, 16, gate_bias=gb1, up_bias=ub1, alpha=1.702, limit=7.0),
        )
        err_scap = _max_abs_err(logit_softcap_py(g1, 20.0), engine.logit_softcap_cpu(g1, 20.0))
        require(max(err_geglu, err_relu2, err_csw, err_scap) <= 1e-4, "A1_CPU_PARITY",
                f"geglu={err_geglu}, relu2={err_relu2}, csw={err_csw}, scap={err_scap}")

        # A1 negative controls
        v5_neg.append(_expect_error("GEGLU_CPU_ERR_-18", lambda: engine.geglu_mul_cpu([float("nan"), 1.0], [1.0, 1.0])))
        v5_neg.append(_expect_error("RELU2_CPU_ERR_-18", lambda: engine.relu2_cpu([float("inf"), 1.0])))
        v5_neg.append(_expect_error("CSWIGLU_CPU_ERR_-1", lambda: engine.clamped_swiglu_cpu([1.0], [1.0], 1, 1, limit=0.0)))
        v5_neg.append(_expect_error("SOFTCAP_CPU_ERR_-1", lambda: engine.logit_softcap_cpu([1.0], cap=-5.0)))
        v5_neg.append(_expect_error("SOFTCAP_CPU_ERR_-18", lambda: engine.logit_softcap_cpu([float("-inf")], cap=20.0)))

        # 3. Adapter A2 Mamba-2 64-step recurrent parity (C11 vs Python, <= 1e-4)
        B2, H2, ng2, D2, N2 = 1, 4, 2, 4, 16
        st_py = [0.0] * (B2 * H2 * D2 * N2)
        st_c = array("f", st_py)
        a2 = [-0.5 - 0.3 * h for h in range(H2)]
        d2 = [0.25 * (h + 1) for h in range(H2)]
        err_m2_max = 0.0
        for _step in range(64):
            x2 = [rng.uniform(-0.3, 0.3) for _ in range(B2 * H2 * D2)]
            b2 = [rng.uniform(-0.2, 0.2) for _ in range(B2 * ng2 * N2)]
            c2 = [rng.uniform(-0.2, 0.2) for _ in range(B2 * ng2 * N2)]
            dt2 = [rng.uniform(0.01, 0.15) for _ in range(B2 * H2)]
            y2_py, st_py = mamba2_recurrent_step_py(x2, b2, c2, dt2, a2, d2, st_py, B=B2, H=H2, ng=ng2, D=D2, N=N2)
            y2_c, st_c = engine.mamba2_recurrent_step_cpu(x2, b2, c2, dt2, a2, d2, st_c, B=B2, H=H2, ng=ng2, D=D2, N=N2)
            err_m2_max = max(err_m2_max, _max_abs_err(y2_py, y2_c))
        require(err_m2_max <= 1e-4, "A2_CPU_PARITY", f"mamba2 64-step max_abs_err={err_m2_max}")

        # A2 negative controls
        v5_neg.append(_expect_error("MAMBA2_CPU_ERR_-19", lambda: engine.mamba2_recurrent_step_cpu(
            [0.1] * 16, [0.1] * 32, [0.1] * 32, [0.05] * 4, [0.2, -1.0, -1.0, -1.0], d2, st_c, B=1, H=4, ng=2, D=4, N=16)))
        v5_neg.append(_expect_error("MAMBA2_CPU_ERR_-19", lambda: engine.mamba2_recurrent_step_cpu(
            [0.1] * 16, [0.1] * 32, [0.1] * 32, [-0.01, 0.05, 0.05, 0.05], a2, d2, st_c, B=1, H=4, ng=2, D=4, N=16)))
        v5_neg.append(_expect_error("MAMBA2_CPU_ERR_-18", lambda: engine.mamba2_recurrent_step_cpu(
            [float("nan")] + [0.1] * 15, [0.1] * 32, [0.1] * 32, [0.05] * 4, a2, d2, st_c, B=1, H=4, ng=2, D=4, N=16)))
        v5_neg.append(_expect_error("MAMBA2_CPU_ERR_-16", lambda: engine.mamba2_recurrent_step_cpu(
            [0.1] * 12, [0.1] * 32, [0.1] * 32, [0.05] * 3, [-1.0] * 3, None, [0.0] * (3 * 4 * 16), B=1, H=3, ng=2, D=4, N=16)))
        # A2 CPU mid-loop overflow must fail closed WITHOUT mutating state!
        ov_st = array("f", [2.0, 3.0, 4.0, 5.0])
        v5_neg.append(_expect_error("MAMBA2_CPU_ERR_-18", lambda: engine.mamba2_recurrent_step_cpu(
            [1.0, 1e30], [1.0, 1e20], [1.0, 1.0], [1.0], [-1.0], None, ov_st, B=1, H=1, ng=1, D=2, N=2)))
        require(list(ov_st) == [2.0, 3.0, 4.0, 5.0], "CHK_CPU_MUTATED_STATE", f"state mutated: {list(ov_st)}")
        # Deterministic -18 > -19 priority on simultaneous NaN + unstable A>0
        v5_neg.append(_expect_error("MAMBA2_CPU_ERR_-18", lambda: engine.mamba2_recurrent_step_cpu(
            [1.0, float("nan")], [1.0, 1.0], [1.0, 1.0], [1.0], [1.0], None, ov_st, B=1, H=1, ng=1, D=2, N=2)))

        # 4. Adapter A3: SWA ring-buffer, k_eq_v, NoPE rot_dim=0, 0-bpw k_bias, attn_sinks, rel_pos_bias, softcap
        nq3, nkv3, hd3, cap3 = 4, 2, 32, 6
        q3 = [rng.uniform(-0.5, 0.5) for _ in range(nq3 * hd3)]
        k3_lin = [rng.uniform(-0.5, 0.5) for _ in range(cap3 * nkv3 * hd3)]
        v3_raw = [rng.uniform(-0.5, 0.5) for _ in range(cap3 * nkv3 * hd3)]
        kb3 = [rng.choice((-16.0, 16.0)) + rng.uniform(-0.5, 0.5) for _ in range(nkv3 * hd3)]
        sinks3 = [rng.uniform(-1.0, 1.0) for _ in range(nq3)]
        rpb3 = [rng.uniform(-0.3, 0.3) for _ in range(nq3 * cap3)]
        kq3, ksc3 = engine.nvfp4_pack_cpu(k3_lin, cap3 * nkv3, hd3)
        vq3, vsc3 = engine.nvfp4_pack_cpu(v3_raw, cap3 * nkv3, hd3)

        # Mode A: SWA ring wraparound + separate V + 0-bpw k_bias + attn_sinks + rel_pos_bias + softcap
        o3_py = nvfp4_gqa_v5_decode_py(
            q3, kq3, ksc3, vq3, vsc3, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3,
            start_pos=4, seq_len=cap3, kv_ring_cap=cap3, k_eq_v=False,
            k_bias=kb3, attn_sinks=sinks3, rel_pos_bias=rpb3, attn_scale=3.87 / math.sqrt(hd3), logit_softcap=20.0,
        )
        o3_c = engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, vq3, vsc3, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3,
            start_pos=4, seq_len=cap3, kv_ring_cap=cap3, k_eq_v=False,
            k_bias=kb3, attn_sinks=sinks3, rel_pos_bias=rpb3, attn_scale=3.87 / math.sqrt(hd3), logit_softcap=20.0,
        )
        err_a3_swa = _max_abs_err(o3_py, o3_c)
        # Mode B: k_eq_v=True (shared KV, v_q=None, v_sc=None)
        o3_kev_py = nvfp4_gqa_v5_decode_py(
            q3, kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3,
            start_pos=0, seq_len=cap3, kv_ring_cap=0, k_eq_v=True,
        )
        o3_kev_c = engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3,
            start_pos=0, seq_len=cap3, kv_ring_cap=0, k_eq_v=True,
        )
        err_a3_kev = _max_abs_err(o3_kev_py, o3_kev_c)
        require(max(err_a3_swa, err_a3_kev) <= 1e-4, "A3_CPU_PARITY", f"swa={err_a3_swa}, kev={err_a3_kev}")

        # NoPE rot_dim=0 parity
        rp_arr = array("f", [float(i) * 0.25 for i in range(16)])
        rp_addr, _ = rp_arr.buffer_info()
        engine.rope_apply_bh_cpu_ptrs(rp_addr, 0, 0, 1, 1, 1, 16, 0)
        require(list(rp_arr) == [float(i) * 0.25 for i in range(16)], "A3_NOPE_MUTATED", "rot_dim=0 mutated vector")

        # A3 negative controls
        bad_ksc3 = bytearray(ksc3)
        bad_ksc3[0] = 255
        v5_neg.append(_expect_error("GQA_V5_CPU_ERR_-17", lambda: engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3, bytes(bad_ksc3), None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=0, seq_len=cap3, k_eq_v=True)))
        v5_neg.append(_expect_error("GQA_V5_CPU_ERR_-1", lambda: engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=0, seq_len=cap3, k_eq_v=False)))
        v5_neg.append(_expect_error("GQA_V5_CPU_ERR_-18", lambda: engine.nvfp4_gqa_v5_decode_cpu(
            [float("nan")] + q3[1:], kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=0, seq_len=cap3, k_eq_v=True)))
        v5_neg.append(_expect_error("GQA_V5_CPU_ERR_-1", lambda: engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=0, seq_len=cap3, k_eq_v=True, logit_softcap=-1.0)))
        # ctypes buffer-length & sign validation + seq_len > kv_ring_cap + hd > 1024 + logit overflow
        v5_neg.append(_expect_error("A3_LEN", lambda: engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3[:4], ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=0, seq_len=cap3, k_eq_v=True)))
        v5_neg.append(_expect_error("A3_LEN", lambda: engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3[:1], None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=0, seq_len=cap3, k_eq_v=True)))
        v5_neg.append(_expect_error("A3_LEN", lambda: engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=0, seq_len=cap3, k_eq_v=True, k_bias=[0.0])))
        v5_neg.append(_expect_error("A3_DIM", lambda: engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=-1, seq_len=1, k_eq_v=True)))
        v5_neg.append(_expect_error("A3_RING_OVERFLOW", lambda: engine.nvfp4_gqa_v5_decode_cpu(
            q3, kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=0, seq_len=cap3 + 1, kv_ring_cap=cap3, k_eq_v=True)))
        v5_neg.append(_expect_error("A3_RING_OVERFLOW", lambda: nvfp4_gqa_v5_decode_py(
            q3, kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3, start_pos=0, seq_len=cap3 + 1, kv_ring_cap=cap3, k_eq_v=True)))
        v5_neg.append(_expect_error("A3_DIM", lambda: nvfp4_gqa_v5_decode_py(
            [0.0] * 1040, b"\x00" * 520, b"\x00" * 65, None, None, n_q_heads=1, n_kv_heads=1, hd=1040, start_pos=0, seq_len=1, k_eq_v=True)))

        # 5. Adapter A4: D4/4D4*+H64 (1.5625 bpw) + D4_SHIFT256_H128 (2.0625 bpw) + E8_H64 pack parity
        M4, K4 = 8, 256
        w4 = [rng.uniform(-0.35, 0.35) for _ in range(M4 * K4)]
        x4 = [rng.uniform(-0.4, 0.4) for _ in range(K4)]
        p4s_c = engine.d4_4d4star_pack_cpu(w4, M4 * (K4 // 128))
        p4s_p = b"".join(pack_d4_4d4star_h64_py(w4[g * 128 : (g + 1) * 128]) for g in range(M4 * (K4 // 128)))
        require(p4s_c == p4s_p, "A4_D4STAR_PACK_BIT_PARITY", "C11 vs Python D4_4D4STAR pack mismatch")
        err_d4s = _max_abs_err(gemv_d4_4d4star_h64_py(p4s_c, x4, M4, K4), engine.gemv_d4_4d4star_h64_cpu(p4s_c, x4, M4, K4))
        p4h_c = engine.d4_shift256_h128_pack_cpu(w4, M4 * (K4 // 128))
        p4h_p = b"".join(pack_d4_shift256_h128_py(w4[g * 128 : (g + 1) * 128]) for g in range(M4 * (K4 // 128)))
        require(p4h_c == p4h_p, "A4_D4H128_PACK_BIT_PARITY", "C11 vs Python D4_SHIFT256_H128 pack mismatch")
        err_d4h = _max_abs_err(gemv_d4_shift256_h128_py(p4h_c, x4, M4, K4), engine.gemv_d4_shift256_h128_cpu(p4h_c, x4, M4, K4))
        p_e8 = b"".join(pack_e8_h64_py(w4[g * 64 : (g + 1) * 64], apply_h64=True) for g in range(M4 * (K4 // 64)))
        err_e8p = _max_abs_err(gemv_e8_h64_py(p_e8, x4, M4, K4, apply_h64=True), engine.gemv_e8_h64_cpu(p_e8, x4, M4, K4, apply_h64=True))
        require(max(err_d4s, err_d4h, err_e8p) <= 1e-4, "A4_CPU_PARITY", f"d4s={err_d4s}, d4h={err_d4h}, e8p={err_e8p}")

        # A4 negative controls
        bad_p4s = bytearray(p4s_c)
        bad_p4s[0] = 0x7F
        v5_neg.append(_expect_error("D4STAR_CPU_ERR_-17", lambda: engine.gemv_d4_4d4star_h64_cpu(bytes(bad_p4s), x4, M4, K4)))
        v5_neg.append(_expect_error("D4STAR_PACK_ERR_-18", lambda: engine.d4_4d4star_pack_cpu([float("nan")] + [0.0] * 127, 1)))
        v5_neg.append(_expect_error("D4STAR_CPU_ERR_-16", lambda: engine.gemv_d4_4d4star_h64_cpu(bytes(25), [0.0] * 64, 1, 64)))
        bad_p4h = bytearray(p4h_c)
        bad_p4h[0] = 0xFF
        v5_neg.append(_expect_error("D4H128_CPU_ERR_-17", lambda: engine.gemv_d4_shift256_h128_cpu(bytes(bad_p4h), x4, M4, K4)))
        v5_neg.append(_expect_error("D4H128_PACK_ERR_-18", lambda: engine.d4_shift256_h128_pack_cpu([float("inf")] + [0.0] * 127, 1)))

        # 6. All 6/6 empirically falsified operator bans fail closed
        for b_op in sorted(BANNED_OPERATORS.keys()):
            v5_neg.append(_expect_error("BANNED_OPERATOR", lambda op=b_op: validate_no_banned_operators([op])))

        # 7. Mocked --live-pack + Stage-2 cpu-basic verify + HF Jobs batch launcher unit tests ($0 spent)
        c_core = compute_cost_summary(include_siblings=False)
        c_full = compute_cost_summary(include_siblings=True)
        require(
            Fraction(c_core["total_usd_exact"]) == Fraction(5997, 200)
            and Fraction(c_core["total_usd_exact"]) <= CORE8F_BUDGET_CAP_USD == Fraction(2999, 100)
            and c_core["total_cents"] == 2999
            and c_core["cpu_basic_hours"] == "1"
            and c_core["h200_hours"] == "0"
            and c_core["core8f_reuse_inkling_goedel_usd_exact"] == "5007/200"
            and c_core["core8f_reuse_inkling_goedel_cents"] == 2504
            and c_core["unpriced_buffer_usd"] == "0",
            "CORE_BUDGET",
            str(c_core),
        )
        require(
            Fraction(c_full["total_usd_exact"]) == Fraction(2173, 50)
            and Fraction(c_full["total_usd_exact"]) <= FULL11_BUDGET_CAP_USD <= PHASE1_HARD_BUDGET_CAP_USD
            and FULL10_BUDGET_CAP_USD == Fraction(3961, 100)
            and c_full["total_cents"] == 4346
            and c_full["cpu_basic_hours"] == "1"
            and c_full["h200_hours"] == "0",
            "FULL_BUDGET",
            str(c_full),
        )
        # Explicit tier_label, paid_specs_count=7/11, families_covered=8/9, standby_zero_cost_reuse
        require(
            c_core["tier_label"] == "core8f_7_paid_specs_plus_inkling_reuse_8_families"
            and c_core["paid_specs_count"] == 7
            and c_core["families_covered"] == 8
            and c_core["standby_zero_cost_reuse"] == ["siliinkling2_mini_v2"]
            and c_full["tier_label"] == "full11_11_specs_10_family_ids_9_lineages"
            and c_full["families_covered"] == 9
            and c_full["family_ids_covered"] == 10,
            "CHK_COST_META",
            f"core={c_core}, full={c_full}",
        )
        # Verify unified cost_summary schema (items, headroom_usd_exact, hard_cap_headroom_usd_exact)!
        require(
            c_core["headroom_usd_exact"] == "1/200"
            and c_core["tier_headroom_usd_exact"] == "1/200"
            and c_core["hard_cap_headroom_usd_exact"] == "6003/200"
            and len(c_core["items"]) == 7
            and c_full["headroom_usd_exact"] == "0"
            and c_full["tier_headroom_usd_exact"] == "0"
            and c_full["hard_cap_headroom_usd_exact"] == "827/50"
            and len(c_full["items"]) == 11,
            "CHK_COST_SCHEMA",
            f"core={c_core}, full={c_full}",
        )
        for sp_chk in PHASE1_FAMILIES:
            t1_m = spec_stage_timeout_minutes(sp_chk, stage=1)
            c_tot = Fraction(t1_m, 60) * HF_JOB_PRICE_PER_HR[sp_chk.hf_job_flavor]
            if sp_chk.hf_job_stage2_flavor and sp_chk.hf_job_stage2_hours_num > 0:
                c_tot += Fraction(spec_stage_timeout_minutes(sp_chk, stage=2), 60) * HF_JOB_PRICE_PER_HR[sp_chk.hf_job_stage2_flavor]
            require(c_tot == spec_exact_cost_usd(sp_chk), "CHK_TIMEOUT_MISMATCH", sp_chk.slug)
        require(MAX_SAFETENSORS_SHARD_BYTES >= 64 * (1024 ** 3) and MAX_SLQW_ARCHIVE_BYTES == 32 * (1024 ** 3), "CHK_CAPS", "caps too low")
        # `build_hf_job_command` resolved path, cpu-basic Stage-2, and portable $HOME expansion
        cmd_mlabs = build_hf_job_command(PHASE1_FAMILIES[0], stage=1, namespace="example-org", dry_run=False)
        sep_i = cmd_mlabs.index("--")
        require(cmd_mlabs[:4] == ["hf", "jobs", "uv", "run"] and "--detach" in cmd_mlabs[:sep_i]
                and "--dry-run" not in cmd_mlabs and "--format" in cmd_mlabs[:sep_i]
                and os.path.isabs(cmd_mlabs[sep_i + 1]) and Path(cmd_mlabs[sep_i + 1]).is_file()
                and "--namespace" in cmd_mlabs[sep_i + 1:] and "example-org" in cmd_mlabs[sep_i + 1:],
                "CHK_CMD_BAD", str(cmd_mlabs))
        cmd_s2 = build_hf_job_command(PHASE1_FAMILIES[0], stage=2, namespace="example-org", dry_run=True)
        require(
            "--flavor" in cmd_s2 and cmd_s2[cmd_s2.index("--flavor") + 1] == "cpu-basic"
            and cmd_s2[cmd_s2.index("--timeout") + 1] == "60m"
            and "--live-stage2-verify" in cmd_s2
            and "--live-eval-lora" not in cmd_s2
            and "--staging-revision" in cmd_s2
            and "--device" in cmd_s2 and cmd_s2[cmd_s2.index("--device") + 1] == "cpu",
            "CHK_STAGE2_CMD",
            str(cmd_s2),
        )
        # Stage-1-only specs (9/10) deliver directly to private `--target-repo` (0 orphaned -staging repos)
        cmd_s1_only = build_hf_job_command(PHASE1_FAMILIES[1], stage=1, namespace="example-org", dry_run=True)
        require(
            "--target-repo" in cmd_s1_only and cmd_s1_only[cmd_s1_only.index("--target-repo") + 1] == "example-org/siligemma4-31b-v2"
            and "--staging-repo" not in cmd_s1_only,
            "CHK_DIRECT_TARGET",
            str(cmd_s1_only),
        )
        # 30 symmetric strip prefixes + consistent Qwen4 KV notes (no packed_q5 KV contradiction)
        require(len(_STRIP_PREFIXES) == 30, "CHK_STRIP_COUNT", f"got {len(_STRIP_PREFIXES)}")
        require("NVFP4 KV cache" in PHASE1_FAMILIES[0].notes and "packed_q5 KV" not in PHASE1_FAMILIES[0].notes,
                "CHK_QWEN4_NOTES", PHASE1_FAMILIES[0].notes)
        cmd_port = build_hf_job_command(PHASE1_FAMILIES[0], stage=1, namespace="example-org", dry_run=True, portable_home=True)
        require(cmd_port[cmd_port.index("--") + 1].startswith(("$HOME/", "/")), "CHK_PORTABLE", str(cmd_port))
        exp_argv = expand_plan_command_argv(["hf", "jobs", "uv", "run", "--", "$HOME/x/p.py", "${HOME}/y"], env={"HOME": "/tmp/h_test"})
        require(exp_argv == ["hf", "jobs", "uv", "run", "--", "/tmp/h_test/x/p.py", "/tmp/h_test/y"], "CHK_EXPAND", str(exp_argv))
        muse_spec = next(s for s in PHASE1_FAMILIES if s.slug == "silimuse_30b_v2")
        require(bool(build_v5_routing_fields(muse_spec)["attn_mask"] & ATTN_MASK_NOPE), "CHK_MUSE_NOPE", "missing NOPE bit")
        eka1_spec = next(s for s in PHASE1_FAMILIES if s.slug == "silieka1_26b_v2")
        eka1_rf = build_v5_routing_fields(eka1_spec)
        eka1_bd = compute_exact_budget(eka1_spec)
        require(
            eka1_rf["family_id"] == FAMILY_IDS["eka1_mla_latent_moe"] == 10
            and eka1_rf["attn_mask"] == (ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA) == 0x25
            and eka1_rf["ssm_kind"] == SSM_KIND_IDS["mamba2"]
            and eka1_rf["global_head_dim"] == 320
            and eka1_bd["total_vram_bytes"] == 7_667_264_384
            and eka1_bd["host_ram_bytes"] == 1_246_502_912
            and eka1_bd["global_kv_bytes_per_tok"] == 1080
            and _select_codec_for_tensor("model.decoder.layers.1.mlp.router.weight", (128, 2688), eka1_spec) == "FP32_RAW"
            and _select_codec_for_tensor("model.decoder.layers.1.mlp.experts.0.linear_fc2.weight", (1344, 2688), eka1_spec) == "D4_SHIFT256_H64"
            and _select_codec_for_tensor("model.embedding.word_embeddings.weight", (256000, 2688), eka1_spec) == "MXFP8_G32"
            and _select_codec_for_tensor("output_layer.weight", (256000, 2688), eka1_spec) == "E8_H64",
            "CHK_EKA1_ROUTING_BUDGET",
            f"rf={eka1_rf}, bd={eka1_bd}",
        )

        # Qwen4 PLE tables MUST route to D4_SHIFT256_H64 (2.125 bpw, NOT E8_H64 4.125 bpw!), matching exact 5,440,121,856 B!
        qwen4_spec = next(s for s in PHASE1_FAMILIES if s.slug == "siliqwen4_v2_b2pro")
        require(
            _select_codec_for_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", (64, 64), qwen4_spec) == "D4_SHIFT256_H64"
            and (20_480_458_752 * 17) // 64 == 5_440_121_856,
            "CHK_QWEN4_PLE_CODEC",
            "Qwen4 PLE must route to D4_SHIFT256_H64",
        )

        # Strict HF job stage parsing (NEVER scans unstructured stderr!)
        require(parse_hf_job_stage("", "WARNING: transient network error") is None, "CHK_STDERR_NOISE", "stderr leaked into stage")
        require(parse_hf_job_stage("transient warning error in logs", "") is None, "CHK_UNSTRUCTURED", "unstructured text matched")
        require(parse_hf_job_stage('{"status":{"stage":"COMPLETED"}}', "error") == "COMPLETED", "CHK_JSON", "json parse failed")
        require(parse_hf_job_stage("stage: FAILED\n", "") == "FAILED", "CHK_KV", "kv parse failed")

        # MoE intermediate size fallback + top_k_experts / n_routed_experts extraction across all MoE families
        gpt_oss_sp = next(s for s in PHASE1_FAMILIES if s.slug == "siligptoss_20b_v2")
        ink_sp = next(s for s in PHASE1_FAMILIES if s.slug == "siliinkling2_mini_v2")
        g4_moe_sp = next(s for s in PHASE1_FAMILIES if s.slug == "siligemma4_26b_a4b_v2")
        arch_gpt = extract_config_arch_fields({"model_type": "gpt_oss", "intermediate_size": 2880, "num_local_experts": 32, "num_experts_per_tok": 4}, gpt_oss_sp)
        arch_ink = extract_config_arch_fields({"model_type": "inkling2", "intermediate_size": 1152, "n_routed_experts": 128, "num_experts_per_tok": 8}, ink_sp)
        arch_g4m = extract_config_arch_fields({"model_type": "gemma4", "text_config": {"top_k_experts": 8, "num_experts": 128, "moe_intermediate_size": 704}}, g4_moe_sp)
        # Hybrid MoE with dense intermediate_size=8192 and NO moe_intermediate_size MUST prefer spec.moe_intermediate_size (512)!
        arch_q4_hyb = extract_config_arch_fields({"model_type": "qwen4_moe", "intermediate_size": 8192, "num_experts": 256}, qwen4_spec)
        require(
            arch_gpt["moe_intermediate_size"] == 2880 and arch_gpt["num_experts"] == 32
            and arch_ink["moe_intermediate_size"] == 1152 and arch_ink["num_experts"] == 128
            and arch_g4m["moe_intermediate_size"] == 704 and arch_g4m["top_k"] == 8
            and arch_q4_hyb["moe_intermediate_size"] == 512,
            "CHK_MOE_ARCH",
            f"gpt={arch_gpt}, ink={arch_ink}, g4m={arch_g4m}, q4_hyb={arch_q4_hyb}",
        )

        # Helper to construct a real HF WordLevel tokenizer.json (compatible with both Rust `tokenizers` and bare-Python stdlib)
        _mock_vocab_words = [
            "<unk>", "the", "a", "an", "in", "on", "of", "to", "and", "by", "is", "as", "with", "for", "that", "while",
            "lattice", "d4", "vector", "grid", "sum", "even", "shift", "dual", "zero", "rotation", "transformer", "inference",
            "memory", "matrix", "bandwidth", "decode", "latency", "quantization", "weight", "residual", "output", "logits",
            "teacher", "context", "attention", "state", "ring", "layers", "global", "key", "bias", "query", "cache", "experts",
            "token", "sparse", "device", "host", "formal", "verification", "invariant", "overflow", "finite", "error", "code",
            "embedding", "tables", "perplexity",
        ]
        _mock_tok_json = json.dumps({
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [{"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}],
            "normalizer": {"type": "Lowercase"},
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": None,
            "decoder": None,
            "model": {"type": "WordLevel", "vocab": {w: i for i, w in enumerate(_mock_vocab_words)}, "unk_token": "<unk>"},
        })

        # Full synthetic upstream fixture with real HF tokenizer.json, real embed_tokens + o_proj + lm_head ([64,64]),
        # F8_E4M3 + 2-D scale_inv, I64, U8 MXFP4, U8 NVFP4 + _amax + _outer_scale_denominator, L20 MXFP8,
        # 3-D MoE, all previously-missed vision/MM prefixes, and poisoned consolidated.safetensors!
        mock_src = td / "mock_model"
        mock_src.mkdir()
        (mock_src / "config.json").write_text(json.dumps({
            "model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {"bos_token_id": 2, "eos_token_id": [1, 106], "num_hidden_layers": 30, "hidden_size": 64, "vocab_size": 64, "top_k_experts": 8, "num_experts": 128, "moe_intermediate_size": 704},
        }), encoding="utf-8")
        (mock_src / "tokenizer.json").write_text(_mock_tok_json, encoding="utf-8")
        b_emb = struct.pack("<4096f", *[0.18 * math.sin(0.03 * i + 0.1) for i in range(64 * 64)])
        b_oproj = struct.pack("<4096f", *[0.16 * math.cos(0.02 * i + 0.2) for i in range(64 * 64)])
        b_lmh = struct.pack("<4096f", *[0.17 * math.sin(0.04 * i + 0.3) for i in range(64 * 64)])
        b_moe3d = struct.pack("<512f", *[0.2 * math.sin(0.05 * i) for i in range(512)])  # [2, 4, 64]
        b_f8 = bytes([0x38 + (i % 8) for i in range(256)])  # [4, 64] F8_E4M3
        b_scinv_2d = struct.pack("<4f", 0.25, 0.5, 1.0, 2.0)  # 2-D [2, 2] blockwise scale_inv
        b_i64 = struct.pack("<4q", 7, 11, 13, 17)
        b_mx_blk = bytes([0x21] * (1 * 4 * 2 * 16))  # [E=1, M=4, nb=2, 16] -> [4, 64]
        b_mx_sc = bytes([126] * (1 * 4 * 2))         # UE8M0 scale = 0.5
        # Inkling-2-Mini NVFP4 w13_weight with per-expert _amax=[0.125, 0.375] (exact 3.0x ratio!)
        b_nv_w = bytes([0x32] * (2 * 4 * 32))        # [E=2, M=4, K/2=32] -> [2, 4, 64]
        b_nv_sc = bytes([0x38] * (2 * 4 * 4))        # F8_E4M3 scale = 1.0
        b_nv_amax = struct.pack("<2f", 0.125, 0.375)
        b_nv_od = struct.pack("<f", 2.0)
        # Inkling-2-Mini L20-23 MXFP8 F8_E4M3 + U8 UE8M0 scale (expert 0: 125 -> 0.25; expert 1: 129 -> 4.0; exact 16x ratio!)
        b_mxfp8_w = bytes([0x38] * (2 * 4 * 64))     # F8_E4M3 = 1.0
        b_mxfp8_sc = bytes([125] * (1 * 4 * 2) + [129] * (1 * 4 * 2))  # [E=2, M=4, K/32=2]
        # ModelOpt NVFP4 *_scale_2 companion
        b_nv2_w = bytes([0x22] * (4 * 32))           # [4, 32] -> [4, 64]
        b_nv2_sc = bytes([0x38] * (4 * 4))
        b_nv2_s2 = struct.pack("<f", 0.25)
        b_nrm = struct.pack("<64f", *[1.0] * 64)
        chunks_st = [
            ("model.embed_tokens.weight", "F32", [64, 64], b_emb),
            ("model.layers.0.self_attn.o_proj.weight", "F32", [64, 64], b_oproj),
            ("lm_head.weight", "F32", [64, 64], b_lmh),
            ("model.layers.0.experts.down_proj", "F32", [2, 4, 64], b_moe3d),
            ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", [4, 64], b_f8),
            ("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", [2, 2], b_scinv_2d),
            ("model.ple.step_counter", "I64", [4], b_i64),
            ("model.layers.1.mlp.experts.gate_up_proj_blocks", "U8", [1, 4, 2, 16], b_mx_blk),
            ("model.layers.1.mlp.experts.gate_up_proj_scales", "U8", [1, 4, 2], b_mx_sc),
            ("model.layers.2.mlp.experts.w13_weight", "U8", [2, 4, 32], b_nv_w),
            ("model.layers.2.mlp.experts.w13_weight_scale", "F8_E4M3", [2, 4, 4], b_nv_sc),
            ("model.layers.2.mlp.experts.w13_weight_amax", "F32", [2], b_nv_amax),
            ("model.layers.2.mlp.experts.w13_weight_outer_scale_denominator", "F32", [1], b_nv_od),
            ("model.layers.20.mlp.experts.w13_weight", "F8_E4M3", [2, 4, 64], b_mxfp8_w),
            ("model.layers.20.mlp.experts.w13_weight_scale", "U8", [2, 4, 2], b_mxfp8_sc),
            ("model.layers.3.self_attn.k_proj.weight", "U8", [4, 32], b_nv2_w),
            ("model.layers.3.self_attn.k_proj.weight_scale", "F8_E4M3", [4, 4], b_nv2_sc),
            ("model.layers.3.self_attn.k_proj.weight_scale_2", "F32", [1], b_nv2_s2),
            ("model.layers.0.self_attn.q_l2_clip.scale", "F32", [64], b_nrm),
            ("model.norm.weight", "F32", [64], b_nrm),
            # All vision/MM/audio/MTP prefixes that MUST be stripped:
            ("vision_tower.strip_me", "F32", [64], b_nrm),
            ("model.vision_tower.encoder.weight", "F32", [64], b_nrm),
            ("model.embed_vision.patch.weight", "F32", [64], b_nrm),
            ("model.vision_adapter.proj.weight", "F32", [64], b_nrm),
            ("model.vision_projection.linear.weight", "F32", [64], b_nrm),
            ("multi_modal_projector.linear.weight", "F32", [64], b_nrm),
            ("model.audio_tower.conv.weight", "F32", [64], b_nrm),
            ("model.language_model.vision_tower.patch.weight", "F32", [64], b_nrm),
            ("model.language_model.visual.patch.weight", "F32", [64], b_nrm),
            ("model.language_model.vision_model.enc.weight", "F32", [64], b_nrm),
            ("model.language_model.multi_modal_projector.lin.weight", "F32", [64], b_nrm),
            ("model.language_model.audio_tower.enc.weight", "F32", [64], b_nrm),
            ("model.language_model.embed_vision.tok.weight", "F32", [64], b_nrm),
            ("mtp_head.proj.weight", "F32", [64], b_nrm),
        ]
        st_meta_d: dict[str, Any] = {}
        st_body = bytearray()
        for nm_c, dt_c, sh_c, raw_c in chunks_st:
            s0_c = len(st_body)
            st_body.extend(raw_c)
            st_meta_d[nm_c] = {"dtype": dt_c, "shape": sh_c, "data_offsets": [s0_c, len(st_body)]}
        st_hdr = canonical_json_bytes(st_meta_d)
        (mock_src / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(st_hdr)) + st_hdr + bytes(st_body))
        # Poison consolidated.safetensors so reading it would immediately crash (proves index dedup!)
        (mock_src / "consolidated.safetensors").write_bytes(b"CORRUPT_IF_NOT_SKIPPED")
        (mock_src / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {nm_c: "model-00001-of-00001.safetensors" for nm_c, _, _, _ in chunks_st}}),
            encoding="utf-8",
        )

        hub_log: list[tuple[str, str]] = []
        hub_mem: dict[str, dict[str, bytes]] = {}

        class _MockHubClient:
            def __init__(self, fail_upload_repo: str | None = None) -> None:
                self.fail_upload_repo = fail_upload_repo

            def create_repo(self, *, repo_id: str, repo_type: str = "model", private: bool = True, exist_ok: bool = True) -> None:
                require(private is True, "HUB_PRIVATE", repo_id)
                hub_log.append(("create_repo", repo_id))
                hub_mem.setdefault(repo_id, {})

            def upload_folder(self, *, repo_id: str, repo_type: str = "model", folder_path: str, commit_message: str = "") -> dict[str, str]:
                hub_log.append(("upload_folder", repo_id))
                if self.fail_upload_repo and repo_id == self.fail_upload_repo:
                    raise RuntimeError("HTTP 502 Bad Gateway (simulated Stage-2 abort)")
                hub_mem[repo_id] = {p.name: p.read_bytes() for p in Path(folder_path).iterdir() if p.is_file()}
                return {"oid": "b" * 40}

            def snapshot_download(self, *, repo_id: str, revision: str = "main", local_dir: str) -> str:
                hub_log.append(("snapshot_download", f"{repo_id}@{revision}"))
                for fn_m, dat_m in hub_mem[repo_id].items():
                    (Path(local_dir) / fn_m).write_bytes(dat_m)
                return local_dir

            def delete_repo(self, *, repo_id: str, repo_type: str = "model", missing_ok: bool = True) -> None:
                hub_log.append(("delete_repo", repo_id))
                hub_mem.pop(repo_id, None)

        mock_hub = _MockHubClient()
        mock_nvml = _SyntheticNvmlProvider([NvmlSample(0.0, 1500, 6001, 55.0, 64, 0x0, 1000.0, 8192.0)])
        td_hooks: list[dict[str, Any]] = []
        mock_out = td / "staged_gemma_moe"
        lp_res = run_live_pack(
            slug="siligemma4_26b_a4b_v2", model_dir=mock_src, out_dir=mock_out, namespace="example-org",
            confirm_paid_run=True, target_repo="example-org/siligemma4-26b-a4b-v2",
            hub_client=mock_hub, prefer_torch=False,
            env={"HF_JOB_ID": "mock-hf-job-001", "HF_TOKEN": "tok"},
            nvml_monitor=mock_nvml, calib_tokens=100, teardown_hook=td_hooks.append,
        )
        # Packed tensors: embed(1) + o_proj(1) + lm_head(1) + 2 experts(3D MoE) + 1 F8 q_proj + 1 I64 + 1 MXFP4 + 2 NVFP4(_amax) + 2 MXFP8(L20) + 1 NVFP4(_scale_2) + 1 q_l2_clip.scale + 1 norm = 15 (14 stripped, ALL scales consumed!)
        require(lp_res["stripped_tensors"] == 14 and lp_res["tensor_count"] == 15 and lp_res["sha256sums_entries"] == 5
                and lp_res["delivery_mode"] == "stage1_direct_private_target"
                and lp_res["stage2_standalone_verify_status"] == "NOT_RUN",
                "MOCK_LIVE_PACK_RES", str(lp_res))
        # Stage-1-only card MUST honestly declare Stage-2 standalone verify: NOT_RUN (never claim SQNR ran!)
        g4_card_txt = (mock_out / "README.md").read_text(encoding="utf-8")
        require(
            "Stage-2 standalone verify: NOT_RUN" in g4_card_txt
            and "NOT_RUN_IN_STAGE1" in g4_card_txt
            and "Stage-2 standalone verification checked" not in g4_card_txt,
            "CHK_STAGE1_ONLY_CARD",
            g4_card_txt,
        )
        v5_neg.append(_expect_error("AMBIGUOUS_STAGE1_REPO", lambda: run_live_pack(
            slug="siligemma4_26b_a4b_v2", model_dir=mock_src, out_dir=td / "o_ambig_repo",
            confirm_paid_run=True, staging_repo="example-org/a-staging", target_repo="example-org/a",
            prefer_torch=False, env={"HF_JOB_ID": "j-ambig"},
        )))
        require(lp_res["architecture"]["eos_token_id"] == 1 and lp_res["hub_staging"]["uploaded"] is True,
                "MOCK_LIVE_PACK_HUB_OR_EOS", str(lp_res))
        require(lp_res["nvml_telemetry"]["nvml_avg_power_w"] == 55.0
                and lp_res["nvml_telemetry"]["energy_disclaimer"] == ENERGY_DISCLAIMER_VERBATIM
                and lp_res["nvml_telemetry"]["energy_j_per_tok"] is not None
                and lp_res["nvml_telemetry"]["energy_tok_per_j"] is not None
                and lp_res["nvml_telemetry"]["energy_wh_run"] is not None,
                "MOCK_NVML_ENERGY", str(lp_res["nvml_telemetry"]))
        require(len(td_hooks) == 1 and td_hooks[0]["failed"] is False and "teardown_complete" in td_hooks[0]["events"],
                "MOCK_LIVE_PACK_TD", str(td_hooks))

        # Open packed .slqw v5 via Slqw5ArchiveLoader & verify Inkling _amax 3x ratio, L20 MXFP8 16x ratio, 0 orphan scale tensors!
        arc_p = mock_out / "siligemma4_26b_a4b_v2.slqw"
        with Slqw5ArchiveLoader(arc_p, engine=engine) as v5_ldr:
            rd = v5_ldr.routing_descriptor()
            require(rd["version"] == SLQW_VERSION_V5 and rd["v5_ext"]["family_id"] == FAMILY_IDS["gemma4_moe"]
                    and rd["tensor_count"] == 15 and CODEC_D4_SHIFT256_H64 in rd["codecs_used"]
                    and CODEC_INT64_RAW in rd["codecs_used"],
                    "CHK_V5_LOADER", str(rd))
            # Zero orphan weight_scale / weight_amax tensors in packed archive!
            require(not any(k.endswith(("_weight_scale", "_weight_amax", "_scale_inv", "_scale_2", "_outer_scale_denominator")) for k in v5_ldr.tensors),
                    "CHK_ORPHAN_SCALE", str(sorted(v5_ldr.tensors.keys())))
            # Every packed tensor (including 4-D MXFP4 `*_blocks` expert slice!) must record truthful upstream_dtype!
            v5_t_by_name = {t["name"]: t for t in v5_ldr.manifest["tensors"]}
            require(
                all(isinstance(t.get("upstream_dtype"), str) and len(t["upstream_dtype"]) > 0 for t in v5_ldr.manifest["tensors"])
                and v5_t_by_name["model.layers.1.mlp.experts.gate_up_proj.expert_0"]["upstream_dtype"] == "U8",
                "CHK_MXFP4_4D_UPSTREAM_DTYPE",
                str(v5_t_by_name.get("model.layers.1.mlp.experts.gate_up_proj.expert_0")),
            )
            require(v5_ldr.tensors["model.layers.0.experts.down_proj.expert_0"][2] == CODEC_D4_SHIFT256_H64, "CHK_MOE_CODEC", "not D4")
            dq_exp0 = v5_ldr.dequant_tensor_f32("model.layers.0.experts.down_proj.expert_0")
            require(len(dq_exp0) == 256 and all(math.isfinite(x) for x in dq_exp0), "CHK_DEQUANT", "bad dequant")
            dq_i64 = v5_ldr.dequant_tensor_f32("model.ple.step_counter")
            require(dq_i64 == [7.0, 11.0, 13.0, 17.0], "CHK_I64_VALUES", str(dq_i64))
            # Verify Inkling NVFP4 _amax per-expert 3.0x ratio & L20 MXFP8 UE8M0 16.0x ratio survived quantization!
            dq_nv0 = v5_ldr.dequant_tensor_f32("model.layers.2.mlp.experts.w13_weight.expert_0")
            dq_nv1 = v5_ldr.dequant_tensor_f32("model.layers.2.mlp.experts.w13_weight.expert_1")
            nv_ratio = (sum(abs(x) for x in dq_nv1) / max(sum(abs(x) for x in dq_nv0), 1e-12))
            require(2.4 <= nv_ratio <= 3.6, "CHK_AMAX_RATIO", f"expected ~3.0x ratio from _amax, got {nv_ratio}")
            dq_mxf0 = v5_ldr.dequant_tensor_f32("model.layers.20.mlp.experts.w13_weight.expert_0")
            dq_mxf1 = v5_ldr.dequant_tensor_f32("model.layers.20.mlp.experts.w13_weight.expert_1")
            mxf_ratio = (sum(abs(x) for x in dq_mxf1) / max(sum(abs(x) for x in dq_mxf0), 1e-12))
            require(13.0 <= mxf_ratio <= 19.0, "CHK_MXFP8_RATIO", f"expected ~16.0x ratio from UE8M0 scale, got {mxf_ratio}")
        s_ver = verify_slqw_file_streaming(arc_p)
        require(s_ver["verified"] is True and s_ver["archive_sha256"] == lp_res["archive_sha256"], "CHK_STREAM_VER", str(s_ver))

        # Mocked EKA-1 (A3-MLA + LatentMoE + Mamba-2) E2E: run_live_pack -> eka1_adapter.read_and_verify_slqw5 + Slqw5ArchiveLoader
        def _pack_bf16_vals(vals_f: Sequence[float]) -> bytes:
            out_b = bytearray()
            for vf in vals_f:
                out_b.extend(struct.pack("<f", vf)[2:4])
            return bytes(out_b)

        eka1_cfg_base = {
            "architectures": ["EkaV1ForCausalLM"],
            "model_type": "eka_v1",
            "num_hidden_layers": 52,
            "hidden_size": 128,
            "vocab_size": 64,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "n_shared_experts": 2,
            "moe_latent_size": 64,
            "moe_intermediate_size": 64,
            "q_lora_rank": 64,
            "kv_lora_rank": 256,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "rotary_interleaved": False,
            "rope_theta": 10000.0,
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "mamba_state_dim": 128,
            "mamba_num_groups": 8,
            "mamba_d_conv": 4,
            "bos_token_id": 1,
            "eos_token_id": 2,
        }
        eka1_src = td / "mock_eka1_src"
        eka1_src.mkdir()
        (eka1_src / "config.json").write_text(json.dumps(eka1_cfg_base), encoding="utf-8")
        (eka1_src / "tokenizer.json").write_text(_mock_tok_json, encoding="utf-8")
        eka1_router_w_vals = [rng.uniform(-0.2, 0.2) for _ in range(4 * 128)]
        eka1_tensors = [
            ("model.embedding.word_embeddings.weight", "F32", [64, 128], struct.pack(f"<{64 * 128}f", *[rng.uniform(-0.2, 0.2) for _ in range(64 * 128)])),
            ("output_layer.weight", "F32", [64, 128], struct.pack(f"<{64 * 128}f", *[rng.uniform(-0.2, 0.2) for _ in range(64 * 128)])),
            ("model.decoder.layers.1.mlp.router.weight", "BF16", [4, 128], _pack_bf16_vals(eka1_router_w_vals)),
            ("model.decoder.layers.1.mlp.router.e_score_correction_bias", "F32", [4], struct.pack("<4f", 0.01, -0.02, 0.03, -0.01)),
            ("model.decoder.layers.1.mlp.experts.0.linear_fc2.weight", "F32", [64, 64], struct.pack(f"<{64 * 64}f", *[rng.uniform(-0.2, 0.2) for _ in range(64 * 64)])),
            ("model.decoder.layers.5.self_attention.linear_kv_down_proj.weight", "F32", [320, 128], struct.pack(f"<{320 * 128}f", *[rng.uniform(-0.2, 128.0 / 640.0) for _ in range(320 * 128)])),
            ("mtp.layers.0.eh_proj.weight", "F32", [128, 256], struct.pack(f"<{128 * 256}f", *[0.01] * (128 * 256))),
        ]
        e_hdr: dict[str, Any] = {}
        e_body = bytearray()
        for ename, edt, esh, eraw in eka1_tensors:
            s0_e = len(e_body)
            e_body.extend(eraw)
            e_hdr[ename] = {"dtype": edt, "shape": esh, "data_offsets": [s0_e, len(e_body)]}
        e_hb = canonical_json_bytes(e_hdr)
        (eka1_src / "model.safetensors").write_bytes(struct.pack("<Q", len(e_hb)) + e_hb + bytes(e_body))
        eka1_out = td / "mock_eka1_out"
        lp_eka1 = run_live_pack(
            slug="silieka1_26b_v2", model_dir=eka1_src, out_dir=eka1_out, namespace="example-org",
            confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "job-eka1-mock"},
        )
        require(
            lp_eka1["hygiene"]["leaks"] == 0 and lp_eka1["hygiene"]["prose_hygiene_clean"] is True
            and lp_eka1["stripped_tensors"] == 1 and lp_eka1["tensor_count"] == 6,
            "CHK_EKA1_PACK",
            str(lp_eka1),
        )
        eka1_arc_p = eka1_out / "silieka1_26b_v2.slqw"
        # End-to-end packer -> eka1_adapter.read_and_verify_slqw5 cross-module verification
        eka1_ver = eka1_ad.read_and_verify_slqw5(eka1_arc_p)
        eka1_man = eka1_ver["manifest"]
        eka1_t_by_name = {t["name"]: t for t in eka1_man["tensors"]}
        require(
            eka1_ver["v5_ext"]["family_id"] == 10
            and eka1_ver["v5_ext"]["attn_mask"] == 0x25
            and eka1_ver["v5_ext"]["n_global_attn_layers"] == 6
            and eka1_ver["v5_ext"]["n_ssm_layers"] == 23
            and eka1_ver["v5_ext"]["global_head_dim"] == 320
            and eka1_man["mla_ext"]["compressed_kv_elems_per_tok_per_layer"] == 320
            and eka1_man["mla_ext"]["layer_indices"] == [5, 12, 19, 26, 33, 42]
            and eka1_man["codec_histogram"] == {"D4_SHIFT256_H64": 1, "E8_H64": 2, "FP32_RAW": 2, "MXFP8_G32": 1}
            and eka1_man["header_contract"] == eka1_ad.HEADER_ABI_CONTRACT
            and eka1_man["latent_moe_ext"]["router_weight_upstream_dtype"] == "BF16"
            and eka1_man["latent_moe_ext"]["router_weight_promotion"] == "BF16_to_FP32_RAW_lossless_upcast"
            and eka1_man["latent_moe_ext"]["router_bias_upstream_dtype"] == "F32"
            and eka1_t_by_name["model.embedding.word_embeddings.weight"]["placement"] == "CPU"
            and eka1_t_by_name["output_layer.weight"]["placement"] == "GPU"
            and eka1_t_by_name["model.decoder.layers.1.mlp.router.weight"]["upstream_dtype"] == "BF16",
            "CHK_EKA1_E2E_VERIFIER",
            str(eka1_man),
        )
        with Slqw5ArchiveLoader(eka1_arc_p, engine=engine) as eka1_ldr:
            erd = eka1_ldr.routing_descriptor()
            require(
                erd["version"] == SLQW_VERSION_V5
                and erd["v5_ext"]["family_id"] == 10
                and erd["v5_ext"]["attn_mask"] == 0x25
                and erd["v5_ext"]["global_head_dim"] == 320
                and erd["mla_ext"]["global_kv_heads"] == 1
                and erd["mla_ext"]["compressed_kv_elems_per_tok_per_layer"] == 320
                and erd["mla_ext"]["rotary_interleaved"] is False
                and erd["header_contract"] == eka1_ad.HEADER_ABI_CONTRACT
                and erd["latent_moe_ext"]["router_weight_upstream_dtype"] == "BF16"
                and erd["latent_moe_ext"]["router_weight_promotion"] == "BF16_to_FP32_RAW_lossless_upcast"
                and eka1_ldr.tensors["model.decoder.layers.1.mlp.router.weight"][2] == CODEC_FP32_RAW
                and eka1_ldr.tensors["model.decoder.layers.1.mlp.experts.0.linear_fc2.weight"][2] == CODEC_D4_SHIFT256_H64
                and eka1_ldr.tensors["model.embedding.word_embeddings.weight"][2] == CODEC_MXFP8_G32
                and eka1_ldr.tensors["output_layer.weight"][2] == CODEC_E8_H64,
                "CHK_EKA1_LOADER",
                str(erd),
            )

        # Truthful router dtype inspection (F32 router weight must not be misreported as hardcoded BF16)
        eka1_f32_src = td / "mock_eka1_f32_src"
        eka1_f32_src.mkdir()
        (eka1_f32_src / "config.json").write_text(json.dumps(eka1_cfg_base), encoding="utf-8")
        (eka1_f32_src / "tokenizer.json").write_text(_mock_tok_json, encoding="utf-8")
        eka1_f32_tensors = [
            ("model.embedding.word_embeddings.weight", "F32", [64, 128], struct.pack(f"<{64 * 128}f", *[0.1] * (64 * 128))),
            ("model.decoder.layers.1.mlp.router.weight", "F32", [4, 128], struct.pack(f"<{4 * 128}f", *eka1_router_w_vals)),
        ]
        ef_hdr: dict[str, Any] = {}
        ef_body = bytearray()
        for ename, edt, esh, eraw in eka1_f32_tensors:
            s0_e = len(ef_body)
            ef_body.extend(eraw)
            ef_hdr[ename] = {"dtype": edt, "shape": esh, "data_offsets": [s0_e, len(ef_body)]}
        ef_hb = canonical_json_bytes(ef_hdr)
        (eka1_f32_src / "model.safetensors").write_bytes(struct.pack("<Q", len(ef_hb)) + ef_hb + bytes(ef_body))
        eka1_f32_out = td / "mock_eka1_f32_out"
        run_live_pack(
            slug="silieka1_26b_v2", model_dir=eka1_f32_src, out_dir=eka1_f32_out, namespace="example-org",
            confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "job-eka1-f32"},
        )
        eka1_f32_ver = eka1_ad.read_and_verify_slqw5(eka1_f32_out / "silieka1_26b_v2.slqw")
        require(
            eka1_f32_ver["manifest"]["latent_moe_ext"]["router_weight_upstream_dtype"] == "F32"
            and eka1_f32_ver["manifest"]["latent_moe_ext"]["router_weight_promotion"] == "F32_to_FP32_RAW_exact_copy"
            and eka1_f32_ver["manifest"]["latent_moe_ext"]["router_bias_upstream_dtype"] == "NOT_OBSERVED",
            "CHK_EKA1_F32_ROUTER_DTYPE",
            str(eka1_f32_ver["manifest"]["latent_moe_ext"]),
        )

        # Slqw5ArchiveLoader must fail closed when MLA archive omits mla_ext or compressed_kv_elems_per_tok_per_layer
        p_no_mla_ext = td / "eka1_no_mla_ext.slqw"
        write_slqw5_archive_py(
            p_no_mla_ext, b"\x00" * 64, [],
            family_id=FAMILY_IDS["eka1_mla_latent_moe"],
            attn_mask=ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA,
            ssm_kind=SSM_KIND_IDS["mamba2"], ffn_act=FFN_ACT_IDS["silu"],
            n_global_attn_layers=6, n_ssm_layers=23, swa_window=0, global_head_dim=320,
            arch={**QWEN4_ARCH, "num_layers": 52},
        )
        v5_neg.append(_expect_error("SLQW_BAD_MLA_CONTRACT", lambda: Slqw5ArchiveLoader(p_no_mla_ext, engine=engine)))
        p_no_comp = td / "eka1_no_comp.slqw"
        write_slqw5_archive_py(
            p_no_comp, b"\x00" * 64, [],
            family_id=FAMILY_IDS["eka1_mla_latent_moe"],
            attn_mask=ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA,
            ssm_kind=SSM_KIND_IDS["mamba2"], ffn_act=FFN_ACT_IDS["silu"],
            n_global_attn_layers=6, n_ssm_layers=23, swa_window=0, global_head_dim=320,
            arch={**QWEN4_ARCH, "num_layers": 52},
            extra_manifest={"mla_ext": {
                "kv_lora_rank": 256, "qk_rope_head_dim": 64, "global_kv_heads": 1,
                "global_head_dim": 320, "global_k_eq_v": True, "rotary_interleaved": False,
            }},
        )
        v5_neg.append(_expect_error("SLQW_BAD_MLA_CONTRACT", lambda: Slqw5ArchiveLoader(p_no_comp, engine=engine)))

        # Standalone v5_hf_packer.py (`_STANDALONE_MODE=True`) strict JSON & header parity subprocess check
        sa_probe_code = (
            "import importlib.util, struct, sys\n"
            "spec = importlib.util.spec_from_file_location('v5_sa', sys.argv[1])\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['v5_sa'] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "if not mod._STANDALONE_MODE: raise SystemExit('NOT_STANDALONE')\n"
            "cases = [\n"
            "  (b'{\"a\":1,\"a\":2}', 'JSON_DUP_KEY'),\n"
            "  (b'{\"x\":1e999}', 'JSON_FLOAT_NONFINITE'),\n"
            "  (b'{\"x\":1e-999}', 'JSON_FLOAT_UNDERFLOW'),\n"
            "  (b'{\"x\":NaN}', 'JSON_BAD_CONST'),\n"
            "  (b'{\"x\":1}\\r\\n', 'JSON_CRLF'),\n"
            "  (b'{\"x\":' + b'9' * 4097 + b'}', 'JSON_INT_DIGITS'),\n"
            "]\n"
            "for raw, want in cases:\n"
            "  try:\n"
            "    mod.load_json_strict_bytes(raw)\n"
            "    raise SystemExit(f'MISS:{want}')\n"
            "  except mod.SiliVerticalError as e:\n"
            "    if e.code != want: raise SystemExit(f'CODE:{want}:{e.code}')\n"
            "hdr_base = bytearray(mod._SLQW5_HDR_STRUCT.pack(\n"
            "  mod.SLQW_MAGIC, mod.SLQW_VERSION_V5, mod.SLQW_HEADER_BYTES, 2, 0,\n"
            "  52, 2688, 65536, 128, 8, 1856, 1, 0, 0, 0, 0, 1, 2, 128, 0, 1,\n"
            "  256, 64, 320, 64, 0, 0, 0, 0, b'\\x00'*32,\n"
            "  10, 0x25, 2, 1, 0, 23, 0, 320, b'\\x00'*60))\n"
            "try:\n"
            "  mod.parse_slqw_header_py(bytes(hdr_base))\n"
            "  raise SystemExit('MISS:MLA_NGLOBAL0')\n"
            "except mod.SiliVerticalError as e:\n"
            "  if e.code != 'SLQW5_BAD_HEADER': raise SystemExit(f'CODE:NGLOBAL0:{e.code}')\n"
            "hdr_lsum = bytearray(mod._SLQW5_HDR_STRUCT.pack(\n"
            "  mod.SLQW_MAGIC, mod.SLQW_VERSION_V5, mod.SLQW_HEADER_BYTES, 2, 0,\n"
            "  40, 2688, 65536, 0, 0, 0, 1, 0, 0, 0, 0, 1, 2, 0, 0, 1,\n"
            "  256, 64, 320, 64, 0, 0, 0, 0, b'\\x00'*32,\n"
            "  9, 0x01, 1, 1, 16, 48, 0, 256, b'\\x00'*60))\n"
            "try:\n"
            "  mod.parse_slqw_header_py(bytes(hdr_lsum))\n"
            "  raise SystemExit('MISS:LSUM')\n"
            "except mod.SiliVerticalError as e:\n"
            "  if e.code != 'SLQW5_BAD_HEADER': raise SystemExit(f'CODE:LSUM:{e.code}')\n"
            "import hashlib, pathlib, tempfile, zlib\n"
            "with tempfile.TemporaryDirectory(prefix='sv_sa_w_') as _satd:\n"
            "  _sap = pathlib.Path(_satd) / 'pay.bin'\n"
            "  _payb = b'\\x00' * 64\n"
            "  _sap.write_bytes(_payb)\n"
            "  _pcrc = zlib.crc32(_payb) & 0xFFFFFFFF\n"
            "  _psha = hashlib.sha256(_payb).digest()\n"
            "  _tm = [{'name': 'n', 'offset': 0, 'nbytes': 64, 'codec': 'FP32_RAW', 'codec_id': 5, 'placement': 'GPU', 'shape': [16]}]\n"
            "  for _bad_sku in (99, True):\n"
            "    try:\n"
            "      mod.write_slqw5_from_payload_file_py(\n"
            "        pathlib.Path(_satd) / f'bad_{_bad_sku}.slqw', _sap, 64, _pcrc, _psha, _tm,\n"
            "        family_id=1, attn_mask=1, ssm_kind=1, ffn_act=1, n_global_attn_layers=10, n_ssm_layers=30,\n"
            "        swa_window=0, global_head_dim=256, sku_id=_bad_sku)\n"
            "      raise SystemExit(f'MISS:SKU_{_bad_sku}')\n"
            "    except mod.SiliVerticalError as e:\n"
            "      if e.code != 'SLQW_BAD_SKU': raise SystemExit(f'CODE:SKU:{e.code}')\n"
            "  _ok_sa = pathlib.Path(_satd) / 'arch_none.slqw'\n"
            "  mod.write_slqw5_from_payload_file_py(\n"
            "    _ok_sa, _sap, 64, _pcrc, _psha, _tm,\n"
            "    family_id=1, attn_mask=1, ssm_kind=1, ffn_act=1, n_global_attn_layers=10, n_ssm_layers=30,\n"
            "    swa_window=0, global_head_dim=256, arch=None)\n"
            "  _sv = mod.verify_slqw_file_streaming(_ok_sa)\n"
            "  if _sv['header']['num_layers'] != 40 or _sv['manifest']['codec_histogram'] != {'FP32_RAW': 1}:\n"
            "    raise SystemExit(f'BAD_SA_ARCH_NONE:{_sv}')\n"
            "for _nf in (float('nan'), float('inf')):\n"
            "  try:\n"
            "    mod._quantize_tensor_bytes([_nf], 'FP32_RAW')\n"
            "    raise SystemExit('MISS:FP32_NF')\n"
            "  except mod.SiliVerticalError as e:\n"
            "    if e.code != 'WEIGHT_NONFINITE': raise SystemExit(f'CODE:FP32_NF:{e.code}')\n"
            "print('SA_STRICT_OK')\n"
        )
        sa_proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", sa_probe_code, str(_SRC_DIR / "sili_vertical" / "v5_hf_packer.py")],
            capture_output=True, text=True, check=False, timeout=30,
        )
        require(
            sa_proc.returncode == 0 and sa_proc.stdout.strip() == "SA_STRICT_OK",
            "CHK_STANDALONE_STRICT_PARITY",
            f"rc={sa_proc.returncode} out={sa_proc.stdout!r} err={sa_proc.stderr!r}",
        )
        v5_neg.append("STANDALONE_STRICT_JSON_AND_HDR_PARITY")

        # P2-2: codecs_ref.write_slqw5_archive_py & write_slqw5_from_payload_file_py emit exact codec_histogram -> read_and_verify_slqw5 PASS
        p_gen_v5 = td / "generic_v5_hist.slqw"
        gen_raw_b = struct.pack("<16f", *[0.25] * 16)
        gen_tmeta = [{
            "name": "model.norm.weight", "codec": "FP32_RAW", "codec_id": CODEC_FP32_RAW,
            "placement": "GPU", "shape": [16], "offset": 0, "nbytes": len(gen_raw_b),
        }]
        write_slqw5_archive_py(
            p_gen_v5, gen_raw_b, gen_tmeta,
            family_id=FAMILY_IDS["qwen4_moe"], attn_mask=ATTN_MASK_GLOBAL,
            ssm_kind=SSM_KIND_IDS["gdn"], ffn_act=FFN_ACT_IDS["silu"],
            n_global_attn_layers=10, n_ssm_layers=30, swa_window=0, global_head_dim=256,
        )
        gen_ver = eka1_ad.read_and_verify_slqw5(p_gen_v5)
        require(
            gen_ver["manifest"]["codec_histogram"] == {"FP32_RAW": 1}
            and gen_ver["v5_ext"]["family_id"] == FAMILY_IDS["qwen4_moe"],
            "CHK_GEN_V5_CODEC_HIST",
            str(gen_ver["manifest"]),
        )
        p_gen_pay = td / "generic_v5_pay.bin"
        p_gen_pay.write_bytes(gen_raw_b)
        p_gen_v5_file = td / "generic_v5_from_file.slqw"
        write_slqw5_from_payload_file_py(
            p_gen_v5_file, p_gen_pay, len(gen_raw_b),
            zlib.crc32(gen_raw_b) & 0xFFFFFFFF, hashlib.sha256(gen_raw_b).digest(), gen_tmeta,
            family_id=FAMILY_IDS["qwen4_moe"], attn_mask=ATTN_MASK_GLOBAL,
            ssm_kind=SSM_KIND_IDS["gdn"], ffn_act=FFN_ACT_IDS["silu"],
            n_global_attn_layers=10, n_ssm_layers=30, swa_window=0, global_head_dim=256,
        )
        gen_ver_f = eka1_ad.read_and_verify_slqw5(p_gen_v5_file)
        require(gen_ver_f["manifest"]["codec_histogram"] == {"FP32_RAW": 1}, "CHK_GEN_V5_FILE_HIST", str(gen_ver_f["manifest"]))
        v5_neg.append(_expect_error("SLQW5_BAD_MANIFEST", lambda: write_slqw5_archive_py(
            td / "bad_hist.slqw", gen_raw_b, gen_tmeta,
            family_id=FAMILY_IDS["qwen4_moe"], attn_mask=ATTN_MASK_GLOBAL,
            ssm_kind=SSM_KIND_IDS["gdn"], ffn_act=FFN_ACT_IDS["silu"],
            n_global_attn_layers=10, n_ssm_layers=30, swa_window=0, global_head_dim=256,
            extra_manifest={"codec_histogram": {"E8_H64": 1}},
        )))
        v5_neg.append(_expect_error("SLQW5_BAD_TENSOR", lambda: write_slqw5_archive_py(
            td / "bad_tcid.slqw", gen_raw_b,
            [{"name": "n", "codec": "FP32_RAW", "codec_id": CODEC_E8_H64, "offset": 0, "nbytes": 64, "shape": [16]}],
            family_id=FAMILY_IDS["qwen4_moe"], attn_mask=ATTN_MASK_GLOBAL,
            ssm_kind=SSM_KIND_IDS["gdn"], ffn_act=FFN_ACT_IDS["silu"],
            n_global_attn_layers=10, n_ssm_layers=30, swa_window=0, global_head_dim=256,
        )))
        v5_neg.append(_expect_error("SLQW_BAD_SKU", lambda: write_slqw5_archive_py(
            td / "bad_sku_bool.slqw", gen_raw_b, gen_tmeta,
            family_id=FAMILY_IDS["qwen4_moe"], attn_mask=ATTN_MASK_GLOBAL,
            ssm_kind=SSM_KIND_IDS["gdn"], ffn_act=FFN_ACT_IDS["silu"],
            n_global_attn_layers=10, n_ssm_layers=30, swa_window=0, global_head_dim=256,
            sku_id=True,  # type: ignore[arg-type]
        )))

        # P2-3: Slqw5ArchiveLoader rejects tampered manifest v5_ext and inconsistent EKA-1 layer_indices
        def _rewrite_v5_manifest(src_arc: Path, dst_arc: Path, mutator: Any) -> None:
            blob = src_arc.read_bytes()
            hdr_struct = struct.Struct("<21I4Q4I32s8I60s")
            u = list(hdr_struct.unpack_from(blob, 0))
            m_off, m_len, p_off, p_len = u[21], u[22], u[23], u[24]
            m_obj = load_json_strict_bytes(blob[m_off : m_off + m_len])
            mutator(m_obj)
            m_raw = canonical_json_bytes(m_obj)
            new_m_len = len(m_raw)
            new_p_off = ((256 + new_m_len + 63) // 64) * 64
            pad = b"\x00" * (new_p_off - (256 + new_m_len))
            pay_b = blob[p_off : p_off + p_len]
            m_crc = zlib.crc32(m_raw) & 0xFFFFFFFF
            p_crc = zlib.crc32(pay_b) & 0xFFFFFFFF
            u[21], u[22], u[23], u[24] = 256, new_m_len, new_p_off, len(pay_b)
            u[25] = p_crc
            u[26] = eka1_ad.iris_fmix32_py(p_crc ^ m_crc)
            u[27] = eka1_ad.iris_fmix32_py(u[26] ^ len(pay_b))
            u[28] = m_crc
            u[29] = hashlib.sha256(pay_b).digest()
            dst_arc.write_bytes(hdr_struct.pack(*u) + m_raw + pad + pay_b)

        p_tamper_v5ext = td / "tamper_v5ext.slqw"
        _rewrite_v5_manifest(p_gen_v5, p_tamper_v5ext, lambda m: m["v5_ext"].update({"family_id": 999, "n_global_attn_layers": 0}))
        v5_neg.append(_expect_error("SLQW_V5_EXT_MISMATCH", lambda: Slqw5ArchiveLoader(p_tamper_v5ext, engine=engine)))

        p_eka1_overlap = td / "eka1_overlap_idx.slqw"
        _rewrite_v5_manifest(
            eka1_arc_p, p_eka1_overlap,
            lambda m: m["mamba2_ext"].update({"layer_indices": [5] + m["mamba2_ext"]["layer_indices"][1:]}),
        )
        v5_neg.append(_expect_error("SLQW_BAD_MLA_CONTRACT", lambda: Slqw5ArchiveLoader(p_eka1_overlap, engine=engine)))

        p_eka1_no_lme = td / "eka1_no_lme.slqw"
        _rewrite_v5_manifest(eka1_arc_p, p_eka1_no_lme, lambda m: m.pop("latent_moe_ext"))
        v5_neg.append(_expect_error("SLQW_BAD_MLA_CONTRACT", lambda: Slqw5ArchiveLoader(p_eka1_no_lme, engine=engine)))

        p_eka1_bad_m2_len = td / "eka1_bad_m2_len.slqw"
        _rewrite_v5_manifest(eka1_arc_p, p_eka1_bad_m2_len, lambda m: m["mamba2_ext"].update({"layer_indices": [0, 2]}))
        v5_neg.append(_expect_error("SLQW_BAD_MLA_CONTRACT", lambda: Slqw5ArchiveLoader(p_eka1_bad_m2_len, engine=engine)))

        # P2-4: rope_scaling validation (positive YaRN parity + fail-closed rejection on bad values/types/keys)
        yarn_ok_rs = {
            "type": "yarn", "factor": 16, "original_max_position_embeddings": 4096,
            "beta_fast": 32, "beta_slow": 1, "mscale": 1.0, "mscale_all_dim": 1.0,
        }
        eka1_yarn_src = td / "eka1_yarn_ok"
        eka1_yarn_src.mkdir()
        (eka1_yarn_src / "config.json").write_text(json.dumps({**eka1_cfg_base, "rope_scaling": yarn_ok_rs}), encoding="utf-8")
        (eka1_yarn_src / "tokenizer.json").write_text(_mock_tok_json, encoding="utf-8")
        (eka1_yarn_src / "model.safetensors").write_bytes((eka1_f32_src / "model.safetensors").read_bytes())
        eka1_yarn_out = td / "eka1_yarn_out"
        run_live_pack(
            slug="silieka1_26b_v2", model_dir=eka1_yarn_src, out_dir=eka1_yarn_out, namespace="example-org",
            confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "job-yarn-ok"},
        )
        yarn_ver = eka1_ad.read_and_verify_slqw5(eka1_yarn_out / "silieka1_26b_v2.slqw")
        require(yarn_ver["manifest"]["mla_ext"]["rope_scaling"] == yarn_ok_rs, "CHK_YARN_ROPE_SCALING", str(yarn_ver["manifest"]["mla_ext"]))
        for bad_rs_tag, bad_rs_obj in (
            ("neg_factor", {"type": "yarn", "factor": -5.0, "beta_fast": "bad"}),
            ("bool_factor", {"type": "yarn", "factor": True}),
            ("bad_type", {"type": "bogus_rope", "factor": 4}),
            ("inverted_beta", {"type": "yarn", "factor": 16, "beta_fast": 1, "beta_slow": 32}),
            ("unknown_key", {"type": "yarn", "factor": 16, "evil_key": 1}),
            ("empty_dict", {}),
        ):
            bad_rs_dir = td / f"eka1_bad_rs_{bad_rs_tag}"
            bad_rs_dir.mkdir()
            (bad_rs_dir / "config.json").write_text(json.dumps({**eka1_cfg_base, "rope_scaling": bad_rs_obj}), encoding="utf-8")
            (bad_rs_dir / "tokenizer.json").write_text(_mock_tok_json, encoding="utf-8")
            (bad_rs_dir / "model.safetensors").write_bytes((eka1_f32_src / "model.safetensors").read_bytes())
            v5_neg.append(_expect_error("BAD_CONFIG", lambda _d=bad_rs_dir, _t=bad_rs_tag: run_live_pack(
                slug="silieka1_26b_v2", model_dir=_d, out_dir=td / f"out_bad_rs_{_t}",
                namespace="example-org", confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "job-rs"},
            )))
        # Residual FP32_RAW finiteness guard in package _quantize_tensor_bytes
        v5_neg.append(_expect_error("WEIGHT_NONFINITE", lambda: _quantize_tensor_bytes([float("nan")], "FP32_RAW")))
        v5_neg.append(_expect_error("WEIGHT_NONFINITE", lambda: _quantize_tensor_bytes([float("inf")], "FP32_RAW")))

        # Strict config int/float coercion (reject bool/str/negative num_hidden_layers & bool/non-positive rope_theta)
        eka1_sp = next(s for s in PHASE1_FAMILIES if s.slug == "silieka1_26b_v2")
        v5_neg.append(_expect_error("BAD_CONFIG", lambda: extract_config_arch_fields({"num_hidden_layers": True}, eka1_sp)))
        v5_neg.append(_expect_error("BAD_CONFIG", lambda: extract_config_arch_fields({"num_hidden_layers": "52"}, eka1_sp)))
        v5_neg.append(_expect_error("BAD_CONFIG", lambda: extract_config_arch_fields({"num_hidden_layers": -1}, eka1_sp)))
        for bad_rt_tag, bad_rt_val in (("bool", True), ("neg", -10000.0)):
            bad_rt_dir = td / f"eka1_bad_rt_{bad_rt_tag}"
            bad_rt_dir.mkdir()
            bad_cfg = dict(eka1_cfg_base)
            bad_cfg["rope_theta"] = bad_rt_val
            (bad_rt_dir / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
            (bad_rt_dir / "tokenizer.json").write_text(_mock_tok_json, encoding="utf-8")
            (bad_rt_dir / "model.safetensors").write_bytes((eka1_f32_src / "model.safetensors").read_bytes())
            v5_neg.append(_expect_error("BAD_CONFIG", lambda _d=bad_rt_dir, _t=bad_rt_tag: run_live_pack(
                slug="silieka1_26b_v2", model_dir=_d, out_dir=td / f"out_bad_rt_{_t}",
                namespace="example-org", confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "job-rt"},
            )))

        # Strict alignment enforcement: D4_4D4STAR_H64 (align=128) rejects linear_gcd=64
        from dataclasses import replace as _dc_replace

        bad_align_sp = _dc_replace(eka1_sp, linear_gcd=64, codec_mlp="D4_4D4STAR_H64", params_dense_mlp=64 * 64)
        v5_neg.append(_expect_error("BAD_ALIGNMENT_H64", lambda: compute_exact_budget(bad_align_sp)))

        # CrossShardScaleResolver.verify_all_consumed rejects leftover prefetched_raw
        def _packer_unconsumed_prefetch() -> None:
            r_pf = CrossShardScaleResolver({"a.weight": "s1.safetensors", "a.weight_scale_inv": "s2.safetensors"})
            r_pf.mark_consumed("a.weight_scale_inv")
            r_pf.cache_prefetched("orphan.weight_scale_inv", {"dtype": "F32", "shape": [1]}, b"\x00\x00\x80\x3f")
            r_pf.verify_all_consumed()

        v5_neg.append(_expect_error("UNCONSUMED_WEIGHT_SCALE", _packer_unconsumed_prefetch))

        # Real HF Hub cache layout (`blobs/<sha>` + relative `snapshots/<rev>/... -> ../../blobs/<sha>`)
        # MUST pass through `run_live_pack(..., model_dir=None, hf_download_fn=...)` AND evict downloaded shard + blob!
        fake_hf_home = td / "fake_hf_home"
        fake_blobs = fake_hf_home / "hub" / "models--google--gemma-4-26B-A4B-it" / "blobs"
        fake_snap = fake_hf_home / "hub" / "models--google--gemma-4-26B-A4B-it" / "snapshots" / g4_moe_sp.pinned_sha
        fake_blobs.mkdir(parents=True)
        fake_snap.mkdir(parents=True)
        for src_fn, b_id in (
            ("config.json", "blob_cfg"),
            ("model.safetensors.index.json", "blob_idx"),
            ("model-00001-of-00001.safetensors", "blob_shard0"),
            ("tokenizer.json", "blob_tok"),
        ):
            bp = fake_blobs / b_id
            bp.write_bytes((mock_src / src_fn).read_bytes())
            os.symlink(f"../../blobs/{b_id}", str(fake_snap / src_fn))
        dl_calls: list[str] = []

        def _mock_hf_dl(*, repo_id: str, revision: str, filename: str, token: str | None = None) -> str:
            dl_calls.append(filename)
            cand = fake_snap / filename
            if not (cand.exists() or cand.is_symlink()):
                raise FileNotFoundError(filename)
            return str(cand)

        lp_remote_res = run_live_pack(
            slug="siligemma4_26b_a4b_v2", model_dir=None, out_dir=td / "staged_remote_hf_cache", namespace="example-org",
            confirm_paid_run=True, hub_client=mock_hub, prefer_torch=False,
            env={"HF_JOB_ID": "mock-hf-job-remote", "HF_TOKEN": "tok", "HF_HOME": str(fake_hf_home)},
            hf_download_fn=_mock_hf_dl,
        )
        require(
            lp_remote_res["tensor_count"] == 15
            and lp_remote_res["evicted_remote_shards"] == 1
            and not (fake_snap / "model-00001-of-00001.safetensors").exists()
            and not (fake_snap / "model-00001-of-00001.safetensors").is_symlink()
            and not (fake_blobs / "blob_shard0").exists(),
            "CHK_HF_CACHE_EVICT",
            f"res={lp_remote_res}, dl_calls={dl_calls}",
        )
        # Escaping symlink inside HF cache pointing OUTSIDE cache root MUST fail closed (`SAFE_OPEN_SYMLINK_ESCAPE`)!
        outside_file = td / "outside_secret.txt"
        outside_file.write_text("outside", encoding="utf-8")
        esc_link = fake_snap / "escape.safetensors"
        os.symlink(str(outside_file), str(esc_link))
        v5_neg.append(_expect_error(
            "SAFE_OPEN_SYMLINK_ESCAPE",
            lambda: _resolve_hf_hub_cache_path(esc_link, env={"HF_HOME": str(fake_hf_home)}),
        ))

        # Stage-1 upload_folder timeout/error MUST PRESERVE staging_repo (even if cleanup_staging_repo_on_error=True!)
        mock_hub_s1_fail = _MockHubClient(fail_upload_repo="example-org/siligemma4-26b-a4b-v2-s1-timeout")
        s1_fail_hooks: list[dict[str, Any]] = []
        s1_timeout_caught = False
        try:
            run_live_pack(
                slug="siligemma4_26b_a4b_v2", model_dir=mock_src, out_dir=td / "staged_s1_upload_fail", namespace="example-org",
                confirm_paid_run=True, staging_repo="example-org/siligemma4-26b-a4b-v2-s1-timeout",
                cleanup_staging_repo_on_error=True, hub_client=mock_hub_s1_fail, prefer_torch=False,
                env={"HF_JOB_ID": "mock-hf-job-s1-fail", "HF_TOKEN": "tok"},
                teardown_hook=s1_fail_hooks.append,
            )
        except RuntimeError as exc_s1:
            require("HTTP 502" in str(exc_s1), "CHK_UNEXPECTED_ERR", str(exc_s1))
            s1_timeout_caught = True
        require(
            s1_timeout_caught
            and ("delete_repo", "example-org/siligemma4-26b-a4b-v2-s1-timeout") not in hub_log
            and "example-org/siligemma4-26b-a4b-v2-s1-timeout" in hub_mem
            and len(s1_fail_hooks) == 1
            and s1_fail_hooks[0]["failed"] is True
            and "preserved_staging_repo_after_upload_start:example-org/siligemma4-26b-a4b-v2-s1-timeout" in s1_fail_hooks[0]["events"],
            "CHK_STAGE1_STAGING_DELETED_AFTER_UPLOAD_START",
            f"hub_log={hub_log}, hooks={s1_fail_hooks}",
        )
        v5_neg.append("CHK_PRESERVED_STAGE1_STAGING_ON_UPLOAD_ERR")

        # Stage-2 verify MUST reject Stage-1-only slugs (`hf_job_stage2_flavor=None`) fail-closed!
        v5_neg.append(_expect_error("STAGE2_NOT_CONFIGURED_FOR_SPEC", lambda: run_live_stage2_verify(
            slug="siligemma4_26b_a4b_v2", model_dir=mock_src, out_dir=mock_out, namespace="example-org",
            confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "mock-s2-notspec"},
        )))

        # Calibrated positive SQNR gate unit negative controls (`-0.4683`, `NaN`, `+inf`, `0` tensors, bad floor, card claim guard)!
        g_neg = evaluate_stage2_sqnr_gate({
            "status": "VERIFIED", "tensors_verified_count": 1, "min_sqnr_db": -0.4683, "mean_sqnr_db": -0.4683,
            "per_tensor": [{"name": "w", "codec": "D4_SHIFT256_H64", "sqnr_db": -0.4683}],
        })
        require(g_neg["status"] == "FAIL" and g_neg["error_code"] == "STAGE2_SQNR_BELOW_THRESHOLD", "CHK_NEG_SQNR", str(g_neg))
        g_nan = evaluate_stage2_sqnr_gate({
            "status": "VERIFIED", "tensors_verified_count": 1, "min_sqnr_db": float("nan"), "mean_sqnr_db": 15.0,
            "per_tensor": [{"name": "w", "codec": "D4_SHIFT256_H64", "sqnr_db": float("nan")}],
        })
        require(g_nan["status"] == "FAIL" and g_nan["error_code"] == "STAGE2_NONFINITE_METRIC", "CHK_NAN_SQNR", str(g_nan))
        g_inf = evaluate_stage2_sqnr_gate({
            "status": "VERIFIED", "tensors_verified_count": 1, "min_sqnr_db": float("inf"), "mean_sqnr_db": float("inf"),
            "per_tensor": [{"name": "w", "codec": "E8_H64", "sqnr_db": float("inf")}],
        })
        require(g_inf["status"] == "FAIL" and g_inf["error_code"] == "STAGE2_NONFINITE_METRIC", "CHK_INF_SQNR", str(g_inf))
        g_emp = evaluate_stage2_sqnr_gate({"status": "VERIFIED", "tensors_verified_count": 0, "min_sqnr_db": 20.0, "mean_sqnr_db": 20.0, "per_tensor": []})
        require(g_emp["status"] == "FAIL" and g_emp["error_code"] == "STAGE2_SQNR_EMPTY", "CHK_EMPTY_SQNR", str(g_emp))
        g_d4s_fail = evaluate_stage2_sqnr_gate({
            "status": "VERIFIED", "tensors_verified_count": 1, "min_sqnr_db": 5.9, "mean_sqnr_db": 5.9,
            "per_tensor": [{"name": "w", "codec": "D4_4D4STAR_H64", "sqnr_db": 5.9}],
        })
        g_d4s_ok = evaluate_stage2_sqnr_gate({
            "status": "VERIFIED", "tensors_verified_count": 1, "min_sqnr_db": 6.5, "mean_sqnr_db": 6.5,
            "per_tensor": [{"name": "w", "codec": "D4_4D4STAR_H64", "sqnr_db": 6.5}],
        })
        require(g_d4s_fail["status"] == "FAIL" and g_d4s_ok["status"] == "PASS", "CHK_D4STAR_FLOOR", f"{g_d4s_fail} / {g_d4s_ok}")
        g_bad_fl = evaluate_stage2_sqnr_gate({
            "status": "VERIFIED", "tensors_verified_count": 1, "min_sqnr_db": 18.0, "mean_sqnr_db": 18.0,
            "per_tensor": [{"name": "w", "codec": "E8_H64", "sqnr_db": 18.0}],
        }, min_sqnr_floor_db=-1.0)
        require(g_bad_fl["status"] == "FAIL" and g_bad_fl["error_code"] == "STAGE2_BAD_SQNR_FLOOR", "CHK_BAD_FLOOR", str(g_bad_fl))
        v5_neg.append(_expect_error("CARD_UNVERIFIED_STAGE2_CLAIM", lambda: render_hf_model_card(
            qwen4_spec, namespace="example-org", repo_name="siliqwen4-v2-b2pro", archive_filename="siliqwen4_v2_b2pro.slqw",
            archive_sha256="a" * 64, archive_bytes=1024, nvml_receipt={}, stage2_verified=True,
            stage2_sqnr_summary={"status": "VERIFIED", "tensors_verified_count": 1, "min_sqnr_db": -0.4683, "mean_sqnr_db": -0.4683,
                                 "per_tensor": [{"name": "w", "codec": "D4_SHIFT256_H64", "sqnr_db": -0.4683}]},
        )))
        # Missing-codec negative controls against archive codec_histogram (`MXFP8_G32`, `FP32_RAW`, INT64-only)!
        g_miss_mx = evaluate_stage2_sqnr_gate(
            {
                "status": "VERIFIED", "tensors_verified_count": 3, "min_sqnr_db": 11.5, "mean_sqnr_db": 43.0,
                "per_tensor": [
                    {"name": "d", "codec": "D4_SHIFT256_H64", "sqnr_db": 11.5},
                    {"name": "e", "codec": "E8_H64", "sqnr_db": 20.5},
                    {"name": "n", "codec": "FP32_RAW", "sqnr_db": 99.0},
                ],
            },
            codec_histogram={"D4_SHIFT256_H64": 2, "E8_H64": 1, "MXFP8_G32": 1, "FP32_RAW": 1},
        )
        require(
            g_miss_mx["status"] == "FAIL"
            and g_miss_mx["error_code"] == "STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE"
            and g_miss_mx["missing_codecs"] == ["MXFP8_G32"],
            "CHK_MISSING_MXFP8_CODEC",
            str(g_miss_mx),
        )
        g_miss_fp32 = evaluate_stage2_sqnr_gate(
            {
                "status": "VERIFIED", "tensors_verified_count": 2, "min_sqnr_db": 11.5, "mean_sqnr_db": 22.0,
                "per_tensor": [
                    {"name": "d", "codec": "D4_SHIFT256_H64", "sqnr_db": 11.5},
                    {"name": "m", "codec": "MXFP8_G32", "sqnr_db": 32.5},
                ],
            },
            codec_histogram={"D4_SHIFT256_H64": 2, "MXFP8_G32": 1, "FP32_RAW": 1},
        )
        require(
            g_miss_fp32["status"] == "FAIL"
            and g_miss_fp32["error_code"] == "STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE"
            and g_miss_fp32["missing_codecs"] == ["FP32_RAW"],
            "CHK_MISSING_FP32_CODEC",
            str(g_miss_fp32),
        )
        g_int_only = evaluate_stage2_sqnr_gate(
            {
                "status": "VERIFIED", "tensors_verified_count": 1, "min_sqnr_db": 99.0, "mean_sqnr_db": 99.0,
                "per_tensor": [{"name": "n", "codec": "FP32_RAW", "sqnr_db": 99.0}],
            },
            codec_histogram={"INT64_RAW": 2},
        )
        require(g_int_only["status"] == "FAIL" and g_int_only["error_code"] == "STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE", "CHK_INT64_ONLY", str(g_int_only))
        v5_neg.append(_expect_error("CARD_UNVERIFIED_STAGE2_CLAIM", lambda: render_hf_model_card(
            qwen4_spec, namespace="example-org", repo_name="siliqwen4-v2-b2pro", archive_filename="siliqwen4_v2_b2pro.slqw",
            archive_sha256="a" * 64, archive_bytes=1024, nvml_receipt={}, stage2_verified=True,
            stage2_sqnr_summary={
                "status": "VERIFIED", "tensors_verified_count": 2, "min_sqnr_db": 11.5, "mean_sqnr_db": 16.0,
                "per_tensor": [
                    {"name": "d", "codec": "D4_SHIFT256_H64", "sqnr_db": 11.5},
                    {"name": "e", "codec": "E8_H64", "sqnr_db": 20.5},
                ],
            },
            codec_histogram={"D4_SHIFT256_H64": 2, "E8_H64": 1, "MXFP8_G32": 1},
        )))
        v5_neg.append("CHK_SQNR_GATE_CONTROLS")

        # Build realistic zero-mean Qwen4 fixture (for genuine Stage-1 -> Stage-2 verify, SQNR floor, & conditional card testing!)
        mock_qwen_src = td / "mock_qwen4_s2"
        mock_qwen_src.mkdir()
        (mock_qwen_src / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe", "bos_token_id": 2, "eos_token_id": 1,
            "num_hidden_layers": 40, "hidden_size": 64, "vocab_size": 64,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
        }), encoding="utf-8")
        (mock_qwen_src / "tokenizer.json").write_text(_mock_tok_json, encoding="utf-8")
        _rng_q = random.Random(20261205)
        _q_emb_f = [_rng_q.gauss(0.0, 0.12) for _ in range(64 * 64)]
        _q_op_f = [_rng_q.gauss(0.0, 0.12) for _ in range(64 * 64)]
        _q_lmh_f = [_rng_q.gauss(0.0, 0.12) for _ in range(64 * 64)]
        _q_moe_f = [_rng_q.gauss(0.0, 0.12) for _ in range(2 * 64 * 64)]
        _q_chunks = [
            ("model.embed_tokens.weight", "F32", [64, 64], struct.pack(f"<{len(_q_emb_f)}f", *_q_emb_f)),
            ("model.layers.0.self_attn.o_proj.weight", "F32", [64, 64], struct.pack(f"<{len(_q_op_f)}f", *_q_op_f)),
            ("lm_head.weight", "F32", [64, 64], struct.pack(f"<{len(_q_lmh_f)}f", *_q_lmh_f)),
            ("model.layers.0.experts.down_proj", "F32", [2, 64, 64], struct.pack(f"<{len(_q_moe_f)}f", *_q_moe_f)),
            ("model.norm.weight", "F32", [64], b_nrm),
        ]
        _q_md: dict[str, Any] = {}
        _q_bd = bytearray()
        for _qn, _qd, _qs, _qr in _q_chunks:
            _qo = len(_q_bd)
            _q_bd.extend(_qr)
            _q_md[_qn] = {"dtype": _qd, "shape": _qs, "data_offsets": [_qo, len(_q_bd)]}
        _q_hb = canonical_json_bytes(_q_md)
        (mock_qwen_src / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(_q_hb)) + _q_hb + bytes(_q_bd))
        (mock_qwen_src / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {_qn: "model-00001-of-00001.safetensors" for _qn, _, _, _ in _q_chunks}}),
            encoding="utf-8",
        )
        mock_qwen_out = td / "staged_qwen4_s1"
        lp_qwen = run_live_pack(
            slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_src, out_dir=mock_qwen_out, namespace="example-org",
            confirm_paid_run=True, staging_repo="example-org/siliqwen4-v2-b2pro-staging",
            hub_client=mock_hub, prefer_torch=False, env={"HF_JOB_ID": "mock-qwen-s1", "HF_TOKEN": "tok"},
            nvml_monitor=_SyntheticNvmlProvider([NvmlSample(0.0, 1500, 6001, 55.0, 64, 0x0, 1000.0, 8192.0)]),
        )
        q4_s1_card = (mock_qwen_out / "README.md").read_text(encoding="utf-8")
        require(
            lp_qwen["delivery_mode"] == "stage1_plus_stage2_promote"
            and "Stage-2 standalone verify: PENDING_STAGE2" in q4_s1_card
            and "NOT_RUN_IN_STAGE1" in q4_s1_card
            and "Stage-2 standalone verification checked" not in q4_s1_card,
            "CHK_STAGE1_PENDING_CARD",
            q4_s1_card,
        )

        # End-to-End Corrupted Archive Negative Control (sign-flipped weights -> negative SQNR dB!):
        # MUST fail closed (`STAGE2_SQNR_BELOW_THRESHOLD`), write local `status=FAIL` receipt, NOT promote target, and PRESERVE staging_repo!
        mock_qwen_neg_src = td / "mock_qwen4_corrupt_src"
        mock_qwen_neg_src.mkdir()
        (mock_qwen_neg_src / "config.json").write_bytes((mock_qwen_src / "config.json").read_bytes())
        (mock_qwen_neg_src / "tokenizer.json").write_bytes((mock_qwen_src / "tokenizer.json").read_bytes())
        _q_neg_chunks = [
            ("model.embed_tokens.weight", "F32", [64, 64], struct.pack(f"<{len(_q_emb_f)}f", *[-x for x in _q_emb_f])),
            ("model.layers.0.self_attn.o_proj.weight", "F32", [64, 64], struct.pack(f"<{len(_q_op_f)}f", *[-x for x in _q_op_f])),
            ("lm_head.weight", "F32", [64, 64], struct.pack(f"<{len(_q_lmh_f)}f", *[-x for x in _q_lmh_f])),
            ("model.layers.0.experts.down_proj", "F32", [2, 64, 64], struct.pack(f"<{len(_q_moe_f)}f", *[-x for x in _q_moe_f])),
            ("model.norm.weight", "F32", [64], b_nrm),
        ]
        _qn_md: dict[str, Any] = {}
        _qn_bd = bytearray()
        for _qn, _qd, _qs, _qr in _q_neg_chunks:
            _qo = len(_qn_bd)
            _qn_bd.extend(_qr)
            _qn_md[_qn] = {"dtype": _qd, "shape": _qs, "data_offsets": [_qo, len(_qn_bd)]}
        _qn_hb = canonical_json_bytes(_qn_md)
        (mock_qwen_neg_src / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(_qn_hb)) + _qn_hb + bytes(_qn_bd))
        (mock_qwen_neg_src / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {_qn: "model-00001-of-00001.safetensors" for _qn, _, _, _ in _q_neg_chunks}}),
            encoding="utf-8",
        )
        run_live_pack(
            slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_neg_src, out_dir=td / "staged_qwen4_corrupt_s1", namespace="example-org",
            confirm_paid_run=True, staging_repo="example-org/siliqwen4-corrupt-staging",
            hub_client=mock_hub, prefer_torch=False, env={"HF_JOB_ID": "mock-qwen-corrupt-s1", "HF_TOKEN": "tok"},
        )
        s2_corrupt_out = td / "staged_qwen4_corrupt_s2"
        s2_corrupt_hooks: list[dict[str, Any]] = []
        v5_neg.append(_expect_error("STAGE2_SQNR_BELOW_THRESHOLD", lambda: run_live_stage2_verify(
            slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_src, out_dir=s2_corrupt_out, namespace="example-org",
            confirm_paid_run=True, staging_repo="example-org/siliqwen4-corrupt-staging",
            staging_revision="b" * 40, target_repo="example-org/siliqwen4-corrupt-target",
            cleanup_staging_repo=True, hub_client=mock_hub, prefer_torch=False,
            env={"HF_JOB_ID": "mock-qwen-corrupt-s2", "HF_TOKEN": "tok", "HF_JOB_FLAVOR": "cpu-basic"},
            teardown_hook=s2_corrupt_hooks.append,
        )))
        fail_rec_disk = json.loads((s2_corrupt_out / "stage2_verify_receipt.json").read_text(encoding="utf-8"))
        require(
            fail_rec_disk["status"] == "FAIL"
            and fail_rec_disk["zeroshot_dequant_sqnr"]["min_sqnr_db"] < 0.0
            and "example-org/siliqwen4-corrupt-target" not in hub_mem
            and ("upload_folder", "example-org/siliqwen4-corrupt-target") not in hub_log
            and "example-org/siliqwen4-corrupt-staging" in hub_mem
            and ("delete_repo", "example-org/siliqwen4-corrupt-staging") not in hub_log
            and len(s2_corrupt_hooks) == 1 and s2_corrupt_hooks[0]["failed"] is True
            and s2_corrupt_hooks[0].get("preserved_staging_repo") == "example-org/siliqwen4-corrupt-staging",
            "CHK_CORRUPT_ARCHIVE_PROMOTED",
            f"rec={fail_rec_disk}, hub_log={hub_log}",
        )

        # Fail-closed Stage-2 guards: --skip-upstream-sqnr blocks promotion & writes FAIL receipt; unpinned staging_revision rejected!
        skip_s2_dir = td / "staged_qwen4_skipsqnr"
        v5_neg.append(_expect_error("STAGE2_SQNR_REQUIRED_FOR_PROMOTION", lambda: run_live_stage2_verify(
            slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_src, out_dir=skip_s2_dir, namespace="example-org",
            confirm_paid_run=True, staging_repo="example-org/siliqwen4-v2-b2pro-staging",
            staging_revision="b" * 40, target_repo="example-org/siliqwen4-v2-b2pro",
            verify_upstream_sqnr=False, hub_client=mock_hub, prefer_torch=False,
            env={"HF_JOB_ID": "mock-s2-skip", "HF_TOKEN": "tok", "HF_JOB_FLAVOR": "cpu-basic"},
        )))
        skip_rec_disk = json.loads((skip_s2_dir / "stage2_verify_receipt.json").read_text(encoding="utf-8"))
        require(
            skip_rec_disk["status"] == "FAIL"
            and skip_rec_disk["error_code"] == "STAGE2_SQNR_REQUIRED_FOR_PROMOTION"
            and skip_rec_disk["sqnr_gate"]["status"] == "FAIL"
            and skip_rec_disk["hub_upload"]["uploaded"] is False,
            "CHK_SKIP_SQNR_FAIL_RECEIPT",
            str(skip_rec_disk),
        )
        # Missing Stage-1 verification_receipt.json MUST fail closed (`STAGE2_MISSING_STAGE1_RECEIPT`) even with >= 5 SHA256SUMS entries!
        no_s1rec_dir = td / "staged_qwen4_no_s1rec"
        no_s1rec_dir.mkdir()
        for _fp in mock_qwen_out.iterdir():
            if _fp.is_file() and _fp.name not in ("verification_receipt.json", "SHA256SUMS"):
                (no_s1rec_dir / _fp.name).write_bytes(_fp.read_bytes())
        (no_s1rec_dir / "extra_decoy.txt").write_text("decoy\n", encoding="utf-8")
        _decoy_sums = []
        for _fn in sorted(p.name for p in no_s1rec_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"):
            _dh = hashlib.sha256((no_s1rec_dir / _fn).read_bytes()).hexdigest()
            _decoy_sums.append(f"{_dh}  {_fn}\n")
        (no_s1rec_dir / "SHA256SUMS").write_text("".join(_decoy_sums), encoding="utf-8")
        v5_neg.append(_expect_error("STAGE2_MISSING_STAGE1_RECEIPT", lambda: run_live_stage2_verify(
            slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_src, out_dir=no_s1rec_dir, namespace="example-org",
            confirm_paid_run=True, target_repo="example-org/siliqwen4-no-s1rec-target",
            hub_client=mock_hub, prefer_torch=False,
            env={"HF_JOB_ID": "mock-s2-nos1rec", "HF_TOKEN": "tok", "HF_JOB_FLAVOR": "cpu-basic"},
        )))
        require("example-org/siliqwen4-no-s1rec-target" not in hub_mem, "CHK_PROMOTED_WITHOUT_S1_REC", "promoted")

        # End-to-End Multi-Shard >4M MXFP8_G32 Regression Test (clean pass + bounded 1-shard disk eviction!):
        # Shard-A has clean D4_SHIFT256_H64 + E8_H64 + FP32_RAW; Shard-B has >4M (16000x256 = 4,096,000) MXFP8_G32 embed_tokens!
        s2_up_dir = td / "s2_4m_upstream"
        s2_up_dir.mkdir()
        (s2_up_dir / "config.json").write_bytes((mock_qwen_src / "config.json").read_bytes())
        (s2_up_dir / "tokenizer.json").write_bytes((mock_qwen_src / "tokenizer.json").read_bytes())
        _s2_4m_rng = random.Random(20261206)
        _s2_4m_row_f = [_s2_4m_rng.gauss(0.0, 0.25) for _ in range(256)]
        _s2_4m_row_f16 = struct.pack("<256e", *_s2_4m_row_f)
        _s2_4m_row_f16_vals = list(struct.unpack("<256e", _s2_4m_row_f16))
        _s2_4m_emb_rows = 16000  # 16000 * 256 = 4,096,000 > 4,000,000 elems!
        # Shard-A: clean D4 (MoE), E8 (o_proj), FP32 (norm)
        _sh_a_chunks = [
            ("model.layers.0.experts.down_proj", "F32", [2, 64, 64], struct.pack(f"<{len(_q_moe_f)}f", *_q_moe_f)),
            ("model.layers.0.self_attn.o_proj.weight", "F32", [64, 64], struct.pack(f"<{len(_q_op_f)}f", *_q_op_f)),
            ("model.norm.weight", "F32", [64], b_nrm),
        ]
        _sha_md: dict[str, Any] = {}
        _sha_bd = bytearray()
        for _sn, _sd, _ss, _sr in _sh_a_chunks:
            _so = len(_sha_bd)
            _sha_bd.extend(_sr)
            _sha_md[_sn] = {"dtype": _sd, "shape": _ss, "data_offsets": [_so, len(_sha_bd)]}
        _sha_hb = canonical_json_bytes(_sha_md)
        (s2_up_dir / "model-00001-of-00002.safetensors").write_bytes(struct.pack("<Q", len(_sha_hb)) + _sha_hb + bytes(_sha_bd))
        # Shard-B: 4,096,000-element F16 embed_tokens (`> 4M` elems, routed to MXFP8_G32)
        _shb_raw = _s2_4m_row_f16 * _s2_4m_emb_rows
        _shb_hb = canonical_json_bytes({"model.embed_tokens.weight": {"dtype": "F16", "shape": [_s2_4m_emb_rows, 256], "data_offsets": [0, len(_shb_raw)]}})
        (s2_up_dir / "model-00002-of-00002.safetensors").write_bytes(struct.pack("<Q", len(_shb_hb)) + _shb_hb + _shb_raw)
        (s2_up_dir / "model.safetensors.index.json").write_text(
            json.dumps({
                "weight_map": {
                    "model.layers.0.experts.down_proj": "model-00001-of-00002.safetensors",
                    "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
                    "model.norm.weight": "model-00001-of-00002.safetensors",
                    "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
                }
            }),
            encoding="utf-8",
        )
        _s2_4m_d4_e0 = _quantize_tensor_bytes(_q_moe_f[:4096], "D4_SHIFT256_H64")[1]
        _s2_4m_d4_e1 = _quantize_tensor_bytes(_q_moe_f[4096:], "D4_SHIFT256_H64")[1]
        _s2_4m_e8_op = _quantize_tensor_bytes(_q_op_f, "E8_H64")[1]
        _s2_mx_clean_row = _pack_mxfp8_g32_py(_s2_4m_row_f16_vals)
        _s2_mx_corrupt_row = _pack_mxfp8_g32_py([-x for x in _s2_4m_row_f16_vals])
        _s2_4m_rout = build_v5_routing_fields(qwen4_spec)
        _s2_4m_arch = {
            "num_layers": 40, "hidden_size": 64, "vocab_size": 16000, "num_experts": 256,
            "num_experts_per_tok": 8, "moe_intermediate_size": 512, "bos_token_id": 2, "eos_token_id": 1,
        }

        def _stage_s2_4m_bundle(repo_id: str, stage_dir: Path, *, corrupt_mxfp8: bool) -> None:
            stage_dir.mkdir(parents=True, exist_ok=True)
            _pay = bytearray()
            _tmeta: list[dict[str, Any]] = []
            for _tnm, _tcid, _tsh, _tb in (
                ("model.layers.0.experts.down_proj.expert_0", CODEC_D4_SHIFT256_H64, [64, 64], _s2_4m_d4_e0),
                ("model.layers.0.experts.down_proj.expert_1", CODEC_D4_SHIFT256_H64, [64, 64], _s2_4m_d4_e1),
                ("model.layers.0.self_attn.o_proj.weight", CODEC_E8_H64, [64, 64], _s2_4m_e8_op),
                ("model.norm.weight", CODEC_FP32_RAW, [64], b_nrm),
                ("model.embed_tokens.weight", CODEC_MXFP8_G32, [_s2_4m_emb_rows, 256], (_s2_mx_corrupt_row if corrupt_mxfp8 else _s2_mx_clean_row) * _s2_4m_emb_rows),
            ):
                _pad = (-len(_pay)) & 63
                if _pad:
                    _pay.extend(b"\x00" * _pad)
                _tmeta.append({"name": _tnm, "offset": len(_pay), "nbytes": len(_tb), "codec_id": _tcid, "shape": _tsh})
                _pay.extend(_tb)
            _arc_p = stage_dir / "siliqwen4_v2_b2pro.slqw"
            write_slqw5_archive_py(_arc_p, bytes(_pay), _tmeta, arch=_s2_4m_arch, **_s2_4m_rout)
            _arc_sha = hashlib.sha256(_arc_p.read_bytes()).hexdigest()
            (stage_dir / "config.json").write_bytes((s2_up_dir / "config.json").read_bytes())
            (stage_dir / "NOTICE_UPSTREAM_LICENSE.txt").write_text("Apache-2.0\n", encoding="utf-8")
            (stage_dir / "README.md").write_text("# Pending\n", encoding="utf-8")
            (stage_dir / "verification_receipt.json").write_text(
                json.dumps({
                    "slug": qwen4_spec.slug, "base_model": qwen4_spec.repo_id,
                    "base_model_sha": qwen4_spec.pinned_sha, "archive_sha256": _arc_sha,
                }, sort_keys=True),
                encoding="utf-8",
            )
            _sm_lines = []
            for _fn in sorted(p.name for p in stage_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"):
                _sm_lines.append(f"{hashlib.sha256((stage_dir / _fn).read_bytes()).hexdigest()}  {_fn}\n")
            (stage_dir / "SHA256SUMS").write_text("".join(_sm_lines), encoding="utf-8")
            mock_hub.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
            mock_hub.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(stage_dir), commit_message="stage 4m test")

        _stage_s2_4m_bundle("example-org/q4-4m-corrupt-staging", td / "s2_4m_corrupt_s1", corrupt_mxfp8=True)
        _stage_s2_4m_bundle("example-org/q4-4m-clean-staging", td / "s2_4m_clean_s1", corrupt_mxfp8=False)

        s2_hf_cache = td / "s2_hf_cache"
        s2_hf_cache.mkdir()
        s2_dl_log: list[str] = []
        s2_max_resident = [0]

        def _s2_remote_dl(*, repo_id: str, revision: str, filename: str, token: str | None = None) -> str:
            s2_dl_log.append(filename)
            dst = s2_hf_cache / filename
            dst.write_bytes((s2_up_dir / filename).read_bytes())
            res_cnt = sum(1 for p in s2_hf_cache.iterdir() if p.is_file() and p.name.endswith(".safetensors"))
            if res_cnt > s2_max_resident[0]:
                s2_max_resident[0] = res_cnt
            return str(dst)

        # 1) Corrupt >4M MXFP8_G32 in shard-B + clean D4/E8/FP32 in shard-A (REMOTE multi-shard Stage-2!) MUST FAIL & preserve staging!
        s2_corrupt_out = td / "s2_4m_corrupt_s2"
        s2_corrupt_hooks: list[dict[str, Any]] = []
        v5_neg.append(_expect_error("STAGE2_SQNR_BELOW_THRESHOLD", lambda: run_live_stage2_verify(
            slug="siliqwen4_v2_b2pro", model_dir=None, out_dir=s2_corrupt_out, namespace="example-org",
            confirm_paid_run=True, staging_repo="example-org/q4-4m-corrupt-staging",
            staging_revision="d" * 40, target_repo="example-org/q4-4m-corrupt-target",
            cleanup_staging_repo=True, hub_client=mock_hub, hf_download_fn=_s2_remote_dl, prefer_torch=False,
            env={"HF_JOB_ID": "s2-4m-corrupt-s2", "HF_TOKEN": "tok", "HF_JOB_FLAVOR": "cpu-basic", "HF_HUB_CACHE": str(s2_hf_cache)},
            teardown_hook=s2_corrupt_hooks.append,
        )))
        s2_fail_rec = json.loads((s2_corrupt_out / "stage2_verify_receipt.json").read_text(encoding="utf-8"))
        s2_mx_ent = next(e for e in s2_fail_rec["zeroshot_dequant_sqnr"]["per_tensor"] if e["name"] == "model.embed_tokens.weight")
        require(
            s2_fail_rec["status"] == "FAIL"
            and s2_fail_rec["sqnr_gate"]["error_code"] == "STAGE2_SQNR_BELOW_THRESHOLD"
            and s2_fail_rec["sqnr_gate"]["codecs_covered"] == ["D4_SHIFT256_H64", "E8_H64", "FP32_RAW", "MXFP8_G32"]
            and s2_mx_ent["sqnr_db"] < 0.0
            and s2_mx_ent["sampling_mode"] == "strided_first_mid_last"
            and s2_mx_ent["full_shape"] == [16000, 256]
            and s2_mx_ent["sampled_elems"] <= 1_000_000
            and len(s2_mx_ent["sampled_row_ranges"]) == 3
            and s2_max_resident[0] <= 1
            and sum(1 for p in s2_hf_cache.iterdir() if p.is_file() and p.name.endswith(".safetensors")) == 0
            and "example-org/q4-4m-corrupt-target" not in hub_mem
            and "example-org/q4-4m-corrupt-staging" in hub_mem
            and ("delete_repo", "example-org/q4-4m-corrupt-staging") not in hub_log
            and len(s2_corrupt_hooks) == 1 and s2_corrupt_hooks[0]["failed"] is True
            and s2_corrupt_hooks[0].get("preserved_staging_repo") == "example-org/q4-4m-corrupt-staging",
            "CHK_CORRUPT_4M_MXFP8_MISSED",
            f"rec={s2_fail_rec}, max_res={s2_max_resident[0]}",
        )

        # 2) Clean >4M MXFP8_G32 in shard-B + clean D4/E8/FP32 in shard-A (REMOTE multi-shard Stage-2!) MUST PASS & promote!
        s2_dl_log.clear()
        s2_max_resident[0] = 0
        s2_clean_out = td / "s2_4m_clean_s2"
        s2_clean_res = run_live_stage2_verify(
            slug="siliqwen4_v2_b2pro", model_dir=None, out_dir=s2_clean_out, namespace="example-org",
            confirm_paid_run=True, staging_repo="example-org/q4-4m-clean-staging",
            staging_revision="e" * 40, target_repo="example-org/q4-4m-clean-target",
            cleanup_staging_repo=True, hub_client=mock_hub, hf_download_fn=_s2_remote_dl, prefer_torch=False,
            env={"HF_JOB_ID": "s2-4m-clean-s2", "HF_TOKEN": "tok", "HF_JOB_FLAVOR": "cpu-basic", "HF_HUB_CACHE": str(s2_hf_cache)},
        )
        s2_mx_ok = next(e for e in s2_clean_res["zeroshot_dequant_sqnr"]["per_tensor"] if e["name"] == "model.embed_tokens.weight")
        require(
            s2_clean_res["status"] == "PASS"
            and s2_clean_res["sqnr_gate"]["codecs_covered"] == ["D4_SHIFT256_H64", "E8_H64", "FP32_RAW", "MXFP8_G32"]
            and s2_clean_res["sqnr_gate"]["required_codecs"] == ["D4_SHIFT256_H64", "E8_H64", "FP32_RAW", "MXFP8_G32"]
            and s2_clean_res["zeroshot_dequant_sqnr"]["remote_ref_shards_checked"] == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
            and s2_clean_res["zeroshot_dequant_sqnr"]["evicted_remote_ref_shards"] >= 2
            and s2_max_resident[0] <= 1
            and s2_mx_ok["sqnr_db"] >= STAGE2_CODEC_MIN_SQNR_DB["MXFP8_G32"]
            and s2_mx_ok["sampling_mode"] == "strided_first_mid_last"
            and s2_mx_ok["sampled_elems"] <= 1_000_000
            and "example-org/q4-4m-clean-target" in hub_mem
            and ("delete_repo", "example-org/q4-4m-clean-staging") in hub_log,
            "CHK_CLEAN_4M_MULTISHARD_FAIL",
            f"res={s2_clean_res}, max_res={s2_max_resident[0]}",
        )
        v5_neg.append("CHK_4M_MULTISHARD_MXFP8_COVERED")
        v5_neg.append(_expect_error("UNPINNED_STAGING_REVISION", lambda: run_live_stage2_verify(
            slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_src, out_dir=td / "staged_qwen4_unpinned", namespace="example-org",
            confirm_paid_run=True, staging_repo="example-org/siliqwen4-v2-b2pro-staging",
            staging_revision=None, target_repo="example-org/siliqwen4-v2-b2pro",
            hub_client=mock_hub, prefer_torch=False,
            env={"HF_JOB_ID": "mock-s2-unpin", "HF_TOKEN": "tok", "HF_JOB_FLAVOR": "cpu-basic"},
        )))
        v5_neg.append(_expect_error("UNPINNED_STAGING_REVISION", lambda: run_live_stage2_verify(
            slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_src, out_dir=td / "staged_qwen4_mainrev", namespace="example-org",
            confirm_paid_run=True, staging_repo="example-org/siliqwen4-v2-b2pro-staging",
            staging_revision="main", target_repo="example-org/siliqwen4-v2-b2pro",
            hub_client=mock_hub, prefer_torch=False,
            env={"HF_JOB_ID": "mock-s2-main", "HF_TOKEN": "tok", "HF_JOB_FLAVOR": "cpu-basic"},
        )))

        # Stage-2 cpu-basic failure (simulated HTTP 502 on target_repo upload) MUST PRESERVE Stage-1 staging_repo!
        mock_hub_fail_s2 = _MockHubClient(fail_upload_repo="example-org/siliqwen4-v2-b2pro")
        s2_fail_hooks: list[dict[str, Any]] = []
        s2_abort_caught = False
        try:
            run_live_stage2_verify(
                slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_src, out_dir=td / "staged_s2_abort", namespace="example-org",
                confirm_paid_run=True, staging_repo="example-org/siliqwen4-v2-b2pro-staging",
                staging_revision="b" * 40, target_repo="example-org/siliqwen4-v2-b2pro",
                cleanup_staging_repo=True, hub_client=mock_hub_fail_s2, prefer_torch=False,
                env={"HF_JOB_ID": "mock-hf-job-002-fail", "HF_TOKEN": "tok", "HF_JOB_FLAVOR": "cpu-basic"},
                teardown_hook=s2_fail_hooks.append,
            )
        except RuntimeError as exc_s2:
            require("HTTP 502" in str(exc_s2), "CHK_UNEXPECTED_ERR", str(exc_s2))
            s2_abort_caught = True
        require(
            s2_abort_caught
            and ("delete_repo", "example-org/siliqwen4-v2-b2pro-staging") not in hub_log
            and "example-org/siliqwen4-v2-b2pro-staging" in hub_mem
            and len(s2_fail_hooks) == 1
            and s2_fail_hooks[0]["failed"] is True
            and s2_fail_hooks[0].get("preserved_staging_repo") == "example-org/siliqwen4-v2-b2pro-staging",
            "CHK_STAGING_REPO_DELETED_ON_ABORT",
            f"hub_log={hub_log}, hooks={s2_fail_hooks}",
        )
        v5_neg.append("CHK_PRESERVED_STAGING_REPO_ON_ABORT")

        # Honest cpu-basic Stage-2 verify + calibrated SQNR floor + conditional card upgrade + safe promotion!
        mock_out_s2 = td / "staged_s2_fresh"
        s2_hooks: list[dict[str, Any]] = []
        s2_res = run_live_stage2_verify(
            slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_src, out_dir=mock_out_s2, namespace="example-org",
            confirm_paid_run=True, staging_repo="example-org/siliqwen4-v2-b2pro-staging",
            staging_revision="b" * 40, target_repo="example-org/siliqwen4-v2-b2pro",
            cleanup_staging_repo=True, hub_client=mock_hub, prefer_torch=False,
            env={"HF_JOB_ID": "mock-hf-job-002", "HF_TOKEN": "tok", "HF_JOB_FLAVOR": "cpu-basic"},
            nvml_monitor=_SyntheticNvmlProvider([NvmlSample(0.0, 1500, 6001, 52.0, 63, 0x0, 1000.0, 8192.0)]),
            teardown_hook=s2_hooks.append,
        )
        require(
            s2_res["status"] == "PASS"
            and s2_res["stage2_mode"] == "cpu_verify_sqnr_promote"
            and s2_res["stage2_hardware_flavor"] == "cpu-basic"
            and s2_res["real_causal_lm_nll_ppl_status"] == "NOT_RUN_IN_STAGE2"
            and s2_res["lora_k1_recovery_status"] == "NOT_RUN_IN_STAGE2"
            and s2_res["verified_sha256sums_entries"] == 5
            and s2_res["pulled_from_staging_repo"] == "example-org/siliqwen4-v2-b2pro-staging"
            and s2_res["staging_revision"] == "b" * 40
            and s2_res["manifest_integrity"]["status"] == "PASS"
            and s2_res["zeroshot_dequant_sqnr"]["status"] == "VERIFIED"
            and s2_res["zeroshot_dequant_sqnr"]["tensors_verified_count"] >= 3
            and s2_res["sqnr_gate"]["status"] == "PASS"
            and math.isfinite(s2_res["zeroshot_dequant_sqnr"]["min_sqnr_db"])
            and s2_res["zeroshot_dequant_sqnr"]["min_sqnr_db"] >= STAGE2_CODEC_MIN_SQNR_DB["D4_SHIFT256_H64"]
            and s2_res["zeroshot_dequant_sqnr"]["mean_sqnr_db"] >= 10.0
            and (mock_out_s2 / "stage2_verify_receipt.json").is_file()
            and not (mock_out_s2 / "lora_k1_recovery.safetensors").exists()
            and ("delete_repo", "example-org/siliqwen4-v2-b2pro-staging") in hub_log
            and len(s2_hooks) == 1 and s2_hooks[0]["failed"] is False,
            "CHK_STAGE2_VERIFY",
            f"{s2_res}, hub_log={hub_log}",
        )
        # Verify Stage-2 re-rendered README differs cleanly from Stage-1 card and reports verified SQNR + NOT_RUN_IN_STAGE2
        q4_s2_card = (mock_out_s2 / "README.md").read_text(encoding="utf-8")
        require(
            q4_s2_card != q4_s1_card
            and q4_s2_card != g4_card_txt
            and "Stage-2 standalone verification checked" in q4_s2_card
            and "NOT_RUN_IN_STAGE2" in q4_s2_card
            and "PENDING_STAGE2" not in q4_s2_card,
            "CHK_STAGE2_VERIFIED_CARD",
            q4_s2_card,
        )

        # Stage-2 MUST check `safetensors` alongside `torch` and fall back cleanly when `safetensors` is absent!
        _saved_st_mod = sys.modules.get("safetensors", ...)
        try:
            sys.modules["safetensors"] = None  # type: ignore[assignment]
            require(_can_use_torch_safetensors(True) is False, "CHK_CAN_USE", "must be False when safetensors missing")
            s2_nost = run_live_stage2_verify(
                slug="siliqwen4_v2_b2pro", model_dir=mock_qwen_src, out_dir=mock_qwen_out, namespace="example-org",
                confirm_paid_run=True, prefer_torch=True, device="cpu",
                env={"HF_JOB_ID": "mock-s2-nost", "HF_JOB_FLAVOR": "cpu-basic"},
            )
            require(
                s2_nost["status"] == "PASS" and s2_nost["zeroshot_dequant_sqnr"]["backend"] == "stdlib_cpu",
                "CHK_FALLBACK",
                str(s2_nost),
            )
        finally:
            if _saved_st_mod is ...:
                sys.modules.pop("safetensors", None)
            else:
                sys.modules["safetensors"] = _saved_st_mod

        # Fail-closed: Missing upstream reference shards -> STAGE2_UPSTREAM_REF_UNAVAILABLE!
        no_ref_src = td / "no_ref_src"
        no_ref_src.mkdir()
        (no_ref_src / "config.json").write_bytes((mock_qwen_src / "config.json").read_bytes())
        v5_neg.append(_expect_error("STAGE2_UPSTREAM_REF_UNAVAILABLE", lambda: run_live_stage2_verify(
            slug="siliqwen4_v2_b2pro", model_dir=no_ref_src, out_dir=mock_qwen_out, namespace="example-org",
            confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "mock-s2-noref"})))

        # Manifest audit rejects truncated nbytes(shape) & overlapping payload spans fail-closed!
        q4_sv = verify_slqw_file_streaming(mock_qwen_out / "siliqwen4_v2_b2pro.slqw")
        bad_nb_man = {"tensors": [dict(e) for e in q4_sv["manifest"]["tensors"]]}
        bad_nb_man["tensors"][0]["nbytes"] = max(1, int(bad_nb_man["tensors"][0]["nbytes"]) - 1)
        v5_neg.append(_expect_error("STAGE2_MANIFEST_NBYTES_MISMATCH", lambda: _verify_slqw_manifest_integrity(bad_nb_man, q4_sv["header"], qwen4_spec)))
        bad_ov_man = {"tensors": [dict(e) for e in q4_sv["manifest"]["tensors"]]}
        if len(bad_ov_man["tensors"]) >= 2:
            bad_ov_man["tensors"][1]["offset"] = int(bad_ov_man["tensors"][0]["offset"])
        v5_neg.append(_expect_error("STAGE2_MANIFEST_OVERLAP", lambda: _verify_slqw_manifest_integrity(bad_ov_man, q4_sv["header"], qwen4_spec)))

        # LoRA sidecar target contract matches Slqw4NativeRuntime._linear_packed exclusively (rejects lm_head & embed!)
        s_manifest = s_ver["manifest"]["tensors"]
        lora_ok = validate_lora_sidecar_contract(["model.layers.0.self_attn.o_proj.weight"], s_manifest)
        require(lora_ok["status"] == "PASS" and lora_ok["targets_validated"] == 1, "CHK_CONTRACT_OK", str(lora_ok))
        v5_neg.append(_expect_error("LORA_UNSUPPORTED_TARGET", lambda: validate_lora_sidecar_contract(["lm_head.weight"], s_manifest)))
        v5_neg.append(_expect_error("LORA_UNSUPPORTED_TARGET", lambda: validate_lora_sidecar_contract(["model.embed_tokens.weight"], s_manifest)))

        # Synthetic 2-shard `model.safetensors.index.json` where quantized weights live in shard-1
        # and companion scales (`_scale_inv`, `_scales`, `_scale`/`_amax`/`_outer_scale_denominator`) live in shard-2
        # (PLUS reverse direction: scale in shard-1, weight in shard-2), proving EXACT cross-shard resolution & dequant parity
        # across BOTH local `--model-dir` AND remote HF cache `blobs/` symlinks with clean eviction!
        def _write_single_st(path_st: Path, entries: list[tuple[str, str, list[int], bytes]]) -> None:
            m_d: dict[str, Any] = {}
            bd = bytearray()
            for nm_e, dt_e, sh_e, rw_e in entries:
                s_e = len(bd)
                bd.extend(rw_e)
                m_d[nm_e] = {"dtype": dt_e, "shape": sh_e, "data_offsets": [s_e, len(bd)]}
            hb = canonical_json_bytes(m_d)
            path_st.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(bd))

        b_f8_rev = bytes([0x38 + ((i * 3) % 8) for i in range(256)])
        b_scinv_rev = struct.pack("<4f", 0.5, 1.5, 0.75, 1.25)
        cs_s1_entries = [
            ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", [4, 64], b_f8),
            ("model.layers.1.mlp.experts.gate_up_proj_blocks", "U8", [1, 4, 2, 16], b_mx_blk),
            ("model.layers.2.mlp.experts.w13_weight", "U8", [2, 4, 32], b_nv_w),
            ("model.layers.1.self_attn.k_proj.weight_scale_inv", "F32", [2, 2], b_scinv_rev),
        ]
        cs_s2_entries = [
            ("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", [2, 2], b_scinv_2d),
            ("model.layers.1.mlp.experts.gate_up_proj_scales", "U8", [1, 4, 2], b_mx_sc),
            ("model.layers.2.mlp.experts.w13_weight_scale", "F8_E4M3", [2, 4, 4], b_nv_sc),
            ("model.layers.2.mlp.experts.w13_weight_amax", "F32", [2], b_nv_amax),
            ("model.layers.2.mlp.experts.w13_weight_outer_scale_denominator", "F32", [1], b_nv_od),
            ("model.layers.1.self_attn.k_proj.weight", "F8_E4M3", [4, 64], b_f8_rev),
        ]
        cs_single_dir = td / "cs_single"
        cs_single_dir.mkdir()
        (cs_single_dir / "config.json").write_bytes((mock_src / "config.json").read_bytes())
        _write_single_st(cs_single_dir / "model-00001-of-00001.safetensors", cs_s1_entries + cs_s2_entries)

        cs_2sh_dir = td / "cs_2shard"
        cs_2sh_dir.mkdir()
        (cs_2sh_dir / "config.json").write_bytes((mock_src / "config.json").read_bytes())
        _write_single_st(cs_2sh_dir / "model-00001-of-00002.safetensors", cs_s1_entries)
        _write_single_st(cs_2sh_dir / "model-00002-of-00002.safetensors", cs_s2_entries)
        cs_wm = {
            **{nm_e: "model-00001-of-00002.safetensors" for nm_e, _, _, _ in cs_s1_entries},
            **{nm_e: "model-00002-of-00002.safetensors" for nm_e, _, _, _ in cs_s2_entries},
        }
        (cs_2sh_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": cs_wm}), encoding="utf-8")

        cs_out_ref = td / "cs_out_ref"
        cs_out_2sh = td / "cs_out_2sh"
        res_cs_ref = run_live_pack(
            slug="siligemma4_26b_a4b_v2", model_dir=cs_single_dir, out_dir=cs_out_ref,
            confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "xsh-ref"},
        )
        res_cs_2sh = run_live_pack(
            slug="siligemma4_26b_a4b_v2", model_dir=cs_2sh_dir, out_dir=cs_out_2sh,
            confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "xsh-2sh"},
        )
        require(
            res_cs_2sh["tensor_count"] == res_cs_ref["tensor_count"] == 5
            and res_cs_2sh["cross_shard_scales_resolved"] == 6,
            "CHK_CROSS_SHARD_COUNTS",
            f"2sh={res_cs_2sh}, ref={res_cs_ref}",
        )
        # Verify EXACT dequantized tensor parity across every single tensor between 2-shard cross-scale & single-shard!
        with Slqw5ArchiveLoader(cs_out_ref / "siligemma4_26b_a4b_v2.slqw", engine=engine) as l_ref, \
             Slqw5ArchiveLoader(cs_out_2sh / "siligemma4_26b_a4b_v2.slqw", engine=engine) as l_2sh:
            require(sorted(l_ref.tensors.keys()) == sorted(l_2sh.tensors.keys()), "CHK_KEYS", "key mismatch")
            for k_cs in sorted(l_ref.tensors.keys()):
                require(l_ref.dequant_tensor_f32(k_cs) == l_2sh.dequant_tensor_f32(k_cs), "CHK_DEQUANT_PARITY", k_cs)

        # Also test 2-shard cross-shard resolution through remote HF Hub cache symlinks (`blobs/` + `snapshots/`) + eviction!
        cs_hf_home = td / "cs_hf_home"
        cs_blobs = cs_hf_home / "hub" / "models--google--gemma-4-26B-A4B-it" / "blobs"
        cs_snap = cs_hf_home / "hub" / "models--google--gemma-4-26B-A4B-it" / "snapshots" / g4_moe_sp.pinned_sha
        cs_blobs.mkdir(parents=True)
        cs_snap.mkdir(parents=True)
        cs_src_bytes = {
            "config.json": (cs_2sh_dir / "config.json").read_bytes(),
            "model.safetensors.index.json": (cs_2sh_dir / "model.safetensors.index.json").read_bytes(),
            "model-00001-of-00002.safetensors": (cs_2sh_dir / "model-00001-of-00002.safetensors").read_bytes(),
            "model-00002-of-00002.safetensors": (cs_2sh_dir / "model-00002-of-00002.safetensors").read_bytes(),
        }
        cs_dl_seq: list[str] = []

        def _cs_mock_dl(*, repo_id: str, revision: str, filename: str, token: str | None = None) -> str:
            cs_dl_seq.append(filename)
            b_name = f"blob_{filename.replace('.', '_')}_{len(cs_dl_seq)}"
            (cs_blobs / b_name).write_bytes(cs_src_bytes[filename])
            link_p = cs_snap / filename
            if link_p.exists() or link_p.is_symlink():
                link_p.unlink()
            os.symlink(f"../../blobs/{b_name}", str(link_p))
            return str(link_p)

        cs_out_rem = td / "cs_out_remote"
        res_cs_rem = run_live_pack(
            slug="siligemma4_26b_a4b_v2", model_dir=None, out_dir=cs_out_rem,
            confirm_paid_run=True, hub_client=mock_hub, prefer_torch=False,
            env={"HF_JOB_ID": "xsh-rem", "HF_TOKEN": "tok", "HF_HOME": str(cs_hf_home)},
            hf_download_fn=_cs_mock_dl,
        )
        require(
            res_cs_rem["cross_shard_scales_resolved"] == 6
            and res_cs_rem["payload_sha256"] == res_cs_2sh["payload_sha256"]
            and res_cs_rem["evicted_remote_shards"] >= 3
            and not (cs_snap / "model-00001-of-00002.safetensors").exists()
            and not (cs_snap / "model-00002-of-00002.safetensors").exists()
            and not any(p.name.startswith("blob_model-0000") for p in cs_blobs.iterdir()),
            "CHK_REMOTE_CROSS_SHARD_EVICT",
            f"res={res_cs_rem}, dl={cs_dl_seq}, blobs={[p.name for p in cs_blobs.iterdir()]}",
        )

        # 3-shard aux batch fetch (Shard 1 & Shard 2 both reference scales in Shard 3 -> Shard 3 fetched as aux ONCE, prefetched_raw empty!)
        cs3_dir = td / "cs3_batch"
        cs3_dir.mkdir()
        (cs3_dir / "config.json").write_bytes((mock_src / "config.json").read_bytes())
        _write_single_st(cs3_dir / "model-00001-of-00003.safetensors", [("model.layers.0.q_proj.weight", "F8_E4M3", [4, 64], b_f8)])
        _write_single_st(cs3_dir / "model-00002-of-00003.safetensors", [("model.layers.1.k_proj.weight", "F8_E4M3", [4, 64], b_f8_rev)])
        _write_single_st(cs3_dir / "model-00003-of-00003.safetensors", [
            ("model.layers.0.q_proj.weight_scale_inv", "F32", [2, 2], b_scinv_2d),
            ("model.layers.1.k_proj.weight_scale_inv", "F32", [2, 2], b_scinv_rev),
            ("model.norm.weight", "F32", [64], b_nrm),
        ])
        cs3_wm = {
            "model.layers.0.q_proj.weight": "model-00001-of-00003.safetensors",
            "model.layers.1.k_proj.weight": "model-00002-of-00003.safetensors",
            "model.layers.0.q_proj.weight_scale_inv": "model-00003-of-00003.safetensors",
            "model.layers.1.k_proj.weight_scale_inv": "model-00003-of-00003.safetensors",
            "model.norm.weight": "model-00003-of-00003.safetensors",
        }
        cs3_res = CrossShardScaleResolver(cs3_wm, shard_fetcher=lambda sf: (cs3_dir / sf, None))
        for _sf3 in ("model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"):
            _ = list(_iter_safetensors_streaming(cs3_dir / _sf3, g4_moe_sp, prefer_torch=False, cross_shard_resolver=cs3_res))
        cs3_res.verify_all_consumed()
        require(
            cs3_res.aux_shard_fetch_count.get("model-00003-of-00003.safetensors") == 1
            and cs3_res.resolved_cross_shard_count == 2
            and len(cs3_res.prefetched_raw) == 0,
            "CHK_AUX_BATCH_FETCH",
            f"counts={cs3_res.aux_shard_fetch_count}, prefetched={list(cs3_res.prefetched_raw.keys())}",
        )

        # Stdlib per-expert os.pread on 3-D F8_E4M3 + 3-D scale_inv MoE tensor!
        st_3d_f8 = td / "moe3d_f8.safetensors"
        _write_single_st(st_3d_f8, [
            ("model.layers.0.experts.gate_proj", "F8_E4M3", [2, 4, 64], b_f8 + b_f8_rev),
            ("model.layers.0.experts.gate_proj_scale_inv", "F32", [2, 2, 2], b_scinv_2d + b_scinv_rev),
        ])
        out_3d_f8 = list(_iter_safetensors_streaming(st_3d_f8, g4_moe_sp, prefer_torch=False))
        require(len(out_3d_f8) == 2 and out_3d_f8[0][0].endswith(".expert_0") and out_3d_f8[1][0].endswith(".expert_1"),
                "CHK_STDLIB_3D_F8", str([(x[0], x[1]) for x in out_3d_f8]))

        # Dual-scale F8 (`_scale_inv` + U8 `_scale`) rejected fail-closed (`FP8_AMBIGUOUS_SCALE`) + up-front unsupported regex reject!
        st_dual_f8 = td / "dual_f8.safetensors"
        _write_single_st(st_dual_f8, [
            ("model.layers.0.q_proj.weight", "F8_E4M3", [4, 64], b_f8),
            ("model.layers.0.q_proj.weight_scale_inv", "F32", [1], struct.pack("<f", 1.0)),
            ("model.layers.0.q_proj.weight_scale", "U8", [4, 2], bytes([127] * 8)),
        ])
        v5_neg.append(_expect_error("FP8_AMBIGUOUS_SCALE", lambda: list(_iter_safetensors_streaming(st_dual_f8, g4_moe_sp, prefer_torch=False))))
        v5_neg.append(_expect_error("UNCONSUMED_WEIGHT_SCALE", lambda: CrossShardScaleResolver({
            "model.layers.0.q_proj.weight": "s1.safetensors",
            "model.layers.0.q_proj.weight_scale_unknown": "s2.safetensors",
        })))

        # Golden synthetic NVFP4 numeric parity test pinning Inkling-2-Mini (`outer_denom=2688.0 + amax=0.12112`)
        # vs NVIDIA ModelOpt (`scale_2 = 0.12112 / 2688.0`) against exact analytical formula!
        g_amax = 0.12112
        g_outer = 2688.0
        g_sbyte = 0x58  # FP8_E4M3FN_LUT[0x58] = 16.0 (exact power-of-2 positive scale)
        g_w_bytes = bytes([0x72] * (4 * 32))  # lo nibble 0x2 = 1.0, hi nibble 0x7 = 6.0
        g_s_bytes = bytes([g_sbyte] * (4 * 4))
        st_nv_ink = td / "golden_nvfp4_inkling.safetensors"
        _write_single_st(st_nv_ink, [
            ("model.layers.0.w.weight", "U8", [4, 32], g_w_bytes),
            ("model.layers.0.w.weight_scale", "F8_E4M3", [4, 4], g_s_bytes),
            ("model.layers.0.w.weight_amax", "F32", [1], struct.pack("<f", g_amax)),
            ("model.layers.0.w.weight_outer_scale_denominator", "F32", [1], struct.pack("<f", g_outer)),
        ])
        st_nv_opt = td / "golden_nvfp4_modelopt.safetensors"
        _write_single_st(st_nv_opt, [
            ("model.layers.0.w.weight", "U8", [4, 32], g_w_bytes),
            ("model.layers.0.w.weight_scale", "F8_E4M3", [4, 4], g_s_bytes),
            ("model.layers.0.w.weight_scale_2", "F32", [1], struct.pack("<f", g_amax / g_outer)),
        ])
        vals_ink = next(_iter_safetensors_streaming(st_nv_ink, ink_sp, prefer_torch=False))[3]
        vals_opt = next(_iter_safetensors_streaming(st_nv_opt, ink_sp, prefer_torch=False))[3]
        exp_lo = 1.0 * FP8_E4M3FN_LUT[g_sbyte] * (g_amax / g_outer)
        exp_hi = 6.0 * FP8_E4M3FN_LUT[g_sbyte] * (g_amax / g_outer)
        require(
            max(abs(a - b) for a, b in zip(vals_ink, vals_opt)) <= 1e-6
            and abs(vals_ink[0] - exp_lo) <= 1e-6
            and abs(vals_ink[1] - exp_hi) <= 1e-6,
            "CHK_GOLDEN_NVFP4_PARITY",
            f"ink0={vals_ink[0]}, ink1={vals_ink[1]}, exp=({exp_lo}, {exp_hi})",
        )

        # Cross-shard fail-closed negative controls:
        # 1) Cross-shard scale without fetcher -> ST_SCALE_COMPANION_CROSS_SHARD
        v5_neg.append(_expect_error(
            "ST_SCALE_COMPANION_CROSS_SHARD",
            lambda: list(_iter_safetensors_streaming(cs_2sh_dir / "model-00001-of-00002.safetensors", g4_moe_sp, prefer_torch=False, weight_map=cs_wm)),
        ))
        # 2) Companion-less 2-D U8 weight -> UNSCALED_U8_WEIGHT (NEVER raw U8 -> FP32!)
        st_raw_u8 = td / "unscaled_u8.safetensors"
        _write_single_st(st_raw_u8, [("model.layers.0.mlp.w.weight", "U8", [4, 64], bytes([42] * 256))])
        v5_neg.append(_expect_error("UNSCALED_U8_WEIGHT", lambda: list(_iter_safetensors_streaming(st_raw_u8, ink_sp, prefer_torch=False))))
        # 3) Cross-shard recognized scale whose F32 base never consumes it -> UNCONSUMED_WEIGHT_SCALE
        cs_bad_dir = td / "cs_bad_uncons"
        cs_bad_dir.mkdir()
        (cs_bad_dir / "config.json").write_bytes((mock_src / "config.json").read_bytes())
        _write_single_st(cs_bad_dir / "model-00001-of-00002.safetensors", [("model.layers.0.w.weight", "F32", [4, 64], b"\x00" * 1024)])
        _write_single_st(cs_bad_dir / "model-00002-of-00002.safetensors", [("model.layers.0.w.weight_scale", "F32", [1], struct.pack("<f", 1.0))])
        (cs_bad_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {
                "model.layers.0.w.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.w.weight_scale": "model-00002-of-00002.safetensors",
            }}),
            encoding="utf-8",
        )
        v5_neg.append(_expect_error("UNCONSUMED_WEIGHT_SCALE", lambda: run_live_pack(
            slug="siligemma4_26b_a4b_v2", model_dir=cs_bad_dir, out_dir=td / "cs_bad_out",
            confirm_paid_run=True, prefer_torch=False, env={"HF_JOB_ID": "xsh-bad"},
        )))

        # Fail-closed: Unconsumed scale companion, MXFP8 NaN scale (255), non-divisible 2-D scale_inv, ambiguous NVFP4 scale!

        st_uncons = td / "unconsumed_scale.safetensors"
        _write_single_st(st_uncons, [
            ("model.layers.0.mlp.w.weight", "F32", [4, 64], b"\x00" * (4 * 64 * 4)),
            ("model.layers.0.mlp.w.weight_scale_unknown", "F32", [1], struct.pack("<f", 1.0)),
        ])
        v5_neg.append(_expect_error("UNCONSUMED_WEIGHT_SCALE", lambda: list(_iter_safetensors_streaming(st_uncons, ink_sp, prefer_torch=False))))

        st_mxnan = td / "mxfp8_nan.safetensors"
        _write_single_st(st_mxnan, [
            ("model.layers.20.mlp.experts.w13_weight", "F8_E4M3", [1, 4, 64], bytes([0x38] * 256)),
            ("model.layers.20.mlp.experts.w13_weight_scale", "U8", [1, 4, 2], bytes([255] * 8)),
        ])
        v5_neg.append(_expect_error("MXFP8_NAN_SCALE", lambda: list(_iter_safetensors_streaming(st_mxnan, ink_sp, prefer_torch=False))))

        st_bad2d = td / "bad_2d_scinv.safetensors"
        _write_single_st(st_bad2d, [
            ("model.layers.0.q_proj.weight", "F8_E4M3", [4, 64], bytes([0x38] * 256)),
            ("model.layers.0.q_proj.weight_scale_inv", "F32", [3, 3], struct.pack("<9f", *[1.0] * 9)),
        ])
        v5_neg.append(_expect_error("FP8_SCALE_SHAPE", lambda: list(_iter_safetensors_streaming(st_bad2d, g4_moe_sp, prefer_torch=False))))

        st_ambig = td / "nvfp4_ambig.safetensors"
        _write_single_st(st_ambig, [
            ("model.layers.0.w.weight", "U8", [4, 32], bytes([0x22] * 128)),
            ("model.layers.0.w.weight_scale", "F8_E4M3", [4, 4], bytes([0x38] * 16)),
            ("model.layers.0.w.weight_amax", "F32", [1], struct.pack("<f", 1.0)),
            ("model.layers.0.w.weight_scale_2", "F32", [1], struct.pack("<f", 1.0)),
        ])
        v5_neg.append(_expect_error("NVFP4_AMBIGUOUS_GLOBAL_SCALE", lambda: list(_iter_safetensors_streaming(st_ambig, ink_sp, prefer_torch=False))))

        # GPU-flavor HF job without CUDA MUST fail closed BEFORE downloading shards!
        dl_should_not_run: list[str] = []
        _cuda_up = False
        try:
            import torch as _t_chk
            _cuda_up = bool(_t_chk.cuda.is_available())
        except ImportError:
            _cuda_up = False
        if not _cuda_up:
            v5_neg.append(_expect_error("CUDA_UNAVAILABLE_ON_GPU_JOB", lambda: _assert_cuda_guard_if_gpu_job(
                {"HF_JOB_ID": "gpu-job-1", "HF_JOB_FLAVOR": "rtx-pro-6000"}, prefer_torch=True, device=None,
            )))
            v5_neg.append(_expect_error("CUDA_UNAVAILABLE_ON_GPU_JOB", lambda: run_live_pack(
                slug="siliqwen4_v2_b2pro", model_dir=None, out_dir=td / "o_nocuda", confirm_paid_run=True,
                prefer_torch=True, device=None,
                env={"HF_JOB_ID": "gpu-job-2", "HF_JOB_FLAVOR": "rtx-pro-6000"},
                hf_download_fn=lambda **kw: (dl_should_not_run.append(str(kw)), "")[1],
            )))
        else:
            v5_neg.append(_expect_error("CUDA_OOM_GUARD", lambda: _assert_cuda_guard_if_gpu_job(
                {"HF_JOB_ID": "gpu-job-1", "HF_JOB_FLAVOR": "rtx-pro-6000"}, prefer_torch=True, device="cuda:0",
                min_free_vram_bytes=10 ** 18,
            )))
            v5_neg.append(_expect_error("CUDA_OOM_GUARD", lambda: run_live_pack(
                slug="siliqwen4_v2_b2pro", model_dir=None, out_dir=td / "o_nocuda", confirm_paid_run=True,
                prefer_torch=True, device="cuda:99",
                env={"HF_JOB_ID": "gpu-job-2", "HF_JOB_FLAVOR": "rtx-pro-6000"},
                hf_download_fn=lambda **kw: (dl_should_not_run.append(str(kw)), "")[1],
            )))
        require(len(dl_should_not_run) == 0, "CHK_DOWNLOADED_BEFORE_CUDA_GUARD", str(dl_should_not_run))

        # Stdlib dequant rejects > 4M elems with STAGE2_TORCH_REQUIRED (no Python float list OOM!)
        _fd_cap = os.open(str(arc_p), os.O_RDONLY)
        try:
            v5_neg.append(_expect_error("STAGE2_TORCH_REQUIRED", lambda: _dequant_slqw_entry_from_fd(
                _fd_cap, 0, {"name": "huge.weight", "offset": 0, "nbytes": 16, "codec_id": CODEC_D4_SHIFT256_H64, "shape": [4096, 4096]}
            )))
        finally:
            os.close(_fd_cap)

        # Mocked --live-pack + --live-stage2-verify + launcher + CLI negative controls
        v5_neg.append(_expect_error("LIVE_SPEND_GUARD_BLOCKED", lambda: run_live_pack(
            slug="siligemma4_31b_v2", model_dir=mock_src, out_dir=td / "o_no_guard", confirm_paid_run=False, env={})))
        v5_neg.append(_expect_error("LIVE_SPEND_GUARD_BLOCKED", lambda: run_live_stage2_verify(
            slug="siligemma4_26b_a4b_v2", model_dir=mock_src, out_dir=mock_out_s2, confirm_paid_run=True, env={})))
        v5_neg.append(_expect_error("BUDGET_CAP_EXCEEDED", lambda: run_live_pack(
            slug="siliqwen4_v2_b2pro", model_dir=mock_src, out_dir=td / "o_bcap",
            confirm_paid_run=True, max_budget_usd=Fraction(1, 1), env={"HF_JOB_ID": "mock-j"})))
        v5_neg.append(_expect_error("TIMEOUT_CAP_EXCEEDED", lambda: run_live_pack(
            slug="silimistral_24b_v2", model_dir=mock_src, out_dir=td / "o_tcap",
            confirm_paid_run=True, timeout_min=999, env={"HF_JOB_ID": "mock-j"})))
        v5_neg.append(_expect_error("PINNED_SHA_MISMATCH", lambda: run_live_pack(
            slug="silimistral_24b_v2", model_dir=mock_src, out_dir=td / "o_rev",
            confirm_paid_run=True, revision="main", env={"HF_JOB_ID": "mock-j"})))
        v5_neg.append(_expect_error("LICENSE_INHERITANCE_VIOLATION", lambda: validate_license_inheritance(
            "other", "openmdw-1.1", False, "apache-2.0", None, True)))
        v5_neg.append(_expect_error("LIVE_SPEND_GUARD_BLOCKED", lambda: v5_packer_main(["--live-batch", "core8"])))
        require(resolve_slug_or_family("gemma4_dense") == "siligemma4_31b_v2", "CHK_FAMILY_ALIAS", "family alias failed")
        prose_bad = td / "prose_slop"
        prose_bad.mkdir()
        (prose_bad / "README.md").write_text("This revolutionary release unlocks the full potential.\n", encoding="utf-8")
        v5_neg.append(_expect_error("PROSE_HYGIENE_GATE_FAILED", lambda: scan_dir_release_hygiene(prose_bad)))
        leak_bad = td / "leak_host"
        leak_bad.mkdir()
        (leak_bad / "notes.txt").write_text("/ho" + "me/alice/local/path\n", encoding="utf-8")
        v5_neg.append(_expect_error("RELEASE_HYGIENE_VIOLATION", lambda: scan_dir_release_hygiene(leak_bad)))
        draft_bad = td / "draft_marker"
        draft_bad.mkdir()
        (draft_bad / "README.md").write_text("Status: DO-NOT-" + "PUBLISH draft\n", encoding="utf-8")
        v5_neg.append(_expect_error("RELEASE_HYGIENE_VIOLATION", lambda: scan_dir_release_hygiene(draft_bad)))
        v5_neg.append(_expect_error("BAD_NAMESPACE", lambda: run_live_pack(
            slug="silimistral_24b_v2", model_dir=mock_src, out_dir=td / "o_badns",
            namespace="../bad", confirm_paid_run=True, env={"HF_JOB_ID": "mock-j"})))
        v5_neg.append(_expect_error("REPO_TREE_WEIGHTS_FORBIDDEN", lambda: run_live_pack(
            slug="silimistral_24b_v2", model_dir=mock_src, out_dir=_REPO_ROOT / "_forbidden_weights_out",
            namespace="example-org", confirm_paid_run=True, env={"HF_JOB_ID": "mock-j"})))

        # Real CLI job ID parsing + detached inspect poll + timeout breach + `hf jobs cancel --namespace example-org`!
        require(parse_hf_job_id('{"id":"6b13d18b5f905d980059e3ad","url":"https://huggingface.co/jobs/example-org/6b13d18b5f905d980059e3ad"}') == "6b13d18b5f905d980059e3ad", "CHK_PARSE_JSON", "json")
        require(parse_hf_job_id("Job started\nid: 6b13d18b5f905d980059e3ad\n") == "6b13d18b5f905d980059e3ad", "CHK_PARSE_HUMAN", "human")
        require(parse_hf_job_id("example-org/6b13d18b5f905d980059e3ad\n") == "6b13d18b5f905d980059e3ad", "CHK_PARSE_QUIET", "quiet")
        seen_argv: list[list[str]] = []

        def _mock_runner(argv: list[str]) -> tuple[int, str, str]:
            seen_argv.append(argv)
            if argv[:3] == ["hf", "jobs", "cancel"]:
                return 0, '{"id":"6b13d18b5f905d980059e3ad"}', ""
            if argv[:3] == ["hf", "jobs", "inspect"]:
                return 0, '{"id":"6b13d18b5f905d980059e3ad","status":{"stage":"RUNNING"}}', ""
            if argv[:4] == ["hf", "jobs", "uv", "run"]:
                return 0, '{"id":"6b13d18b5f905d980059e3ad","name":"sili-v5-siliqwen4_v2_b2pro-s1"}', ""
            return 1, "", "unexpected cmd"

        clk = [0.0]
        def _adv_clk() -> float:
            cur = clk[0]
            clk[0] += 10000.0
            return cur

        v5_neg.append(_expect_error("HF_JOB_TIMEOUT", lambda: launch_hf_jobs_batch(
            ["siliqwen4_v2_b2pro"], namespace="example-org", dry_run=False, confirm_paid_run=True,
            runner=_mock_runner, sleep_fn=lambda _: None, monotonic_fn=_adv_clk)))
        require(["hf", "jobs", "cancel", "--namespace", "example-org", "6b13d18b5f905d980059e3ad"] in seen_argv,
                "MOCK_CANCEL_MISSING", str(seen_argv))

        # Live Stage-1 -> pinned 40-char staging_revision Stage-2 handoff AND submit-timeout orphan `hf jobs ps` cancel!
        seen_s12: list[list[str]] = []
        def _mock_s12_runner(argv: list[str]) -> tuple[int, str, str]:
            seen_s12.append(argv)
            if argv[:4] == ["hf", "jobs", "uv", "run"]:
                return 0, '{"id":"job-s12-001"}', ""
            if argv[:3] == ["hf", "jobs", "inspect"]:
                return 0, '{"id":"job-s12-001","status":{"stage":"COMPLETED"}}', ""
            return 1, "", "unexpected"
        res_s12 = launch_hf_jobs_batch(
            ["siliqwen4_v2_b2pro"], namespace="example-org", dry_run=False, confirm_paid_run=True,
            runner=_mock_s12_runner, resolve_staging_revision_fn=lambda _r: "c" * 40,
            sleep_fn=lambda _: None, monotonic_fn=lambda: 1.0,
        )
        s2_sub_argv = next(a for a in seen_s12 if "--live-stage2-verify" in a)
        require(res_s12["jobs_executed"] == 2 and "--staging-revision" in s2_sub_argv and s2_sub_argv[s2_sub_argv.index("--staging-revision") + 1] == "c" * 40,
                "CHK_PINNED_S2_HANDOFF", str(s2_sub_argv))

        seen_orph: list[list[str]] = []
        def _mock_timeout_orphan_runner(argv: list[str]) -> tuple[int, str, str]:
            seen_orph.append(argv)
            if argv[:4] == ["hf", "jobs", "uv", "run"]:
                raise SiliVerticalError("HF_JOB_SUBMIT_TIMEOUT", "simulated client submit timeout")
            if argv[:3] == ["hf", "jobs", "ps"]:
                return 0, '[{"id":"orphan-job-999","name":"sili-v5-siliqwen4_v2_b2pro-s1","status":{"stage":"RUNNING"}}]', ""
            if argv[:3] == ["hf", "jobs", "cancel"]:
                return 0, '{"id":"orphan-job-999"}', ""
            return 1, "", "unexpected"
        v5_neg.append(_expect_error("HF_JOB_SUBMIT_TIMEOUT", lambda: launch_hf_jobs_batch(
            ["siliqwen4_v2_b2pro"], namespace="example-org", dry_run=False, confirm_paid_run=True,
            runner=_mock_timeout_orphan_runner, sleep_fn=lambda _: None, monotonic_fn=lambda: 0.0,
        )))
        require(["hf", "jobs", "cancel", "--namespace", "example-org", "orphan-job-999"] in seen_orph,
                "CHK_ORPHAN_CANCEL_MISSING", str(seen_orph))
        require(parse_hf_jobs_ps_active_ids('[{"id":"a1","status":{"stage":"RUNNING"}},{"id":"a2","status":{"stage":"COMPLETED"}}]') == ["a1"],
                "CHK_PS_PARSE", "ps parse mismatch")
        # Fail-closed `parse_hf_jobs_ps_active_ids` on r_name=None & real CLI string `status` shapes!
        require(
            parse_hf_jobs_ps_active_ids(
                '[{"id":"unnamed-foreign","status":"RUNNING"},{"id":"done-str","name":"sili-v5-siliqwen4_v2_b2pro-s1","status":"COMPLETED"},'
                '{"id":"match-str","name":"sili-v5-siliqwen4_v2_b2pro-s1","status":"RUNNING"},'
                '{"id":"match-lbl","labels":{"name":"sili-v5-siliqwen4_v2_b2pro-s1"},"status":"PENDING"}]',
                expected_name="sili-v5-siliqwen4_v2_b2pro-s1",
            ) == ["match-str", "match-lbl"]
            and parse_hf_job_stage('{"id":"j1","status":"COMPLETED"}') == "COMPLETED",
            "CHK_PS_FAIL_CLOSED",
            "failed to reject unnamed row or parse string status",
        )
        v5_neg.append("CHK_PS_FAIL_CLOSED_NAME_AND_STR_STATUS")

    require(len(v5_neg) >= 115, "V5_NEG_COUNT", f"expected >= 115 v5/adapter negative controls, got {len(v5_neg)}")
    return {
        "slqw_v5_families_c11_verified": len(PHASE1_FAMILIES),
        "a1_geglu_err": round(err_geglu, 9),
        "a1_relu2_err": round(err_relu2, 9),
        "a1_clamped_swiglu_err": round(err_csw, 9),
        "a1_softcap_err": round(err_scap, 9),
        "a2_mamba2_64step_err": round(err_m2_max, 9),
        "a3_swa_kbias_sink_softcap_err": round(err_a3_swa, 9),
        "a3_k_eq_v_err": round(err_a3_kev, 9),
        "a4_d4_4d4star_err": round(err_d4s, 9),
        "a4_d4_shift256_h128_err": round(err_d4h, 9),
        "e8_pack_roundtrip_err": round(err_e8p, 9),
        "mock_live_pack_ok": True,
        "core8f_cost_usd_exact": c_core["total_usd_exact"],
        "full11_cost_usd_exact": c_full["total_usd_exact"],
        "v5_neg_controls_count": len(v5_neg),
        "v5_neg_controls": v5_neg,
    }


def test_cuda_v5_adapters_parity(engine: NativeEngine) -> dict[str, Any]:
    """Live short (<5s) sm_86 CUDA parity & fail-closed regression suite for all 8 A1..A4 kernels."""
    import gc
    import math
    import torch

    require(torch.cuda.is_available() and engine.cuda_available(), "CUDA_REQ", "CUDA required")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)

    def _run() -> dict[str, Any]:
        rng = random.Random(20261205)
        st = int(torch.cuda.current_stream(dev).cuda_stream)

        # A1: GeGLU, ReLU^2, ClampedSwiGLU (+bias), Logit Softcap
        n1 = 64
        g1 = [rng.uniform(-9.0, 9.0) for _ in range(n1)]
        u1 = [rng.uniform(-9.0, 9.0) for _ in range(n1)]
        gb1 = [rng.uniform(-0.5, 0.5) for _ in range(16)]
        ub1 = [rng.uniform(-0.5, 0.5) for _ in range(16)]
        tg = torch.tensor(g1, dtype=torch.float32, device=dev)
        tu = torch.tensor(u1, dtype=torch.float32, device=dev)
        tgb = torch.tensor(gb1, dtype=torch.float32, device=dev)
        tub = torch.tensor(ub1, dtype=torch.float32, device=dev)
        to = torch.empty((n1,), dtype=torch.float32, device=dev)

        engine.cuda_geglu_mul_devptr(int(tg.data_ptr()), int(tu.data_ptr()), int(to.data_ptr()), n1, st)
        e_geglu = _max_abs_err(geglu_mul_py(g1, u1), to.cpu().tolist())
        engine.cuda_relu2_devptr(int(tg.data_ptr()), int(to.data_ptr()), n1, st)
        e_relu2 = _max_abs_err(relu2_py(g1), to.cpu().tolist())
        engine.cuda_clamped_swiglu_devptr(
            int(tg.data_ptr()), int(tu.data_ptr()), int(tgb.data_ptr()), int(tub.data_ptr()),
            int(to.data_ptr()), 4, 16, 1.702, 7.0, st,
        )
        e_csw = _max_abs_err(clamped_swiglu_py(g1, u1, gate_bias=gb1, up_bias=ub1, interm=16), to.cpu().tolist())
        engine.cuda_logit_softcap_devptr(int(tg.data_ptr()), int(to.data_ptr()), n1, 20.0, st)
        e_scap = _max_abs_err(logit_softcap_py(g1, 20.0), to.cpu().tolist())
        require(max(e_geglu, e_relu2, e_csw, e_scap) <= 1e-4, "CUDA_A1_PARITY",
                f"geglu={e_geglu}, relu2={e_relu2}, csw={e_csw}, scap={e_scap}")

        # A1 CUDA fail-closed NaN check
        t_nan = torch.tensor([float("nan")] + [1.0] * (n1 - 1), dtype=torch.float32, device=dev)
        c_a1_nan = _expect_error("GEGLU_CUDA_ERR_-18", lambda: engine.cuda_geglu_mul_devptr(int(t_nan.data_ptr()), int(tu.data_ptr()), int(to.data_ptr()), n1, st))

        # A2: Mamba-2 64-step recurrent CUDA parity + unstable A>0 (-19) rejection
        B2, H2, ng2, D2, N2 = 1, 8, 2, 8, 32
        st_py = [0.0] * (B2 * H2 * D2 * N2)
        st_g = torch.zeros((B2 * H2 * D2 * N2,), dtype=torch.float32, device=dev)
        a2 = [-0.4 - 0.2 * h for h in range(H2)]
        d2 = [0.1 * (h + 1) for h in range(H2)]
        ta2 = torch.tensor(a2, dtype=torch.float32, device=dev)
        td2 = torch.tensor(d2, dtype=torch.float32, device=dev)
        to2 = torch.empty((B2 * H2 * D2,), dtype=torch.float32, device=dev)
        e_m2 = 0.0
        for _ in range(64):
            x2 = [rng.uniform(-0.3, 0.3) for _ in range(B2 * H2 * D2)]
            b2 = [rng.uniform(-0.2, 0.2) for _ in range(B2 * ng2 * N2)]
            c2 = [rng.uniform(-0.2, 0.2) for _ in range(B2 * ng2 * N2)]
            dt2 = [rng.uniform(0.01, 0.12) for _ in range(B2 * H2)]
            y2_py, st_py = mamba2_recurrent_step_py(x2, b2, c2, dt2, a2, d2, st_py, B=B2, H=H2, ng=ng2, D=D2, N=N2)
            tx2 = torch.tensor(x2, dtype=torch.float32, device=dev)
            tb2 = torch.tensor(b2, dtype=torch.float32, device=dev)
            tc2 = torch.tensor(c2, dtype=torch.float32, device=dev)
            tdt2 = torch.tensor(dt2, dtype=torch.float32, device=dev)
            engine.cuda_mamba2_recurrent_step_devptr(
                int(tx2.data_ptr()), int(tb2.data_ptr()), int(tc2.data_ptr()),
                int(tdt2.data_ptr()), int(ta2.data_ptr()), int(td2.data_ptr()),
                int(st_g.data_ptr()), int(to2.data_ptr()), B2, H2, ng2, D2, N2, st,
            )
            e_m2 = max(e_m2, _max_abs_err(y2_py, to2.cpu().tolist()))
        require(e_m2 <= 1e-4, "CUDA_A2_PARITY", f"mamba2 64-step CUDA err={e_m2}")
        ta2_bad = torch.tensor([+0.5] + a2[1:], dtype=torch.float32, device=dev)
        c_a2_unst = _expect_error("MAMBA2_CUDA_ERR_-19", lambda: engine.cuda_mamba2_recurrent_step_devptr(
            int(tx2.data_ptr()), int(tb2.data_ptr()), int(tc2.data_ptr()),
            int(tdt2.data_ptr()), int(ta2_bad.data_ptr()), int(td2.data_ptr()),
            int(st_g.data_ptr()), int(to2.data_ptr()), B2, H2, ng2, D2, N2, st,
        ))
        # CUDA: B=2 partial-mutation atomic rollback & deterministic -18 > -19 precedence!
        st_b2 = torch.full((2 * 2 * 2 * 4,), 3.5, dtype=torch.float32, device=dev)
        st_b2_snap = st_b2.clone()
        out_b2 = torch.full((2 * 2 * 2,), -9.0, dtype=torch.float32, device=dev)
        out_b2_snap = out_b2.clone()
        x_b2_nan = torch.tensor([0.5, 0.5, 0.5, 0.5, float("nan"), 0.5, 0.5, 0.5], dtype=torch.float32, device=dev)
        b_b2 = torch.ones((2 * 1 * 4,), dtype=torch.float32, device=dev)
        c_b2 = torch.ones((2 * 1 * 4,), dtype=torch.float32, device=dev)
        dt_b2 = torch.full((2 * 2,), 0.1, dtype=torch.float32, device=dev)
        a_b2_ok = torch.tensor([-1.0, -1.0], dtype=torch.float32, device=dev)
        a_b2_bad = torch.tensor([+1.0, -1.0], dtype=torch.float32, device=dev)
        c_a2_atomic_nan = _expect_error("MAMBA2_CUDA_ERR_-18", lambda: engine.cuda_mamba2_recurrent_step_devptr(
            int(x_b2_nan.data_ptr()), int(b_b2.data_ptr()), int(c_b2.data_ptr()),
            int(dt_b2.data_ptr()), int(a_b2_ok.data_ptr()), 0,
            int(st_b2.data_ptr()), int(out_b2.data_ptr()), 2, 2, 1, 2, 4, st,
        ))
        require(bool(torch.equal(st_b2, st_b2_snap)) and bool(torch.equal(out_b2, out_b2_snap)),
                "CHK_CUDA_PARTIAL_MUTATION", "CUDA A2 mutated b=0 state/out on b=1 NaN!")
        # Simultaneous unstable A>0 AND x=NaN must deterministically return -18 with 0 mutation!
        c_a2_prio = _expect_error("MAMBA2_CUDA_ERR_-18", lambda: engine.cuda_mamba2_recurrent_step_devptr(
            int(x_b2_nan.data_ptr()), int(b_b2.data_ptr()), int(c_b2.data_ptr()),
            int(dt_b2.data_ptr()), int(a_b2_bad.data_ptr()), 0,
            int(st_b2.data_ptr()), int(out_b2.data_ptr()), 2, 2, 1, 2, 4, st,
        ))
        require(bool(torch.equal(st_b2, st_b2_snap)) and bool(torch.equal(out_b2, out_b2_snap)),
                "CHK_CUDA_PRIO_MUTATION", "CUDA A2 mutated state on mixed fault!")
        # Mid-update FP32 overflow on d=1 must fail closed with ZERO mutation!
        x_b2_ov = torch.tensor([1.0, 1e30, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=dev)
        b_b2_ov = torch.full((2 * 1 * 4,), 1e20, dtype=torch.float32, device=dev)
        dt_b2_ov = torch.ones((2 * 2,), dtype=torch.float32, device=dev)
        c_a2_ov = _expect_error("MAMBA2_CUDA_ERR_-18", lambda: engine.cuda_mamba2_recurrent_step_devptr(
            int(x_b2_ov.data_ptr()), int(b_b2_ov.data_ptr()), int(c_b2.data_ptr()),
            int(dt_b2_ov.data_ptr()), int(a_b2_ok.data_ptr()), 0,
            int(st_b2.data_ptr()), int(out_b2.data_ptr()), 2, 2, 1, 2, 4, st,
        ))
        require(bool(torch.equal(st_b2, st_b2_snap)) and bool(torch.equal(out_b2, out_b2_snap)),
                "CHK_CUDA_OV_MUTATION", "CUDA A2 mutated state on mid-loop FP32 overflow!")

        # A3: Universal NVFP4 GQA v5 CUDA parity (SWA ring + k_bias + attn_sinks + rel_pos_bias + softcap + k_eq_v + NoPE)
        nq3, nkv3, hd3, cap3 = 4, 2, 32, 6
        q3 = [rng.uniform(-0.5, 0.5) for _ in range(nq3 * hd3)]
        k3_lin = [rng.uniform(-0.5, 0.5) for _ in range(cap3 * nkv3 * hd3)]
        v3_raw = [rng.uniform(-0.5, 0.5) for _ in range(cap3 * nkv3 * hd3)]
        kb3 = [rng.choice((-16.0, 16.0)) + rng.uniform(-0.5, 0.5) for _ in range(nkv3 * hd3)]
        sinks3 = [rng.uniform(-1.0, 1.0) for _ in range(nq3)]
        rpb3 = [rng.uniform(-0.3, 0.3) for _ in range(nq3 * cap3)]
        kq3, ksc3 = engine.nvfp4_pack_cpu(k3_lin, cap3 * nkv3, hd3)
        vq3, vsc3 = engine.nvfp4_pack_cpu(v3_raw, cap3 * nkv3, hd3)
        tq3 = torch.tensor(q3, dtype=torch.float32, device=dev)
        tkq3 = torch.tensor(list(kq3), dtype=torch.uint8, device=dev)
        tksc3 = torch.tensor(list(ksc3), dtype=torch.uint8, device=dev)
        tvq3 = torch.tensor(list(vq3), dtype=torch.uint8, device=dev)
        tvsc3 = torch.tensor(list(vsc3), dtype=torch.uint8, device=dev)
        tkb3 = torch.tensor(kb3, dtype=torch.float32, device=dev)
        tsk3 = torch.tensor(sinks3, dtype=torch.float32, device=dev)
        trb3 = torch.tensor(rpb3, dtype=torch.float32, device=dev)
        to3 = torch.empty((nq3 * hd3,), dtype=torch.float32, device=dev)
        sc3 = 3.87 / math.sqrt(hd3)
        engine.cuda_nvfp4_gqa_v5_decode_devptr(
            int(tq3.data_ptr()), int(tkq3.data_ptr()), int(tksc3.data_ptr()), int(tvq3.data_ptr()), int(tvsc3.data_ptr()),
            int(tkb3.data_ptr()), int(tsk3.data_ptr()), int(trb3.data_ptr()), int(to3.data_ptr()),
            nq3, nkv3, hd3, 4, cap3, cap3, False, sc3, 20.0, st,
        )
        e_a3_swa = _max_abs_err(
            nvfp4_gqa_v5_decode_py(q3, kq3, ksc3, vq3, vsc3, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3,
                                   start_pos=4, seq_len=cap3, kv_ring_cap=cap3, k_eq_v=False,
                                   k_bias=kb3, attn_sinks=sinks3, rel_pos_bias=rpb3, attn_scale=sc3, logit_softcap=20.0),
            to3.cpu().tolist(),
        )
        engine.cuda_nvfp4_gqa_v5_decode_devptr(
            int(tq3.data_ptr()), int(tkq3.data_ptr()), int(tksc3.data_ptr()), 0, 0,
            0, 0, 0, int(to3.data_ptr()),
            nq3, nkv3, hd3, 0, cap3, 0, True, 0.0, 0.0, st,
        )
        e_a3_kev = _max_abs_err(
            nvfp4_gqa_v5_decode_py(q3, kq3, ksc3, None, None, n_q_heads=nq3, n_kv_heads=nkv3, hd=hd3,
                                   start_pos=0, seq_len=cap3, kv_ring_cap=0, k_eq_v=True),
            to3.cpu().tolist(),
        )
        require(max(e_a3_swa, e_a3_kev) <= 1e-4, "CUDA_A3_PARITY", f"swa={e_a3_swa}, kev={e_a3_kev}")
        # NoPE rot_dim=0 CUDA zero-op
        engine.cuda_rope_apply_bh_devptr(int(tq3.data_ptr()), 0, 0, 1, nq3, 1, hd3, 0, st)
        tksc_bad = tksc3.clone()
        tksc_bad[0] = 255
        c_a3_nan = _expect_error("GQA_V5_CUDA_ERR_-17", lambda: engine.cuda_nvfp4_gqa_v5_decode_devptr(
            int(tq3.data_ptr()), int(tkq3.data_ptr()), int(tksc_bad.data_ptr()), 0, 0, 0, 0, 0, int(to3.data_ptr()),
            nq3, nkv3, hd3, 0, cap3, 0, True, 0.0, 0.0, st,
        ))
        # CUDA: seq_len > kv_ring_cap & non-finite logit overflow
        c_a3_ring = _expect_error("A3_RING_OVERFLOW", lambda: engine.cuda_nvfp4_gqa_v5_decode_devptr(
            int(tq3.data_ptr()), int(tkq3.data_ptr()), int(tksc3.data_ptr()), 0, 0, 0, 0, 0, int(to3.data_ptr()),
            nq3, nkv3, hd3, 0, cap3 + 1, cap3, True, 0.0, 0.0, st,
        ))
        tq3_ov = torch.full((nq3 * hd3,), 1e37, dtype=torch.float32, device=dev)
        trb3_ov = torch.full((nq3 * 1,), 3e38, dtype=torch.float32, device=dev)
        c_a3_lov = _expect_error("GQA_V5_CUDA_ERR_-18", lambda: engine.cuda_nvfp4_gqa_v5_decode_devptr(
            int(tq3_ov.data_ptr()), int(tkq3.data_ptr()), int(tksc3.data_ptr()), 0, 0, 0, 0, int(trb3_ov.data_ptr()), int(to3.data_ptr()),
            nq3, nkv3, hd3, 0, 1, cap3, True, 1e10, 0.0, st,
        ))
        # Simultaneous q=NaN (-18) AND ksc=255 (-17) MUST deterministically return -18 (atomicOr bitmask priority!)
        tq3_nan = tq3.clone()
        tq3_nan[0] = float("nan")
        c_a3_prio = _expect_error("GQA_V5_CUDA_ERR_-18", lambda: engine.cuda_nvfp4_gqa_v5_decode_devptr(
            int(tq3_nan.data_ptr()), int(tkq3.data_ptr()), int(tksc_bad.data_ptr()), 0, 0, 0, 0, 0, int(to3.data_ptr()),
            nq3, nkv3, hd3, 0, cap3, 0, True, 0.0, 0.0, st,
        ))

        # A4: D4/4D4*+H64 (1.5625 bpw) & D4_SHIFT256_H128 (2.0625 bpw) CUDA parity + 0x7F/0xFF NaN rejection
        B4, M4, K4 = 2, 16, 256
        w4 = [rng.uniform(-0.35, 0.35) for _ in range(M4 * K4)]
        x4 = [rng.uniform(-0.4, 0.4) for _ in range(B4 * K4)]
        p4s = engine.d4_4d4star_pack_cpu(w4, M4 * (K4 // 128))
        p4h = engine.d4_shift256_h128_pack_cpu(w4, M4 * (K4 // 128))
        tp4s = torch.tensor(list(p4s), dtype=torch.uint8, device=dev)
        tp4h = torch.tensor(list(p4h), dtype=torch.uint8, device=dev)
        tx4 = torch.tensor(x4, dtype=torch.float32, device=dev)
        txr4 = torch.empty((B4 * K4,), dtype=torch.float32, device=dev)
        ty4 = torch.empty((B4 * M4,), dtype=torch.float32, device=dev)

        engine.cuda_linear_d4_4d4star_h64_devptr(int(tp4s.data_ptr()), int(tx4.data_ptr()), int(txr4.data_ptr()), int(ty4.data_ptr()), B4, M4, K4, st)
        ref_4s = list(engine.gemv_d4_4d4star_h64_cpu(p4s, x4[:K4], M4, K4)) + list(engine.gemv_d4_4d4star_h64_cpu(p4s, x4[K4:], M4, K4))
        e_4s = _max_abs_err(ref_4s, ty4.cpu().tolist())

        engine.cuda_linear_d4_shift256_h128_devptr(int(tp4h.data_ptr()), int(tx4.data_ptr()), int(txr4.data_ptr()), int(ty4.data_ptr()), B4, M4, K4, st)
        ref_4h = list(engine.gemv_d4_shift256_h128_cpu(p4h, x4[:K4], M4, K4)) + list(engine.gemv_d4_shift256_h128_cpu(p4h, x4[K4:], M4, K4))
        e_4h = _max_abs_err(ref_4h, ty4.cpu().tolist())
        require(max(e_4s, e_4h) <= 1e-4, "CUDA_A4_PARITY", f"d4star={e_4s}, d4h128={e_4h}")

        tp4s_bad = tp4s.clone()
        tp4s_bad[0] = 0x7F
        c_a4s_nan = _expect_error("D4STAR_LIN_CUDA_ERR_-17", lambda: engine.cuda_linear_d4_4d4star_h64_devptr(
            int(tp4s_bad.data_ptr()), int(tx4.data_ptr()), int(txr4.data_ptr()), int(ty4.data_ptr()), B4, M4, K4, st,
        ))
        tp4h_bad = tp4h.clone()
        tp4h_bad[0] = 0xFF
        c_a4h_nan = _expect_error("D4H128_LIN_CUDA_ERR_-17", lambda: engine.cuda_linear_d4_shift256_h128_devptr(
            int(tp4h_bad.data_ptr()), int(tx4.data_ptr()), int(txr4.data_ptr()), int(ty4.data_ptr()), B4, M4, K4, st,
        ))

        return {
            "cuda_a1_geglu_err": round(e_geglu, 8),
            "cuda_a1_relu2_err": round(e_relu2, 8),
            "cuda_a1_clamped_swiglu_err": round(e_csw, 8),
            "cuda_a1_softcap_err": round(e_scap, 8),
            "cuda_a2_mamba2_64step_err": round(e_m2, 8),
            "cuda_a3_swa_kbias_sink_err": round(e_a3_swa, 8),
            "cuda_a3_k_eq_v_err": round(e_a3_kev, 8),
            "cuda_a4_d4_4d4star_err": round(e_4s, 8),
            "cuda_a4_d4_shift256_h128_err": round(e_4h, 8),
            "cuda_fail_closed_codes": {
                "a1_nan": c_a1_nan, "a2_unstable": c_a2_unst,
                "a2_atomic_nan": c_a2_atomic_nan, "a2_priority_nan_over_decay": c_a2_prio, "a2_overflow": c_a2_ov,
                "a3_nan_scale": c_a3_nan, "a3_ring_overflow": c_a3_ring, "a3_logit_overflow": c_a3_lov, "a3_priority_nan_over_scale": c_a3_prio,
                "a4_d4star_nan_scale": c_a4s_nan, "a4_d4h128_nan_scale": c_a4h_nan,
            },
        }

    res = _run()
    gc.collect()
    torch.cuda.empty_cache()
    post_alloc = int(torch.cuda.memory_allocated(0))
    require(post_alloc == 0, "CUDA_V5_VRAM_LEAK", f"post_alloc={post_alloc} != 0")
    res["post_teardown_vram_bytes"] = post_alloc
    return res


def main() -> int:
    check_cuda = "--cuda-parity" in sys.argv[1:]
    engine = NativeEngine()
    summary: dict[str, Any] = {
        "schema": "sili_vertical.cpu_selftest.v3",
        "cpu_features_mask": engine.cpu_features(),
        "kernel_parity": test_c11_kernel_parity(engine),
        "center2_somatic_ic": test_center2_somatic_orthtriad_and_ic(engine),
        "synthetic_three_pass": test_synthetic_three_pass_classifier(),
        "negative_controls": test_negative_controls(engine),
        "v5_adapters_and_packer": test_v5_adapters_and_packer_cpu(engine),
    }
    has_torch = False
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        summary["e2e_slqw4_parity"] = test_e2e_slqw4_native_parity(engine, check_cuda=check_cuda)
        # Vectorized PyTorch packer bit-exact parity vs scalar oracle across all 5 codecs
        # including FP32 E8_H64, -0.0 / -1e-10 MXFP8_G32, and uniform 1e-12 D4 boundary quads!
        import torch as _t_vec
        from sili_vertical.v5_hf_packer import _quantize_tensor_bytes as _q_scalar
        _g_vec = _t_vec.Generator(device="cpu").manual_seed(20261205)
        _w_vec = _t_vec.randn((4, 256), generator=_g_vec, dtype=_t_vec.float32) * 0.25
        _w_list = _w_vec.reshape(-1).tolist()
        _vec_parity: dict[str, bool] = {}
        for _cn in ("D4_SHIFT256_H64", "D4_4D4STAR_H64", "D4_SHIFT256_H128", "E8_H64", "MXFP8_G32"):
            _cid_v, _bv = pack_tensor_vectorized_torch(_w_vec, _cn, device="cpu")
            _cid_s, _bs = _q_scalar(_w_list, _cn)
            require(_cid_v == _cid_s and _bv == _bs, "CHK_VEC_PACKER_PARITY", f"{_cn} bit mismatch")
            _vec_parity[_cn] = True
        # edge cases: -0.0 / -1e-10 on MXFP8_G32 and uniform 1e-12 on all 3 D4 codecs (0 byte diffs!)
        _w_mxfp_edge = _t_vec.tensor([-0.0, -1e-10, 0.0, 1e-10] * 16, dtype=_t_vec.float32).reshape(2, 32)
        _, _bv_me = pack_tensor_vectorized_torch(_w_mxfp_edge, "MXFP8_G32", device="cpu")
        _, _bs_me = _q_scalar(_w_mxfp_edge.reshape(-1).tolist(), "MXFP8_G32")
        require(_bv_me == _bs_me, "CHK_MXFP8_NEGZERO_PARITY", "MXFP8_G32 -0.0/-1e-10 bit mismatch")
        _w_d4_tiny = _t_vec.full((2, 128), 1e-12, dtype=_t_vec.float32)
        _w_d4_tiny_l = _w_d4_tiny.reshape(-1).tolist()
        for _cn_d4 in ("D4_SHIFT256_H64", "D4_4D4STAR_H64", "D4_SHIFT256_H128"):
            _, _bv_t = pack_tensor_vectorized_torch(_w_d4_tiny, _cn_d4, device="cpu")
            _, _bs_t = _q_scalar(_w_d4_tiny_l, _cn_d4)
            require(_bv_t == _bs_t, "CHK_D4_TINY_PARITY", f"{_cn_d4} 1e-12 bit mismatch")
        _vec_parity["mxfp8_negzero_and_d4_tiny_zero_diffs"] = True
        # Torch vectorized dequant + full-shape >256x256 LoRA check (320x320, NO 256x256 cap!)
        with tempfile.TemporaryDirectory(prefix="sili_v5_torch_s2_") as _td_t_s:
            _td_t = Path(_td_t_s)
            _m_src_t = _td_t / "src_320"
            _m_src_t.mkdir()
            (_m_src_t / "config.json").write_text(json.dumps({
                "model_type": "gemma4",
                "text_config": {"bos_token_id": 2, "eos_token_id": 1, "num_hidden_layers": 40, "hidden_size": 320, "vocab_size": 64},
            }), encoding="utf-8")
            _vocab_t = [
                "<unk>", "the", "a", "an", "in", "on", "of", "to", "and", "by", "is", "as", "with", "for", "that", "while",
                "lattice", "d4", "vector", "grid", "sum", "even", "shift", "dual", "zero", "rotation", "transformer", "inference",
                "memory", "matrix", "bandwidth", "decode", "latency", "quantization", "weight", "residual", "output", "logits",
                "teacher", "context", "attention", "state", "ring", "layers", "global", "key", "bias", "query", "cache", "experts",
                "token", "sparse", "device", "host", "formal", "verification", "invariant", "overflow", "finite", "error", "code",
                "embedding", "tables", "perplexity",
            ]
            (_m_src_t / "tokenizer.json").write_text(json.dumps({
                "version": "1.0", "truncation": None, "padding": None,
                "added_tokens": [{"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}],
                "normalizer": {"type": "Lowercase"}, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
                "model": {"type": "WordLevel", "vocab": {w: i for i, w in enumerate(_vocab_t)}, "unk_token": "<unk>"},
            }), encoding="utf-8")
            _g_t = _t_vec.Generator(device="cpu").manual_seed(777)
            _t_emb = (_t_vec.randn((64, 320), generator=_g_t, dtype=_t_vec.float32) * 0.2).contiguous()
            _t_oproj = (_t_vec.randn((320, 320), generator=_g_t, dtype=_t_vec.float32) * 0.12).contiguous()
            _t_lmh = (_t_vec.randn((64, 320), generator=_g_t, dtype=_t_vec.float32) * 0.2).contiguous()
            _t_nrm = _t_vec.ones((320,), dtype=_t_vec.float32)
            _entries_t = [
                ("model.embed_tokens.weight", _t_emb),
                ("model.layers.0.self_attn.o_proj.weight", _t_oproj),
                ("lm_head.weight", _t_lmh),
                ("model.norm.weight", _t_nrm),
            ]
            _hdr_t: dict[str, Any] = {}
            _body_t = bytearray()
            for _nm_t, _ten_t in _entries_t:
                _s0_t = len(_body_t)
                _body_t.extend(_ten_t.numpy().tobytes())
                _hdr_t[_nm_t] = {"dtype": "F32", "shape": list(_ten_t.shape), "data_offsets": [_s0_t, len(_body_t)]}
            _hb_t = canonical_json_bytes(_hdr_t)
            (_m_src_t / "model.safetensors").write_bytes(struct.pack("<Q", len(_hb_t)) + _hb_t + bytes(_body_t))
            _out_t = _td_t / "out_320"
            run_live_pack(
                slug="siliqwen4_v2_b2pro", model_dir=_m_src_t, out_dir=_out_t, namespace="example-org",
                confirm_paid_run=True, prefer_torch=True, device="cpu", env={"HF_JOB_ID": "torch-s1-320"},
            )
            # Verify vectorized Torch dequant matches scalar dequant across archive entries
            _sv_t = verify_slqw_file_streaming(_out_t / "siliqwen4_v2_b2pro.slqw")
            _fd_t = os.open(str(_out_t / "siliqwen4_v2_b2pro.slqw"), os.O_RDONLY)
            try:
                for _ent_t in _sv_t["manifest"]["tensors"]:
                    _, _dq_py = _dequant_slqw_entry_from_fd(_fd_t, int(_sv_t["header"]["payload_offset"]), _ent_t)
                    _, _dq_th = _dequant_slqw_entry_torch_from_fd(_fd_t, int(_sv_t["header"]["payload_offset"]), _ent_t, device="cpu")
                    _mx_dq = max(abs(a - b) for a, b in zip(_dq_py, _dq_th.reshape(-1).tolist()))
                    require(_mx_dq <= 1e-5, "CHK_TORCH_DEQUANT_PARITY", f"{_ent_t['name']} err={_mx_dq}")
            finally:
                os.close(_fd_t)
            _s2_t = run_live_stage2_verify(
                slug="siliqwen4_v2_b2pro", model_dir=_m_src_t, out_dir=_out_t, namespace="example-org",
                confirm_paid_run=True, prefer_torch=True, device="cpu",
                env={"HF_JOB_ID": "torch-s2-320", "HF_JOB_FLAVOR": "cpu-basic"},
            )
            require(
                _s2_t["status"] == "PASS"
                and _s2_t["stage2_mode"] == "cpu_verify_sqnr_promote"
                and _s2_t["real_causal_lm_nll_ppl_status"] == "NOT_RUN_IN_STAGE2"
                and _s2_t["lora_k1_recovery_status"] == "NOT_RUN_IN_STAGE2"
                and _s2_t["zeroshot_dequant_sqnr"]["status"] == "VERIFIED"
                and _s2_t["zeroshot_dequant_sqnr"]["backend"] == "torch_cpu"
                and _s2_t["sqnr_gate"]["status"] == "PASS"
                and _s2_t["zeroshot_dequant_sqnr"]["min_sqnr_db"] >= 10.0
                and not (_out_t / "lora_k1_recovery.safetensors").exists(),
                "CHK_TORCH_320_STAGE2_SQNR",
                str(_s2_t),
            )
            # Torch cross-shard 2-shard parity & golden NVFP4 parity!
            _t_cs1 = _td_t / "t_cs1"
            _t_cs2 = _td_t / "t_cs2"
            _t_cs1.mkdir()
            _t_cs2.mkdir()
            (_t_cs1 / "config.json").write_bytes((_m_src_t / "config.json").read_bytes())
            (_t_cs2 / "config.json").write_bytes((_m_src_t / "config.json").read_bytes())
            _b_f8_t = bytes([0x38 + (i % 8) for i in range(256)])
            _b_sc_t = struct.pack("<4f", 0.25, 0.5, 1.0, 2.0)
            def _wr_st_t(pth: Path, ents: list[tuple[str, str, list[int], bytes]]) -> None:
                md: dict[str, Any] = {}
                bb = bytearray()
                for n_, d_, s_, r_ in ents:
                    o_ = len(bb)
                    bb.extend(r_)
                    md[n_] = {"dtype": d_, "shape": s_, "data_offsets": [o_, len(bb)]}
                h_ = canonical_json_bytes(md)
                pth.write_bytes(struct.pack("<Q", len(h_)) + h_ + bytes(bb))
            _wr_st_t(_t_cs1 / "model-00001-of-00001.safetensors", [
                ("model.layers.0.q_proj.weight", "F8_E4M3", [4, 64], _b_f8_t),
                ("model.layers.0.q_proj.weight_scale_inv", "F32", [2, 2], _b_sc_t),
            ])
            _wr_st_t(_t_cs2 / "model-00001-of-00002.safetensors", [("model.layers.0.q_proj.weight", "F8_E4M3", [4, 64], _b_f8_t)])
            _wr_st_t(_t_cs2 / "model-00002-of-00002.safetensors", [("model.layers.0.q_proj.weight_scale_inv", "F32", [2, 2], _b_sc_t)])
            (_t_cs2 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                "model.layers.0.q_proj.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.q_proj.weight_scale_inv": "model-00002-of-00002.safetensors",
            }}), encoding="utf-8")
            _r_t1 = run_live_pack(slug="siligemma4_26b_a4b_v2", model_dir=_t_cs1, out_dir=_td_t / "t_out1",
                                  confirm_paid_run=True, prefer_torch=True, device="cpu", env={"HF_JOB_ID": "t-cs1"})
            _r_t2 = run_live_pack(slug="siligemma4_26b_a4b_v2", model_dir=_t_cs2, out_dir=_td_t / "t_out2",
                                  confirm_paid_run=True, prefer_torch=True, device="cpu", env={"HF_JOB_ID": "t-cs2"})
            require(
                _r_t1["payload_sha256"] == _r_t2["payload_sha256"] and _r_t2["cross_shard_scales_resolved"] == 1,
                "CHK_TORCH_CROSS_SHARD_PARITY",
                f"t1={_r_t1['payload_sha256']} vs t2={_r_t2['payload_sha256']}, cs={_r_t2['cross_shard_scales_resolved']}",
            )
            _vec_parity["torch_stage2_sqnr_and_cross_shard_ok"] = True
            # Torch path: >4M MXFP8_G32 multi-shard strided slice catches corrupt AND passes clean!
            _t4m_up = _td_t / "s2_4m_up"
            _t4m_up.mkdir()
            (_t4m_up / "config.json").write_bytes((_m_src_t / "config.json").read_bytes())
            (_t4m_up / "tokenizer.json").write_bytes((_m_src_t / "tokenizer.json").read_bytes())
            _t4m_row = (_t_vec.randn((1, 256), generator=_g_t, dtype=_t_vec.float32) * 0.25).to(_t_vec.float16)
            _t4m_row_b = _t4m_row.numpy().tobytes()
            _t4m_emb_rows = 16000
            _t4m_sa_ents = [("model.layers.0.self_attn.o_proj.weight", _t_oproj), ("model.norm.weight", _t_nrm)]
            _t4m_sa_hdr: dict[str, Any] = {}
            _t4m_sa_body = bytearray()
            for _nm_a, _ten_a in _t4m_sa_ents:
                _s0_a = len(_t4m_sa_body)
                _t4m_sa_body.extend(_ten_a.numpy().tobytes())
                _t4m_sa_hdr[_nm_a] = {"dtype": "F32", "shape": list(_ten_a.shape), "data_offsets": [_s0_a, len(_t4m_sa_body)]}
            _t4m_sa_hb = canonical_json_bytes(_t4m_sa_hdr)
            (_t4m_up / "model-00001-of-00002.safetensors").write_bytes(struct.pack("<Q", len(_t4m_sa_hb)) + _t4m_sa_hb + bytes(_t4m_sa_body))
            _t4m_sb_raw = _t4m_row_b * _t4m_emb_rows
            _t4m_sb_hb = canonical_json_bytes({"model.embed_tokens.weight": {"dtype": "F16", "shape": [_t4m_emb_rows, 256], "data_offsets": [0, len(_t4m_sb_raw)]}})
            (_t4m_up / "model-00002-of-00002.safetensors").write_bytes(struct.pack("<Q", len(_t4m_sb_hb)) + _t4m_sb_hb + _t4m_sb_raw)
            (_t4m_up / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
                "model.norm.weight": "model-00001-of-00002.safetensors",
                "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
            }}), encoding="utf-8")
            _, _t4m_e8_b = pack_tensor_vectorized_torch(_t_oproj, "E8_H64", device="cpu")
            _, _t4m_mx_ok_row = pack_tensor_vectorized_torch(_t4m_row.to(_t_vec.float32), "MXFP8_G32", device="cpu")
            _, _t4m_mx_bad_row = pack_tensor_vectorized_torch(-_t4m_row.to(_t_vec.float32), "MXFP8_G32", device="cpu")
            _t4m_q4sp = PHASE1_FAMILIES[0]
            _t4m_rout = build_v5_routing_fields(_t4m_q4sp)
            _t4m_arch = {"num_layers": 40, "hidden_size": 320, "vocab_size": 16000, "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512, "bos_token_id": 2, "eos_token_id": 1}
            for _tag_t, _is_bad_t in (("bad", True), ("ok", False)):
                _t4m_out = _td_t / f"s2_4m_{_tag_t}"
                _t4m_out.mkdir()
                _pay_t = bytearray()
                _tm_t: list[dict[str, Any]] = []
                for _tn_t, _tc_t, _ts_t, _tb_t in (
                    ("model.layers.0.self_attn.o_proj.weight", CODEC_E8_H64, [320, 320], _t4m_e8_b),
                    ("model.norm.weight", CODEC_FP32_RAW, [320], _t_nrm.numpy().tobytes()),
                    ("model.embed_tokens.weight", CODEC_MXFP8_G32, [_t4m_emb_rows, 256], (_t4m_mx_bad_row if _is_bad_t else _t4m_mx_ok_row) * _t4m_emb_rows),
                ):
                    _pd_t = (-len(_pay_t)) & 63
                    if _pd_t:
                        _pay_t.extend(b"\x00" * _pd_t)
                    _tm_t.append({"name": _tn_t, "offset": len(_pay_t), "nbytes": len(_tb_t), "codec_id": _tc_t, "shape": _ts_t})
                    _pay_t.extend(_tb_t)
                _ap_t = _t4m_out / "siliqwen4_v2_b2pro.slqw"
                write_slqw5_archive_py(_ap_t, bytes(_pay_t), _tm_t, arch=_t4m_arch, **_t4m_rout)
                (_t4m_out / "config.json").write_bytes((_t4m_up / "config.json").read_bytes())
                (_t4m_out / "NOTICE_UPSTREAM_LICENSE.txt").write_text("Apache-2.0\n", encoding="utf-8")
                (_t4m_out / "README.md").write_text("# Pending\n", encoding="utf-8")
                (_t4m_out / "verification_receipt.json").write_text(json.dumps({
                    "slug": _t4m_q4sp.slug, "base_model": _t4m_q4sp.repo_id, "base_model_sha": _t4m_q4sp.pinned_sha,
                    "archive_sha256": hashlib.sha256(_ap_t.read_bytes()).hexdigest(),
                }, sort_keys=True), encoding="utf-8")
                _sl_t = [f"{hashlib.sha256((_t4m_out / fn).read_bytes()).hexdigest()}  {fn}\n" for fn in sorted(p.name for p in _t4m_out.iterdir() if p.is_file() and p.name != "SHA256SUMS")]
                (_t4m_out / "SHA256SUMS").write_text("".join(_sl_t), encoding="utf-8")
                if _is_bad_t:
                    _caught_t4m = False
                    try:
                        run_live_stage2_verify(
                            slug="siliqwen4_v2_b2pro", model_dir=_t4m_up, out_dir=_t4m_out, namespace="example-org",
                            confirm_paid_run=True, prefer_torch=True, device="cpu",
                            env={"HF_JOB_ID": "t4m-bad", "HF_JOB_FLAVOR": "cpu-basic"},
                        )
                    except SiliVerticalError as _ex_t:
                        require(_ex_t.code == "STAGE2_SQNR_BELOW_THRESHOLD", "TORCH_4M_BAD_CODE", _ex_t.code)
                        _caught_t4m = True
                    require(_caught_t4m, "TORCH_4M_BAD_MISSED", "torch path missed >4M corrupt MXFP8_G32")
                else:
                    _ok_t = run_live_stage2_verify(
                        slug="siliqwen4_v2_b2pro", model_dir=_t4m_up, out_dir=_t4m_out, namespace="example-org",
                        confirm_paid_run=True, prefer_torch=True, device="cpu",
                        env={"HF_JOB_ID": "t4m-ok", "HF_JOB_FLAVOR": "cpu-basic"},
                    )
                    require(
                        _ok_t["status"] == "PASS"
                        and _ok_t["zeroshot_dequant_sqnr"]["backend"] == "torch_cpu"
                        and _ok_t["sqnr_gate"]["codecs_covered"] == ["E8_H64", "FP32_RAW", "MXFP8_G32"],
                        "TORCH_4M_OK_FAIL",
                        str(_ok_t),
                    )
            _vec_parity["torch_4m_multishard_ok"] = True
        summary["vectorized_packer_bit_exact_parity"] = _vec_parity
        if check_cuda:
            summary["cuda_kernel_regressions"] = test_cuda_kernel_regressions(engine)
            summary["cuda_v5_adapters_parity"] = test_cuda_v5_adapters_parity(engine)
    else:
        require(not check_cuda, "CUDA_PARITY_NO_TORCH", "--cuda-parity requires torch")
        summary["e2e_slqw4_parity"] = {"skipped": "torch_not_installed"}
    raw = canonical_json_bytes(summary)
    digest = hashlib.sha256(raw).hexdigest()
    print(json.dumps({"sha256": digest, "summary": summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
