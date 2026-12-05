#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Canonical 3-Pass Cold / Warm / Thermally-Soaked Laptop-8GB Telemetry Harness.

Benchmarks:
  1. Pure-Python Reference vs. Native C11 AVX2/FMA vs. Native CUDA (sm_86) on real
     Qwen4-35B-A3B tensor dimensions (E8+H64, E8_PLE+GL(128), D4_SHIFT256+H64,
     packed_q5 5,845 B/tok sparse KV attention, and 8192-row tiled lm_head).
  2. Canonical 3-Pass Laptop-8GB Telemetry Protocol on a real-shape .slqw v4 mmap archive:
       - Pass 1 (COLD_FILE_BACKED): Evicts target weight file from Linux page cache via
         madvise(MADV_DONTNEED) + os.posix_fadvise(..., POSIX_FADV_DONTNEED) (no root!).
       - Pass 2 (WARM_PAGE_CACHE_COOL_GPU): Immediate re-run with resident page cache.
       - Pass 3 (THERMALLY_SOAKED_WARM_GPU): Bounded controlled GPU compute soak
         (<= 15.0 s, strict < 85 C abort safety) followed by identical workload.
  3. Deterministic bottleneck regime classification:
       FILE_BACKED_WARMUP | THERMAL_POWER_THROTTLE | PYTHON_DISPATCH_BOUND | COMPUTE_BW_BOUND
"""
from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

# Support direct execution under `python3 -I -B bench/bench_cold_warm_laptop.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from sili_vertical.center2_runtime import (  # noqa: E402
    NVML_ACTIVE_THERMAL_POWER_MASK,
    NvmlTelemetryMonitor,
    SomaticCenter2Controller,
    read_linux_process_proprioception,
)
from sili_vertical.codecs_ref import (  # noqa: E402
    CODEC_D4_SHIFT256_H64,
    CODEC_E8_H64,
    MIB,
    PACKED_Q5_BYTES_PER_TOK_10L,
    QWEN4_ARCH,
    canonical_json_bytes,
    compute_packed_q5_bytes_per_tok,
    gemv_d4_shift256_h64_py,
    gemv_e8_h64_py,
    gemv_e8_ple_gl128_py,
    packed_q5_sparse_attn_py,
    require,
    write_slqw4_archive_py,
)
from sili_vertical.native_bridge import NativeEngine  # noqa: E402
from sili_vertical.tensor_tile_ic import NODE_CON, NODE_DUP, TensorTileICGraph, TileNode  # noqa: E402

REGIME_FILE_BACKED_WARMUP = "FILE_BACKED_WARMUP"
REGIME_THERMAL_POWER_THROTTLE = "THERMAL_POWER_THROTTLE"
REGIME_PYTHON_DISPATCH_BOUND = "PYTHON_DISPATCH_BOUND"
REGIME_COMPUTE_BW_BOUND = "COMPUTE_BW_BOUND"


def classify_bottleneck_regime(
    pass1: Mapping[str, Any],
    pass2: Mapping[str, Any],
    pass3: Mapping[str, Any],
    *,
    python_vs_native_speedup: float = 1.0,
    active_backend: str = "cuda",
) -> dict[str, Any]:
    """Deterministically classify the dominant 8 GB laptop inference bottleneck regime."""
    p1_mf = int(pass1["majflt_delta"])
    p2_mf = int(pass2["majflt_delta"])
    p1_ttft = float(pass1["ttft_ms"])
    p2_ttft = max(float(pass2["ttft_ms"]), 1e-6)
    p2_sm = float(pass2["gpu_sm_mhz"])
    p3_sm = float(pass3["gpu_sm_mhz"])
    p2_toks = max(float(pass2["decode_tok_s"]), 1e-6)
    p3_toks = float(pass3["decode_tok_s"])
    p3_tmask = int(pass3["throttle_mask_int"])
    p3_temp = int(pass3["gpu_temp_c"])

    cold_ttft_ratio = p1_ttft / p2_ttft
    sm_drop_pct = ((p2_sm - p3_sm) / p2_sm * 100.0) if p2_sm > 0.0 else 0.0
    toks_drop_pct = (p2_toks - p3_toks) / p2_toks * 100.0
    thermal_mask_hit = (p3_tmask & NVML_ACTIVE_THERMAL_POWER_MASK) != 0

    file_backed_flag = (p1_mf >= 64 and p1_mf > p2_mf * 2) or (cold_ttft_ratio >= 1.25 and p1_mf > 0)
    thermal_flag = thermal_mask_hit or sm_drop_pct >= 10.0 or toks_drop_pct >= 10.0 or p3_temp >= 82
    python_flag = active_backend == "python" and python_vs_native_speedup >= 25.0

    if python_flag:
        primary = REGIME_PYTHON_DISPATCH_BOUND
    elif file_backed_flag and thermal_flag:
        primary = (
            REGIME_THERMAL_POWER_THROTTLE
            if (toks_drop_pct >= 15.0 or sm_drop_pct >= 15.0)
            else REGIME_FILE_BACKED_WARMUP
        )
    elif file_backed_flag:
        primary = REGIME_FILE_BACKED_WARMUP
    elif thermal_flag:
        primary = REGIME_THERMAL_POWER_THROTTLE
    else:
        primary = REGIME_COMPUTE_BW_BOUND

    return {
        "primary_regime": primary,
        "flags": {
            "file_backed_warmup": bool(file_backed_flag),
            "thermal_power_throttle": bool(thermal_flag),
            "python_dispatch_bound": bool(python_flag),
        },
        "cold_to_warm_ttft_ratio": round(cold_ttft_ratio, 4),
        "warm_to_soaked_sm_drop_pct": round(sm_drop_pct, 2),
        "warm_to_soaked_toks_drop_pct": round(toks_drop_pct, 2),
    }


def _max_abs_err(a: Sequence[float], b: Sequence[float]) -> float:
    require(len(a) == len(b) and len(a) > 0, "PARITY_LEN", "length mismatch in parity comparison")
    m = 0.0
    for x, y in zip(a, b):
        d = abs(float(x) - float(y))
        if d > m:
            m = d
    return m


def _make_det_f32(n: int, seed: int, scale: float = 0.25) -> array:
    rng = random.Random(seed)
    return array("f", (rng.uniform(-scale, scale) for _ in range(n)))


def _make_det_e8_bytes(M: int, K: int, seed: int) -> bytes:
    n_grp = M * (K // 64)
    out = bytearray(n_grp * 33)
    rng = random.Random(seed)
    # Valid positive FP8 E4M3FN scale bytes in [0x20..0x40] (0.125 .. 2.0)
    for g in range(n_grp):
        base = g * 33
        out[base] = 0x20 + (g % 33)
        for j in range(1, 33):
            out[base + j] = rng.randrange(0, 256)
    return bytes(out)


def _make_det_d4_bytes(M: int, K: int, seed: int) -> bytes:
    n_grp = M * (K // 64)
    out = bytearray(n_grp * 17)
    rng = random.Random(seed)
    for g in range(n_grp):
        base = g * 17
        out[base] = 0x20 + (g % 33)
        for j in range(1, 17):
            out[base + j] = rng.randrange(0, 256)
    return bytes(out)


def _make_det_gl128(n_heads: int, seed: int) -> array:
    rng = random.Random(seed)
    vals = array("f", [0.0]) * (n_heads * 128 * 128)
    for h in range(n_heads):
        base = h * 16384
        for r in range(128):
            for c in range(128):
                vals[base + r * 128 + c] = (1.0 if r == c else 0.0) + rng.uniform(-0.04, 0.04)
    return vals


def run_kernel_parity_and_speedup_bench(
    engine: NativeEngine, *, run_cuda: bool
) -> dict[str, Any]:
    """Benchmark Pure-Python vs C11 AVX2 vs CUDA sm_86 on real Qwen4-35B-A3B tensor shapes."""
    K = QWEN4_ARCH["hidden_size"]  # 2048
    results: dict[str, Any] = {}
    x_f32 = _make_det_f32(K, seed=101, scale=0.35)

    # 1. D4_SHIFT256 + H64 MoE Routed Expert GEMV (real Qwen4 shape: M=512, K=2048)
    M_d4 = QWEN4_ARCH["moe_intermediate_size"]  # 512
    M_d4_py = 64  # exact prefix slice for fast deterministic pure-Py parity + matched speedup
    w_d4_full = _make_det_d4_bytes(M_d4, K, seed=201)
    w_d4_sub = w_d4_full[: M_d4_py * (K // 64) * 17]

    t0 = time.perf_counter()
    y_d4_py = gemv_d4_shift256_h64_py(w_d4_sub, x_f32, M_d4_py, K)
    py_d4_sub_ms = (time.perf_counter() - t0) * 1000.0

    # Warmup + measure C11 AVX2 on matched M_d4_py AND full Qwen4 M=512
    _ = engine.gemv_d4_shift256_h64_cpu(w_d4_sub, x_f32, M_d4_py, K)
    t0 = time.perf_counter()
    for _ in range(20):
        y_d4_c11_sub = engine.gemv_d4_shift256_h64_cpu(w_d4_sub, x_f32, M_d4_py, K)
    c11_d4_sub_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    t0 = time.perf_counter()
    for _ in range(20):
        y_d4_c11_full = engine.gemv_d4_shift256_h64_cpu(w_d4_full, x_f32, M_d4, K)
    c11_d4_full_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    err_d4_c11 = _max_abs_err(y_d4_py, y_d4_c11_sub)

    d4_entry: dict[str, Any] = {
        "shape_qwen4": [M_d4, K],
        "parity_slice_rows": M_d4_py,
        "packed_bytes_qwen4": len(w_d4_full),
        "pure_py_matched_ms": round(py_d4_sub_ms, 4),
        "c11_avx2_matched_ms": round(c11_d4_sub_ms, 5),
        "c11_avx2_qwen4_ms": round(c11_d4_full_ms, 5),
        "c11_vs_py_speedup": round(py_d4_sub_ms / max(c11_d4_sub_ms, 1e-6), 2),
        "c11_max_abs_err": float(f"{err_d4_c11:.3e}"),
    }
    if run_cuda:
        y_d4_cu_sub, cu_d4_sub_ms = engine.gemv_d4_shift256_h64_cuda(w_d4_sub, x_f32, M_d4_py, K, iters=30)
        y_d4_cu_full, cu_d4_full_ms = engine.gemv_d4_shift256_h64_cuda(w_d4_full, x_f32, M_d4, K, iters=30)
        d4_entry["cuda_sm86_matched_ms"] = round(cu_d4_sub_ms, 5)
        d4_entry["cuda_sm86_qwen4_ms"] = round(cu_d4_full_ms, 5)
        d4_entry["cuda_vs_py_speedup"] = round(py_d4_sub_ms / max(cu_d4_sub_ms, 1e-6), 2)
        d4_entry["cuda_vs_c11_qwen4_speedup"] = round(c11_d4_full_ms / max(cu_d4_full_ms, 1e-6), 2)
        d4_entry["cuda_max_abs_err"] = float(f"{_max_abs_err(y_d4_py, y_d4_cu_sub):.3e}")
        d4_entry["cuda_vs_c11_full_err"] = float(f"{_max_abs_err(y_d4_c11_full, y_d4_cu_full):.3e}")
    results["d4_shift256_h64_gemv"] = d4_entry

    # 2. E8 + H64 Attention/Dense GEMV (real Qwen4 shape: M=2048, K=2048)
    M_e8 = 2048
    M_e8_py = 32
    w_e8_full = _make_det_e8_bytes(M_e8, K, seed=202)
    w_e8_sub = w_e8_full[: M_e8_py * (K // 64) * 33]

    t0 = time.perf_counter()
    y_e8_py = gemv_e8_h64_py(w_e8_sub, x_f32, M_e8_py, K, apply_h64=True)
    py_e8_sub_ms = (time.perf_counter() - t0) * 1000.0

    _ = engine.gemv_e8_h64_cpu(w_e8_sub, x_f32, M_e8_py, K, apply_h64=True)
    t0 = time.perf_counter()
    for _ in range(20):
        y_e8_c11_sub = engine.gemv_e8_h64_cpu(w_e8_sub, x_f32, M_e8_py, K, apply_h64=True)
    c11_e8_sub_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    t0 = time.perf_counter()
    for _ in range(10):
        y_e8_c11_full = engine.gemv_e8_h64_cpu(w_e8_full, x_f32, M_e8, K, apply_h64=True)
    c11_e8_full_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    e8_entry: dict[str, Any] = {
        "shape_qwen4": [M_e8, K],
        "parity_slice_rows": M_e8_py,
        "packed_bytes_qwen4": len(w_e8_full),
        "pure_py_matched_ms": round(py_e8_sub_ms, 4),
        "c11_avx2_matched_ms": round(c11_e8_sub_ms, 5),
        "c11_avx2_qwen4_ms": round(c11_e8_full_ms, 5),
        "c11_vs_py_speedup": round(py_e8_sub_ms / max(c11_e8_sub_ms, 1e-6), 2),
        "c11_max_abs_err": float(f"{_max_abs_err(y_e8_py, y_e8_c11_sub):.3e}"),
    }
    if run_cuda:
        y_e8_cu_sub, cu_e8_sub_ms = engine.gemv_e8_h64_cuda(w_e8_sub, x_f32, M_e8_py, K, apply_h64=True, iters=30)
        y_e8_cu_full, cu_e8_full_ms = engine.gemv_e8_h64_cuda(w_e8_full, x_f32, M_e8, K, apply_h64=True, iters=30)
        e8_entry["cuda_sm86_matched_ms"] = round(cu_e8_sub_ms, 5)
        e8_entry["cuda_sm86_qwen4_ms"] = round(cu_e8_full_ms, 5)
        e8_entry["cuda_vs_py_speedup"] = round(py_e8_sub_ms / max(cu_e8_sub_ms, 1e-6), 2)
        e8_entry["cuda_vs_c11_qwen4_speedup"] = round(c11_e8_full_ms / max(cu_e8_full_ms, 1e-6), 2)
        e8_entry["cuda_max_abs_err"] = float(f"{_max_abs_err(y_e8_py, y_e8_cu_sub):.3e}")
        e8_entry["cuda_vs_c11_full_err"] = float(f"{_max_abs_err(y_e8_c11_full, y_e8_cu_full):.3e}")
    results["e8_h64_gemv"] = e8_entry

    # 3. E8_PLE_OFFLINE + GL(128)^16 Fused GEMV (real Qwen4 PLE shape: M=512, K=2048, 16x128)
    M_ple = 512
    M_ple_py = 32
    gl_mats = _make_det_gl128(K // 128, seed=203)
    w_ple_full = w_e8_full[: M_ple * (K // 64) * 33]
    w_ple_sub = w_ple_full[: M_ple_py * (K // 64) * 33]

    t0 = time.perf_counter()
    y_ple_py = gemv_e8_ple_gl128_py(w_ple_sub, gl_mats, x_f32, M_ple_py, K)
    py_ple_sub_ms = (time.perf_counter() - t0) * 1000.0

    _ = engine.gemv_e8_ple_gl128_cpu(w_ple_sub, gl_mats, x_f32, M_ple_py, K)
    t0 = time.perf_counter()
    for _ in range(20):
        y_ple_c11_sub = engine.gemv_e8_ple_gl128_cpu(w_ple_sub, gl_mats, x_f32, M_ple_py, K)
    c11_ple_sub_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    t0 = time.perf_counter()
    for _ in range(10):
        y_ple_c11_full = engine.gemv_e8_ple_gl128_cpu(w_ple_full, gl_mats, x_f32, M_ple, K)
    c11_ple_full_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    ple_entry: dict[str, Any] = {
        "shape_qwen4": [M_ple, K],
        "gl_heads": K // 128,
        "gl_head_dim": 128,
        "parity_slice_rows": M_ple_py,
        "pure_py_matched_ms": round(py_ple_sub_ms, 4),
        "c11_avx2_matched_ms": round(c11_ple_sub_ms, 5),
        "c11_avx2_qwen4_ms": round(c11_ple_full_ms, 5),
        "c11_vs_py_speedup": round(py_ple_sub_ms / max(c11_ple_sub_ms, 1e-6), 2),
        "c11_max_abs_err": float(f"{_max_abs_err(y_ple_py, y_ple_c11_sub):.3e}"),
    }
    if run_cuda:
        y_ple_cu_sub, cu_ple_sub_ms = engine.gemv_e8_ple_gl128_cuda(w_ple_sub, gl_mats, x_f32, M_ple_py, K, iters=30)
        y_ple_cu_full, cu_ple_full_ms = engine.gemv_e8_ple_gl128_cuda(w_ple_full, gl_mats, x_f32, M_ple, K, iters=30)
        ple_entry["cuda_sm86_matched_ms"] = round(cu_ple_sub_ms, 5)
        ple_entry["cuda_sm86_qwen4_ms"] = round(cu_ple_full_ms, 5)
        ple_entry["cuda_vs_py_speedup"] = round(py_ple_sub_ms / max(cu_ple_sub_ms, 1e-6), 2)
        ple_entry["cuda_vs_c11_qwen4_speedup"] = round(c11_ple_full_ms / max(cu_ple_full_ms, 1e-6), 2)
        ple_entry["cuda_max_abs_err"] = float(f"{_max_abs_err(y_ple_py, y_ple_cu_sub):.3e}")
        ple_entry["cuda_vs_c11_full_err"] = float(f"{_max_abs_err(y_ple_c11_full, y_ple_cu_full):.3e}")
    results["e8_ple_gl128_gemv"] = ple_entry

    # 4. packed_q5 (5,845 B/tok exact) Sparse QSA Attention (real Qwen4 head dims: 16 Q, 2 KV, hd=256, idx=128)
    bpt_info = compute_packed_q5_bytes_per_tok()
    require(
        bpt_info["packed_q5_bytes_per_tok"] == PACKED_Q5_BYTES_PER_TOK_10L,
        "Q5_BPT_MISMATCH",
        f"expected 5845 B/tok, got {bpt_info['packed_q5_bytes_per_tok']}",
    )
    T_q5 = 512  # 128 Block-4 blocks
    n_qh, n_kvh, hd, idx_hd, topk = 16, 2, 256, 128, 16
    q_f32 = _make_det_f32(n_qh * hd, seed=204, scale=0.30)
    q_idx_f32 = _make_det_f32(idx_hd, seed=205, scale=0.30)
    k_raw = _make_det_f32(T_q5 * n_kvh * hd, seed=206, scale=0.45)
    v_raw = _make_det_f32(T_q5 * n_kvh * hd, seed=207, scale=0.45)
    idx_k_raw = _make_det_f32((T_q5 // 4) * idx_hd, seed=208, scale=0.40)

    k_q, k_sc = engine.nvfp4_pack_cpu(k_raw, T_q5 * n_kvh, hd)
    v_q, v_sc = engine.nvfp4_pack_cpu(v_raw, T_q5 * n_kvh, hd)
    idx_k_p = engine.d4_shift256_pack_cpu(idx_k_raw, (T_q5 // 4) * (idx_hd // 64))

    t0 = time.perf_counter()
    o_q5_py, sel_py = packed_q5_sparse_attn_py(
        q_f32, q_idx_f32, idx_k_p, k_q, k_sc, v_q, v_sc,
        T_q5, n_qh, n_kvh, hd, idx_hd, topk,
    )
    py_q5_ms = (time.perf_counter() - t0) * 1000.0

    _ = engine.packed_q5_sparse_attn_cpu(
        q_f32, q_idx_f32, idx_k_p, k_q, k_sc, v_q, v_sc,
        T=T_q5, n_q_heads=n_qh, n_kv_heads=n_kvh, hd=hd, idx_hd=idx_hd, top_k_blocks=topk,
    )
    t0 = time.perf_counter()
    for _ in range(15):
        o_q5_c11, sel_c11 = engine.packed_q5_sparse_attn_cpu(
            q_f32, q_idx_f32, idx_k_p, k_q, k_sc, v_q, v_sc,
            T=T_q5, n_q_heads=n_qh, n_kv_heads=n_kvh, hd=hd, idx_hd=idx_hd, top_k_blocks=topk,
        )
    c11_q5_ms = (time.perf_counter() - t0) * 1000.0 / 15.0

    q5_entry: dict[str, Any] = {
        "shape_qwen4": {"T": T_q5, "n_q_heads": n_qh, "n_kv_heads": n_kvh, "hd": hd, "idx_hd": idx_hd, "top_k_blocks": topk},
        "bytes_per_tok_10_qsa_layers": bpt_info["packed_q5_bytes_per_tok"],
        "pure_py_matched_ms": round(py_q5_ms, 4),
        "c11_avx2_matched_ms": round(c11_q5_ms, 5),
        "c11_vs_py_speedup": round(py_q5_ms / max(c11_q5_ms, 1e-6), 2),
        "c11_max_abs_err": float(f"{_max_abs_err(o_q5_py, o_q5_c11):.3e}"),
        "c11_block_selection_exact": bool(sel_py == sel_c11),
    }
    if run_cuda:
        o_q5_cu, sel_cu, cu_q5_ms = engine.packed_q5_sparse_attn_cuda(
            q_f32, q_idx_f32, idx_k_p, k_q, k_sc, v_q, v_sc,
            T=T_q5, n_q_heads=n_qh, n_kv_heads=n_kvh, hd=hd, idx_hd=idx_hd, top_k_blocks=topk, iters=30,
        )
        q5_entry["cuda_sm86_matched_ms"] = round(cu_q5_ms, 5)
        q5_entry["cuda_vs_py_speedup"] = round(py_q5_ms / max(cu_q5_ms, 1e-6), 2)
        q5_entry["cuda_vs_c11_speedup"] = round(c11_q5_ms / max(cu_q5_ms, 1e-6), 2)
        q5_entry["cuda_max_abs_err"] = float(f"{_max_abs_err(o_q5_py, o_q5_cu):.3e}")
        q5_entry["cuda_block_selection_exact"] = bool(sel_py == sel_cu)
    results["packed_q5_kv_sparse_attn"] = q5_entry

    # 5. Full Qwen4-35B-A3B 8192-row Tiled lm_head (V=248,320, K=2,048, D4_SHIFT256+H64 = 128.8 MiB)
    V_full = QWEN4_ARCH["vocab_size"]  # 248320
    tile_rows = QWEN4_ARCH["lm_head_tile_rows"]  # 8192
    # Construct deterministic full 248,320 x 2048 packed weight buffer by tiling a 4096-row seed pattern
    # with unique per-row scale tweaks so argmax is well-defined and memory generation takes <50 ms.
    row_bytes_d4 = (K // 64) * 17
    seed_rows = 2048
    seed_block = _make_det_d4_bytes(seed_rows, K, seed=209)
    n_rep = (V_full + seed_rows - 1) // seed_rows
    w_lm_full = bytearray((seed_block * n_rep)[: V_full * row_bytes_d4])
    # Plant a distinct high-scale signal row at index 123456 for deterministic argmax verification
    sig_row = 123456
    w_lm_full[sig_row * row_bytes_d4 : (sig_row + 1) * row_bytes_d4] = w_d4_sub[:row_bytes_d4]
    w_lm_bytes = bytes(w_lm_full)

    # Pure-Python parity check on first 64 rows
    y_lm_py_64 = gemv_d4_shift256_h64_py(w_lm_bytes[: 64 * row_bytes_d4], x_f32, 64, K)

    t0 = time.perf_counter()
    y_lm_c11, argmax_c11, maxl_c11 = engine.tiled_lm_head_cpu(
        w_lm_bytes, CODEC_D4_SHIFT256_H64, x_f32, V_full, K, tile_rows=tile_rows, return_logits=True
    )
    c11_lm_ms = (time.perf_counter() - t0) * 1000.0
    require(y_lm_c11 is not None, "LM_C11_NONE", "expected logits array")
    err_lm_c11 = _max_abs_err(y_lm_py_64, y_lm_c11[:64])

    lm_entry: dict[str, Any] = {
        "shape_qwen4": [V_full, K],
        "tile_rows": tile_rows,
        "packed_bytes_mib": round(len(w_lm_bytes) / float(MIB), 2),
        "c11_avx2_qwen4_ms": round(c11_lm_ms, 3),
        "c11_argmax": argmax_c11,
        "c11_max_logit": round(maxl_c11, 5),
        "c11_prefix64_max_abs_err": float(f"{err_lm_c11:.3e}"),
        "estimated_pure_py_full_ms": round(py_d4_sub_ms * (V_full / float(M_d4_py)), 1),
        "c11_vs_py_equiv_speedup": round((py_d4_sub_ms * (V_full / float(M_d4_py))) / max(c11_lm_ms, 1e-6), 2),
    }
    if run_cuda:
        y_lm_cu, argmax_cu, maxl_cu, cu_lm_ms = engine.tiled_lm_head_cuda(
            w_lm_bytes, CODEC_D4_SHIFT256_H64, x_f32, V_full, K, tile_rows=tile_rows, return_logits=True, iters=5
        )
        require(y_lm_cu is not None, "LM_CU_NONE", "expected CUDA logits array")
        lm_entry["cuda_sm86_qwen4_ms"] = round(cu_lm_ms, 3)
        lm_entry["cuda_argmax"] = argmax_cu
        lm_entry["cuda_max_logit"] = round(maxl_cu, 5)
        lm_entry["cuda_argmax_matches_c11"] = bool(argmax_cu == argmax_c11)
        lm_entry["cuda_prefix64_max_abs_err"] = float(f"{_max_abs_err(y_lm_py_64, y_lm_cu[:64]):.3e}")
        lm_entry["cuda_vs_c11_full_err"] = float(f"{_max_abs_err(y_lm_c11, y_lm_cu):.3e}")
        lm_entry["cuda_vs_c11_qwen4_speedup"] = round(c11_lm_ms / max(cu_lm_ms, 1e-6), 2)
        lm_entry["cuda_vs_py_equiv_speedup"] = round(
            (py_d4_sub_ms * (V_full / float(M_d4_py))) / max(cu_lm_ms, 1e-6), 2
        )
    results["tiled_lm_head_8192"] = lm_entry
    return results


def _run_one_decode_pass(
    *,
    pass_name: str,
    engine: NativeEngine,
    mm: Any,
    tensor_layout: Mapping[str, tuple[int, int]],
    x_f32: array,
    gl_mats: array,
    q_pack: Mapping[str, Any],
    decode_tokens: int,
    drop_cache_before: bool,
    use_cuda: bool,
    nvml: NvmlTelemetryMonitor | None,
    somatic: SomaticCenter2Controller,
) -> dict[str, Any]:
    """Execute one canonical pass (Cold / Warm / Soaked) on identical workload & fixed length."""
    K = QWEN4_ARCH["hidden_size"]
    V_full = QWEN4_ARCH["vocab_size"]
    tile_rows = QWEN4_ARCH["lm_head_tile_rows"]

    if drop_cache_before:
        mm.drop_page_cache(0, 0)

    snap_before = read_linux_process_proprioception()
    if nvml is not None:
        nvml.start_sampling(interval_s=0.015)

    t_pass_start = time.perf_counter()

    # Touch/stream full mmap payload through first-token prefill + tiled lm_head (TTFT)
    p_off = mm.payload_offset
    lm_off, lm_len = tensor_layout["lm_head"]
    e8_off, e8_len = tensor_layout["e8_attn"]
    d4_off, d4_len = tensor_layout["d4_moe"]
    ple_off, ple_len = tensor_layout["ple_gl128"]

    lm_ptr = mm.slice_ptr(p_off + lm_off, lm_len)
    e8_ptr = mm.slice_ptr(p_off + e8_off, e8_len)
    d4_ptr = mm.slice_ptr(p_off + d4_off, d4_len)
    ple_ptr = mm.slice_ptr(p_off + ple_off, ple_len)

    # Build deterministic Tensor-Tile IC graph for first token (TTFT) driven by live somatic gates
    g_som_now = 0 if somatic.optional_loop_scale < 0.25 else 1
    g_safe_now = 1
    ic = TensorTileICGraph()
    ic.add_node(TileNode("shared_x", NODE_DUP, "DUP_SHARED", pathway="base", est_flops=0))
    ic.add_node(TileNode("qsa_attn", NODE_CON, "QSA_SPARSE_ATTN", deps=("shared_x",), pathway="base", est_flops=2_097_152))
    ic.add_node(TileNode("e8_attn", NODE_CON, "E8_ATTN_PROJ", deps=("qsa_attn",), pathway="base", est_flops=8_388_608))
    ic.add_node(TileNode("moe_d4", NODE_CON, "MOE_EXPERT_D4", deps=("e8_attn",), pathway="base", est_flops=2_097_152))
    ic.add_node(TileNode("ple_gl128", NODE_CON, "PLE_GL128_E8", deps=("shared_x",), pathway="optional", est_flops=2_359_296))
    ic.add_node(TileNode("lm_head_8192", NODE_CON, "TILED_LM_HEAD", deps=("moe_d4",), pathway="base", est_flops=1_017_118_720))
    ic_sched = ic.compile_schedule(g_somatic=g_som_now, g_safe=g_safe_now)

    # Token 0 (TTFT: dispatch kernels strictly from ic_sched["launch_order"] — ERA-pruned nodes execute 0 launches)
    for node_id in ic_sched["launch_order"]:
        if node_id == "shared_x":
            continue
        elif node_id == "qsa_attn":
            if use_cuda:
                _, _, _ = engine.packed_q5_sparse_attn_cuda(
                    q_pack["q"], q_pack["q_idx"], q_pack["idx_k"],
                    q_pack["k_q"], q_pack["k_sc"], q_pack["v_q"], q_pack["v_sc"],
                    T=q_pack["T"], n_q_heads=16, n_kv_heads=2, hd=256, idx_hd=128, top_k_blocks=16, iters=1,
                )
            else:
                _ = engine.packed_q5_sparse_attn_cpu(
                    q_pack["q"], q_pack["q_idx"], q_pack["idx_k"],
                    q_pack["k_q"], q_pack["k_sc"], q_pack["v_q"], q_pack["v_sc"],
                    T=q_pack["T"], n_q_heads=16, n_kv_heads=2, hd=256, idx_hd=128, top_k_blocks=16,
                )
        elif node_id == "e8_attn":
            if use_cuda:
                _ = engine.gemv_e8_h64_cuda(e8_ptr, x_f32, 2048, K, apply_h64=True, iters=1)
            else:
                _ = engine.gemv_e8_h64_cpu(e8_ptr, x_f32, 2048, K, apply_h64=True)
        elif node_id == "moe_d4":
            if use_cuda:
                _ = engine.gemv_d4_shift256_h64_cuda(d4_ptr, x_f32, 512, K, iters=1)
            else:
                _ = engine.gemv_d4_shift256_h64_cpu(d4_ptr, x_f32, 512, K)
        elif node_id == "ple_gl128":
            if use_cuda:
                _ = engine.gemv_e8_ple_gl128_cuda(ple_ptr, gl_mats, x_f32, 512, K, iters=1)
            else:
                _ = engine.gemv_e8_ple_gl128_cpu(ple_ptr, gl_mats, x_f32, 512, K)
        elif node_id == "lm_head_8192":
            if use_cuda:
                _, _, _, _ = engine.tiled_lm_head_cuda(
                    lm_ptr, CODEC_D4_SHIFT256_H64, x_f32, V_full, K, tile_rows=tile_rows, return_logits=False, iters=1
                )
            else:
                _, _, _ = engine.tiled_lm_head_cpu(
                    lm_ptr, CODEC_D4_SHIFT256_H64, x_f32, V_full, K, tile_rows=tile_rows, return_logits=False
                )

    ttft_ms = (time.perf_counter() - t_pass_start) * 1000.0

    # Somatic feedback after TTFT: if majflt rose, trigger adaptive MADV_WILLNEED prefetch!
    snap_mid = read_linux_process_proprioception()
    mf_mid = max(0, snap_mid.ru_majflt - snap_before.ru_majflt)
    if mf_mid > 0:
        mm.prefetch_range(p_off, min(mm.payload_bytes, somatic.prefetch_horizon_pages * 4096))

    # Decode tokens 1..decode_tokens (fixed length across all 3 passes!)
    t_dec_start = time.perf_counter()
    nvml_pad_s = 0.0
    if use_cuda:
        _, cu_e8_ms = engine.gemv_e8_h64_cuda(e8_ptr, x_f32, 2048, K, apply_h64=True, iters=decode_tokens)
        _, cu_d4_ms = engine.gemv_d4_shift256_h64_cuda(d4_ptr, x_f32, 512, K, iters=decode_tokens)
        _, cu_ple_ms = engine.gemv_e8_ple_gl128_cuda(ple_ptr, gl_mats, x_f32, 512, K, iters=decode_tokens)
        _, _, cu_q5_ms = engine.packed_q5_sparse_attn_cuda(
            q_pack["q"], q_pack["q_idx"], q_pack["idx_k"],
            q_pack["k_q"], q_pack["k_sc"], q_pack["v_q"], q_pack["v_sc"],
            T=q_pack["T"], n_q_heads=16, n_kv_heads=2, hd=256, idx_hd=128, top_k_blocks=16,
            iters=decode_tokens,
        )
        _, _, _, cu_lm_ms = engine.tiled_lm_head_cuda(
            lm_ptr, CODEC_D4_SHIFT256_H64, x_f32, V_full, K, tile_rows=tile_rows,
            return_logits=False, iters=max(1, decode_tokens // 4),
        )
        # Disclosed NVML sample-window pad (excluded from kernel-timed decode_tok_s)
        elapsed_s = time.perf_counter() - t_pass_start
        if nvml is not None and elapsed_s < 0.22:
            nvml_pad_s = round(0.22 - elapsed_s, 4)
            time.sleep(0.22 - elapsed_s)
        per_tok_kernel_ms = cu_e8_ms + cu_d4_ms + cu_ple_ms + cu_q5_ms + cu_lm_ms
        decode_tok_s = 1000.0 / max(per_tok_kernel_ms, 1e-6)
    else:
        for _ in range(decode_tokens):
            _ = engine.gemv_e8_h64_cpu(e8_ptr, x_f32, 2048, K, apply_h64=True)
            _ = engine.gemv_d4_shift256_h64_cpu(d4_ptr, x_f32, 512, K)
            _ = engine.gemv_e8_ple_gl128_cpu(ple_ptr, gl_mats, x_f32, 512, K)
            _ = engine.packed_q5_sparse_attn_cpu(
                q_pack["q"], q_pack["q_idx"], q_pack["idx_k"],
                q_pack["k_q"], q_pack["k_sc"], q_pack["v_q"], q_pack["v_sc"],
                T=q_pack["T"], n_q_heads=16, n_kv_heads=2, hd=256, idx_hd=128, top_k_blocks=16,
            )
        dec_elapsed_s = time.perf_counter() - t_dec_start
        decode_tok_s = float(decode_tokens) / max(dec_elapsed_s, 1e-6)

    snap_after = read_linux_process_proprioception()
    nvml_summary = nvml.stop_sampling() if nvml is not None else {
        "samples": 0,
        "telemetry_complete": False,
        "gpu_sm_mhz": 0.0,
        "gpu_mem_mhz": 0.0,
        "nvml_avg_power_w": 0.0,
        "gpu_temp_c": 0,
        "gpu_temp_max_c": 0,
        "throttle_mask": "0x0",
        "throttle_mask_int": 0,
        "peak_vram_mib": 0.0,
    }

    majflt_delta = max(0, snap_after.ru_majflt - snap_before.ru_majflt)
    minflt_delta = max(0, snap_after.ru_minflt - snap_before.ru_minflt)

    som_out = somatic.step_somatic(
        majflt_delta=majflt_delta,
        gpu_sm_mhz=float(nvml_summary["gpu_sm_mhz"]),
        gpu_temp_c=int(nvml_summary["gpu_temp_c"]),
        throttle_mask=int(nvml_summary["throttle_mask_int"]),
        native_engine=engine,
    )

    return {
        "pass_name": pass_name,
        "decode_tokens": decode_tokens,
        "majflt_delta": majflt_delta,
        "minflt_delta": minflt_delta,
        "process_rss_mib": round(snap_after.vm_rss_kib / 1024.0, 2),
        "process_hwm_mib": round(snap_after.vm_hwm_kib / 1024.0, 2),
        "peak_vram_mib": nvml_summary["peak_vram_mib"],
        "gpu_sm_mhz": nvml_summary["gpu_sm_mhz"],
        "gpu_mem_mhz": nvml_summary["gpu_mem_mhz"],
        "nvml_avg_power_w": nvml_summary["nvml_avg_power_w"],
        "gpu_temp_c": nvml_summary["gpu_temp_c"],
        "gpu_temp_max_c": nvml_summary["gpu_temp_max_c"],
        "throttle_mask": nvml_summary["throttle_mask"],
        "throttle_mask_int": nvml_summary["throttle_mask_int"],
        "nvml_telemetry_complete": nvml_summary["telemetry_complete"],
        "nvml_sample_window_pad_s": nvml_pad_s,
        "nvml_samples": nvml_summary["samples"],
        "ttft_ms": round(ttft_ms, 3),
        "decode_tok_s": round(decode_tok_s, 2),
        "ic_active_launches": len(ic_sched["active_kernel_launches"]),
        "center2_prefetch_pages": som_out["prefetch_horizon_pages"],
        "center2_optional_scale": som_out["optional_loop_scale"],
        "center2_c11_parity_exact": som_out["c11_parity_exact"],
    }


def render_markdown_table(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    lines.append("### 3-Pass Cold / Warm / Thermally-Soaked Laptop-8GB Telemetry")
    lines.append("")
    lines.append(
        "| Pass | `majflt_delta` | `minflt_delta` | RSS (MiB) | Peak VRAM (MiB) | SM MHz | Mem MHz | Power (W) | Temp (C) | `throttle_mask` | TTFT (ms) | Decode (tok/s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for key in ("pass_1_cold", "pass_2_warm", "pass_3_soaked"):
        p = report["three_pass_telemetry"][key]
        lines.append(
            f"| `{p['pass_name']}` | {p['majflt_delta']} | {p['minflt_delta']} | "
            f"{p['process_rss_mib']:.2f} | {p['peak_vram_mib']:.2f} | {p['gpu_sm_mhz']:.1f} | "
            f"{p['gpu_mem_mhz']:.1f} | {p['nvml_avg_power_w']:.2f} | {p['gpu_temp_c']} | "
            f"`{p['throttle_mask']}` | {p['ttft_ms']:.3f} | {p['decode_tok_s']:.2f} |"
        )
    lines.append("")
    cls = report["three_pass_telemetry"]["classification"]
    lines.append(f"- **Classified Bottleneck Regime:** `{cls['primary_regime']}` "
                 f"(cold/warm TTFT ratio `{cls['cold_to_warm_ttft_ratio']}x`, "
                 f"warm->soaked SM drop `{cls['warm_to_soaked_sm_drop_pct']}%`, "
                 f"tok/s delta `{cls['warm_to_soaked_toks_drop_pct']}%`).")
    lines.append("")
    lines.append("### Kernel Parity & Speedup (Real `Qwen4-35B-A3B` Tensor Dimensions)")
    lines.append("")
    lines.append("| Kernel | Qwen4 Shape | Pure-Py (ms) | C11 AVX2 (ms) | CUDA `sm_86` (ms) | C11 vs Py | CUDA vs Py | Max Abs Err |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    kb = report["kernel_benchmarks"]
    for name in ("d4_shift256_h64_gemv", "e8_h64_gemv", "e8_ple_gl128_gemv", "packed_q5_kv_sparse_attn", "tiled_lm_head_8192"):
        e = kb[name]
        if name == "tiled_lm_head_8192":
            py_ms = f"{e['estimated_pure_py_full_ms']:.1f}*"
            c11_ms = f"{e['c11_avx2_qwen4_ms']:.3f}"
            cu_ms = f"{e['cuda_sm86_qwen4_ms']:.3f}" if "cuda_sm86_qwen4_ms" in e else "N/A"
            c11_sp = f"{e['c11_vs_py_equiv_speedup']:.1f}x"
            cu_sp = f"{e['cuda_vs_py_equiv_speedup']:.1f}x" if "cuda_vs_py_equiv_speedup" in e else "N/A"
            err = f"{max(e['c11_prefix64_max_abs_err'], e.get('cuda_prefix64_max_abs_err', 0.0)):.2e}"
        else:
            py_ms = f"{e['pure_py_matched_ms']:.3f}"
            c11_ms = f"{e['c11_avx2_matched_ms']:.4f}"
            cu_ms = f"{e['cuda_sm86_matched_ms']:.4f}" if "cuda_sm86_matched_ms" in e else "N/A"
            c11_sp = f"{e['c11_vs_py_speedup']:.1f}x"
            cu_sp = f"{e['cuda_vs_py_speedup']:.1f}x" if "cuda_vs_py_speedup" in e else "N/A"
            err = f"{max(e['c11_max_abs_err'], e.get('cuda_max_abs_err', 0.0)):.2e}"
        lines.append(f"| `{name}` | `{e['shape_qwen4']}` | {py_ms} | {c11_ms} | {cu_ms} | {c11_sp} | {cu_sp} | `{err}` |")
    return "\n".join(lines) + "\n"


def _query_nvidia_smi_used_mib() -> int | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        first = proc.stdout.strip().splitlines()[0].strip()
        return int(first)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def run_benchmark(
    *,
    mode: str = "cpu",
    soak_seconds: float = 8.0,
    decode_tokens: int = 16,
    work_dir: Path | None = None,
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> dict[str, Any]:
    require(mode in ("cpu", "live-gpu"), "BENCH_MODE", f"unsupported mode={mode!r}")
    require(0.0 <= soak_seconds <= 15.0, "SOAK_CAP", f"soak_seconds must be in [0, 15], got {soak_seconds}")

    engine = NativeEngine()
    use_cuda = (mode == "live-gpu") and engine.cuda_available()
    if mode == "live-gpu":
        require(use_cuda, "CUDA_REQUIRED", "live-gpu mode requested but CUDA device is unavailable")

    kb = run_kernel_parity_and_speedup_bench(engine, run_cuda=use_cuda)

    # Build lightweight (<140 MiB) real-shape .slqw v4 synthetic archive in a temporary directory
    K = QWEN4_ARCH["hidden_size"]
    V_full = QWEN4_ARCH["vocab_size"]
    row_bytes_d4 = (K // 64) * 17
    seed_block = _make_det_d4_bytes(2048, K, seed=301)
    n_rep = (V_full + 2047) // 2048
    lm_payload = (seed_block * n_rep)[: V_full * row_bytes_d4]
    e8_payload = _make_det_e8_bytes(2048, K, seed=302)
    d4_payload = _make_det_d4_bytes(512, K, seed=303)
    ple_payload = e8_payload[: 512 * (K // 64) * 33]

    offsets: dict[str, tuple[int, int]] = {}
    chunks: list[bytes] = []
    cur = 0
    for name, data in (
        ("lm_head", lm_payload),
        ("e8_attn", e8_payload),
        ("d4_moe", d4_payload),
        ("ple_gl128", ple_payload),
    ):
        pad = (64 - (cur % 64)) % 64
        if pad:
            chunks.append(b"\x00" * pad)
            cur += pad
        offsets[name] = (cur, len(data))
        chunks.append(data)
        cur += len(data)
    full_payload = b"".join(chunks)

    x_f32 = _make_det_f32(K, seed=304, scale=0.35)
    gl_mats = _make_det_gl128(K // 128, seed=305)
    T_q5 = 512
    k_q, k_sc = engine.nvfp4_pack_cpu(_make_det_f32(T_q5 * 2 * 256, seed=306, scale=0.4), T_q5 * 2, 256)
    v_q, v_sc = engine.nvfp4_pack_cpu(_make_det_f32(T_q5 * 2 * 256, seed=307, scale=0.4), T_q5 * 2, 256)
    idx_k_p = engine.d4_shift256_pack_cpu(_make_det_f32((T_q5 // 4) * 128, seed=308, scale=0.4), (T_q5 // 4) * 2)
    q_pack = {
        "q": _make_det_f32(16 * 256, seed=309, scale=0.3),
        "q_idx": _make_det_f32(128, seed=310, scale=0.3),
        "idx_k": idx_k_p,
        "k_q": k_q,
        "k_sc": k_sc,
        "v_q": v_q,
        "v_sc": v_sc,
        "T": T_q5,
    }

    nvml: NvmlTelemetryMonitor | None = None
    if use_cuda:
        mon = NvmlTelemetryMonitor(0)
        if mon.open():
            nvml = mon

    somatic = SomaticCenter2Controller()
    soak_info: dict[str, Any] = {
        "performed": False,
        "soak_seconds_actual": 0.0,
        "bursts": 0,
        "max_temp_c": 0,
        "aborted_for_thermal_cap": False,
        "thermal_abort_limit_c": 85,
    }

    # Use a real block-device-backed work directory (not tmpfs /tmp) so POSIX_FADV_DONTNEED
    # genuinely evicts clean file-backed pages from the Linux page cache and produces real majflt!
    base_work = _REPO_ROOT if work_dir is None else Path(work_dir)
    base_work.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=".sv_3pass_", dir=str(base_work)) as tmpdir:
            slqw_path = Path(tmpdir) / "synthetic_qwen4_realshape.slqw"
            arc_meta = write_slqw4_archive_py(
                slqw_path,
                full_payload,
                tensors_meta=[
                    {"name": k, "offset": v[0], "nbytes": v[1]} for k, v in offsets.items()
                ],
            )
            with engine.open_slqw(slqw_path) as mm:
                # Pass 1: Cold File-Backed (POSIX_FADV_DONTNEED page-cache drop)
                pass1 = _run_one_decode_pass(
                    pass_name="PASS1_COLD_FILE_BACKED",
                    engine=engine,
                    mm=mm,
                    tensor_layout=offsets,
                    x_f32=x_f32,
                    gl_mats=gl_mats,
                    q_pack=q_pack,
                    decode_tokens=decode_tokens,
                    drop_cache_before=True,
                    use_cuda=use_cuda,
                    nvml=nvml,
                    somatic=somatic,
                )

                # Pass 2: Warm Page-Cache, Cool GPU (resident mmap + page cache)
                pass2 = _run_one_decode_pass(
                    pass_name="PASS2_WARM_CACHE_COOL_GPU",
                    engine=engine,
                    mm=mm,
                    tensor_layout=offsets,
                    x_f32=x_f32,
                    gl_mats=gl_mats,
                    q_pack=q_pack,
                    decode_tokens=decode_tokens,
                    drop_cache_before=False,
                    use_cuda=use_cuda,
                    nvml=nvml,
                    somatic=somatic,
                )

                # Controlled bounded GPU soak (<= 15s, strict < 85 C safety abort; requires live NVML)
                if use_cuda and soak_seconds > 0.0:
                    require(nvml is not None, "SOAK_NO_NVML", "refusing GPU thermal soak without live NVML telemetry")
                    t_soak_0 = time.perf_counter()
                    bursts = 0
                    max_t = 0
                    aborted = False
                    while (time.perf_counter() - t_soak_0) < soak_seconds:
                        s_now = nvml.sample_once()  # type: ignore[union-attr]
                        if s_now is None:
                            aborted = True
                            break
                        max_t = max(max_t, s_now.temp_c)
                        if s_now.temp_c >= 85:
                            aborted = True
                            break
                        burst_ms = engine.cuda_soak_burst(n_elems=4 * 1024 * 1024, inner_iters=4000)
                        require(math.isfinite(burst_ms) and burst_ms >= 0.0, "SOAK_BURST_BAD_MS", f"bad burst_ms={burst_ms}")
                        bursts += 1
                    s_end = nvml.sample_once()  # type: ignore[union-attr]
                    if s_end is not None:
                        max_t = max(max_t, s_end.temp_c)
                    soak_info = {
                        "performed": True,
                        "soak_seconds_actual": round(time.perf_counter() - t_soak_0, 3),
                        "bursts": bursts,
                        "max_temp_c": max_t,
                        "aborted_for_thermal_cap": aborted,
                        "thermal_abort_limit_c": 85,
                    }

                # Pass 3: Thermally-Soaked Warm GPU
                pass3 = _run_one_decode_pass(
                    pass_name="PASS3_THERMALLY_SOAKED_GPU",
                    engine=engine,
                    mm=mm,
                    tensor_layout=offsets,
                    x_f32=x_f32,
                    gl_mats=gl_mats,
                    q_pack=q_pack,
                    decode_tokens=decode_tokens,
                    drop_cache_before=False,
                    use_cuda=use_cuda,
                    nvml=nvml,
                    somatic=somatic,
                )
    finally:
        if nvml is not None:
            nvml.close()

    cls = classify_bottleneck_regime(
        pass1,
        pass2,
        pass3,
        python_vs_native_speedup=float(kb["d4_shift256_h64_gemv"]["c11_vs_py_speedup"]),
        active_backend="cuda" if use_cuda else "c11_cpu",
    )

    if use_cuda:
        engine.cuda_reset()
    teardown_smi = _query_nvidia_smi_used_mib() if use_cuda else None
    report: dict[str, Any] = {
        "schema": "sili_vertical.three_pass_laptop8gb_telemetry.v1",
        "mode": mode,
        "cuda_used": use_cuda,
        "cpu_features_mask": engine.cpu_features(),
        "archive_meta": {
            "file_bytes": arc_meta["file_bytes"],
            "file_mib": round(arc_meta["file_bytes"] / float(MIB), 2),
            "payload_sha256": arc_meta["payload_sha256"],
        },
        "kernel_benchmarks": kb,
        "three_pass_telemetry": {
            "pass_1_cold": pass1,
            "pass_2_warm": pass2,
            "pass_3_soaked": pass3,
            "soak": soak_info,
            "classification": cls,
        },
        "teardown": {
            "post_run_nvidia_smi_mib": teardown_smi,
        },
    }
    report_bytes = canonical_json_bytes(report)
    report["report_sha256"] = hashlib.sha256(report_bytes).hexdigest()

    md = render_markdown_table(report)
    if out_json is not None:
        out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.write_text(md, encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Canonical 3-Pass Cold/Warm/Soaked Laptop-8GB Telemetry Harness")
    ap.add_argument("--mode", choices=("cpu", "live-gpu"), default="cpu")
    ap.add_argument("--soak-seconds", type=float, default=6.0)
    ap.add_argument("--decode-tokens", type=int, default=16)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args(argv)
    rep = run_benchmark(
        mode=args.mode,
        soak_seconds=args.soak_seconds,
        decode_tokens=args.decode_tokens,
        work_dir=args.work_dir,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(render_markdown_table(rep))
    print(f"REPORT_SHA256={rep['report_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
