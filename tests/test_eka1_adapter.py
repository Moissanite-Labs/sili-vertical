#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU-only Verification Suite for the EKA-1 A3-MLA + LatentMoE Adapter.

Runs cleanly under `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`
with zero bare asserts, zero GPU usage, zero network/weight downloads, and <100 MB RAM.
Emits deterministic canonical JSON on stdout so repeated isolated runs match bit-for-bit.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
from typing import Any, Mapping, Sequence
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sili_vertical import eka1_adapter as AD  # noqa: E402
from sili_vertical.codecs_ref import (  # noqa: E402
    ATTN_MASK_GLOBAL,
    ATTN_MASK_K_EQ_V,
    ATTN_MASK_MLA,
    ATTN_MASK_VALID,
    FAMILY_IDS,
    SLQW_HEADER_BYTES,
    SLQW_VERSION_V5,
    SSM_KIND_IDS,
    SiliVerticalError,
    parse_slqw_header_py,
)
from sili_vertical.v5_hf_packer import (  # noqa: E402
    SLUG_TO_SPEC,
    _select_codec_for_tensor,
    build_v5_routing_fields,
    compute_exact_budget,
    run_live_pack,
)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    AD.require(len(a) == len(b) and len(a) > 0, "ERR_COS_LEN", "cosine len mismatch")
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    AD.require(na > 0.0 and nb > 0.0, "ERR_COS_ZERO", "zero vector in cosine similarity")
    return dot / (na * nb)


def _flatten(seq2d: Sequence[Sequence[float]]) -> list[float]:
    return [float(v) for row in seq2d for v in row]


def _write_safetensors_raw(
    out_path: Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
) -> None:
    hdr: dict[str, Any] = {}
    body = bytearray()
    for name in sorted(tensors.keys()):
        dt, sh, raw = tensors[name]
        s0 = len(body)
        body.extend(raw)
        s1 = len(body)
        hdr[name] = {"dtype": dt, "shape": list(sh), "data_offsets": [s0, s1]}
    hdr_bytes = AD.canonical_json_bytes(hdr)
    AD.safe_atomic_write_bytes(out_path, struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def _f32_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *(float(v) for v in vals))


def _f32_from_bytes(raw: bytes, count: int) -> list[float]:
    return list(struct.unpack(f"<{count}f", raw))


def _expect_error(fn: Any, expected_codes: tuple[str, ...]) -> tuple[bool, str]:
    try:
        fn()
    except SiliVerticalError as exc:
        return (exc.code in expected_codes), exc.code
    return False, "NO_ERROR_RAISED"


# ---------------------------------------------------------------------------
# Suite 1: Canonical 9,910-Tensor EKA-1 Schema Audit & Packer Routing Parity
# ---------------------------------------------------------------------------

def run_suite1_schema_audit(upstream_meta_dir: Path | None) -> tuple[dict[str, Any], AD.Eka1MLALatentMoEAdapter, dict[str, Any]]:
    canonical_cfg = AD.Eka1ArchConfig()
    canonical_hdr = AD.build_canonical_eka1_header_map(canonical_cfg, include_mtp=True)

    upstream_parity_verified = False
    if upstream_meta_dir is not None:
        cfg_obj = AD.load_json_strict_bytes(AD.safe_read_bytes(upstream_meta_dir / "config.json"))
        hdr_obj = AD.load_json_strict_bytes(AD.safe_read_bytes(upstream_meta_dir / "model_safetensors_header.json"))
        AD.require("moe_router_dtype" not in cfg_obj, "ERR_AUDIT_ROUTER_CFG", "unexpected moe_router_dtype in config.json")
        cfg = AD.Eka1ArchConfig.from_hf_config(cfg_obj)
        AD.require(cfg == canonical_cfg, "ERR_CANONICAL_CFG_DRIFT", "upstream config.json differs from canonical Eka1ArchConfig")
        upstream_keys = {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in hdr_obj.items() if k != "__metadata__"}
        AD.require(
            upstream_keys == canonical_hdr,
            "ERR_CANONICAL_HDR_DRIFT",
            f"canonical header mismatch: canonical={len(canonical_hdr)} vs upstream={len(upstream_keys)}",
        )
        upstream_parity_verified = True
    else:
        cfg = canonical_cfg
        hdr_obj = canonical_hdr

    val_info = cfg.validate(require_h64_all=True)
    AD.require(val_info["linear_gcd_all"] == 64, "ERR_AUDIT_GCD", f"expected gcd=64, got {val_info['linear_gcd_all']}")
    AD.require(
        val_info["mla_layer_indices"] == [5, 12, 19, 26, 33, 42],
        "ERR_AUDIT_MLA_SLOTS",
        f"unexpected MLA slots {val_info['mla_layer_indices']}",
    )
    AD.require(
        val_info["marlin_128_unaligned_dims"] == [64, 320, 1344, 1856, 10304],
        "ERR_AUDIT_MARLIN",
        f"unexpected non-128 dims {val_info['marlin_128_unaligned_dims']}",
    )
    AD.require(
        val_info["marlin_128_unaligned_moe_dims"] == [1344, 1856],
        "ERR_AUDIT_MARLIN_MOE",
        f"unexpected non-128 MoE dims {val_info['marlin_128_unaligned_moe_dims']}",
    )
    AD.require(cfg.rotary_interleaved is False, "ERR_AUDIT_ROPE_CFG", "EKA-1 sets rotary_interleaved=False")

    adapter = AD.Eka1MLALatentMoEAdapter(cfg, router_codec="FP32_RAW")
    v5_routing = adapter.build_v5_routing_fields()
    spec = SLUG_TO_SPEC["silieka1_26b_v2"]
    packer_routing = build_v5_routing_fields(spec)
    AD.require(v5_routing == packer_routing, "ERR_ROUTING_DRIFT", f"adapter {v5_routing} != packer {packer_routing}")
    AD.require(v5_routing["family_id"] == FAMILY_IDS["eka1_mla_latent_moe"] == 10, "ERR_AUDIT_FAM", "bad family_id")
    AD.require(v5_routing["global_head_dim"] == 320, "ERR_AUDIT_GHD", f"expected 320, got {v5_routing['global_head_dim']}")
    AD.require(v5_routing["attn_mask"] == 0x25, "ERR_AUDIT_ATTN_MASK", f"expected 0x25, got 0x{v5_routing['attn_mask']:x}")
    AD.require(ATTN_MASK_VALID == 0x3F and ATTN_MASK_MLA == 0x20, "ERR_AUDIT_MASK_CONST", "bad mask constants")

    inv = adapter.audit_checkpoint_inventory(hdr_obj, require_mtp_present=True)
    AD.require(inv["total_tensors"] == 9910, "ERR_AUDIT_TENSORS", f"got {inv['total_tensors']}")
    AD.require(inv["covered_tensors"] == 9910, "ERR_AUDIT_COVERAGE", f"got {inv['covered_tensors']}")
    AD.require(inv["backbone_tensors"] == 9504, "ERR_AUDIT_BACKBONE", f"got {inv['backbone_tensors']}")
    AD.require(inv["stripped_mtp_tensors"] == 406, "ERR_AUDIT_MTP", f"got {inv['stripped_mtp_tensors']}")
    AD.require(inv["total_params"] == 26300483392, "ERR_AUDIT_PARAMS", f"got {inv['total_params']}")
    AD.require(inv["backbone_params"] == 25272149184, "ERR_AUDIT_BPARAMS", f"got {inv['backbone_params']}")
    AD.require(inv["stripped_mtp_params"] == 1028334208, "ERR_AUDIT_MPARAMS", f"got {inv['stripped_mtp_params']}")
    AD.require(
        inv["by_dtype_params"] == {"BF16": 26300480320, "F32": 3072},
        "ERR_AUDIT_DTYPES",
        f"got {inv['by_dtype_params']}",
    )
    AD.require(
        inv["router_weight_upstream_dtypes"] == {"BF16": 23}
        and inv["router_bias_upstream_dtypes"] == {"F32": 23}
        and inv["router_weight_packed_codec"] == "FP32_RAW"
        and inv["router_weight_lossless_upcast"] is True,
        "ERR_AUDIT_ROUTER_DTYPE",
        "unexpected router dtype provenance",
    )

    # Verify 100% codec routing parity between Eka1MLALatentMoEAdapter and v5_hf_packer across all 9,504 backbone tensors
    packer_codec_matches = 0
    for tname, tmeta in sorted(hdr_obj.items()):
        if tname == "__metadata__":
            continue
        sh = tuple(int(d) for d in tmeta["shape"])
        ent = adapter.classify_tensor(tname, sh, str(tmeta["dtype"]))
        if ent.placement == "STRIPPED":
            continue
        p_codec = _select_codec_for_tensor(tname, sh, spec, is_int64=(str(tmeta["dtype"]) == "I64"))
        AD.require(
            p_codec == ent.codec,
            "ERR_PACKER_CODEC_DRIFT",
            f"{tname} {sh}: adapter={ent.codec} != packer={p_codec}",
        )
        packer_codec_matches += 1
    AD.require(packer_codec_matches == 9504, "ERR_PACKER_MATCH_CNT", f"expected 9504, got {packer_codec_matches}")

    # Independent analytical parameter recomputation from Eka1ArchConfig
    H = cfg.hidden_size
    V = cfg.vocab_size
    n_M, n_E, n_A = cfg.n_mamba_layers, cfg.n_moe_layers, cfg.n_mla_layers
    analytical_cat_params = {
        "EMBED_CPU": V * H,
        "LM_HEAD": V * H,
        "MAMBA2_PROJ": n_M * (cfg.mamba_in_proj_dim * H + H * cfg.mamba_d_inner),
        "MLA_PROJ": n_A * (
            H * cfg.q_lora_rank
            + cfg.q_lora_rank * cfg.num_attention_heads * cfg.q_head_dim
            + H * cfg.mla_kv_latent_elems
            + cfg.kv_lora_rank * cfg.num_attention_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim)
            + (cfg.num_attention_heads * cfg.v_head_dim) * H
        ),
        "LATENT_MOE_PROJ": n_E * (2 * H * cfg.moe_latent_size),
        "SHARED_EXPERT": n_E * (3 * H * cfg.shared_intermediate_size),
        "ROUTER_GATE": n_E * (cfg.n_routed_experts * H),
        "NORM_BIAS_CONV_RAW": (
            H
            + n_M * (H + cfg.mamba_conv_channels * cfg.mamba_d_conv + cfg.mamba_conv_channels + 3 * cfg.mamba_num_heads + cfg.mamba_d_inner)
            + n_A * (H + cfg.q_lora_rank + cfg.kv_lora_rank)
            + n_E * (H + 2 * cfg.moe_latent_size + cfg.n_routed_experts)
        ),
        "ROUTED_EXPERT": n_E * cfg.n_routed_experts * 3 * cfg.moe_latent_size * cfg.moe_intermediate_size,
    }
    for cat_name, exp_p in analytical_cat_params.items():
        got_p = inv["by_category"][cat_name]["params"]
        AD.require(got_p == exp_p, "ERR_ANALYTICAL_CAT_DRIFT", f"{cat_name}: header {got_p} != analytical {exp_p}")
    non_routed_params = inv["backbone_params"] - analytical_cat_params["ROUTED_EXPERT"]
    active_routed_params = (analytical_cat_params["ROUTED_EXPERT"] * cfg.num_experts_per_tok) // cfg.n_routed_experts
    active_backbone_excl_embed = non_routed_params - analytical_cat_params["EMBED_CPU"] + active_routed_params
    AD.require(
        active_backbone_excl_embed == 3585623232,
        "ERR_ACTIVE_PARAMS",
        f"expected 3585623232 active params, got {active_backbone_excl_embed}",
    )

    # Optional DeepSeek / HF MLA canonical aliases
    ds_checks = [
        ("model.layers.5.self_attn.q_a_proj.weight", (512, 2688), "MLA_Q_DOWN", "E8_H64"),
        ("model.layers.5.self_attn.q_a_layernorm.weight", (512,), "MLA_Q_LN", "FP32_RAW"),
        ("model.layers.5.self_attn.q_b_proj.weight", (6144, 512), "MLA_Q_UP", "E8_H64"),
        ("model.layers.5.self_attn.kv_a_proj_with_mqa.weight", (320, 2688), "MLA_KV_DOWN", "E8_H64"),
        ("model.layers.5.self_attn.kv_a_layernorm.weight", (256,), "MLA_KV_LN", "FP32_RAW"),
        ("model.layers.5.self_attn.kv_b_proj.weight", (8192, 256), "MLA_KV_UP", "E8_H64"),
        ("model.layers.5.self_attn.o_proj.weight", (2688, 4096), "MLA_O_PROJ", "E8_H64"),
    ]
    for name, sh, exp_role, exp_codec in ds_checks:
        ent = adapter.classify_tensor(name, sh, "BF16", allow_deepseek_aliases=True)
        AD.require(ent.role == exp_role and ent.codec == exp_codec, "ERR_DS_ALIAS", f"alias mismatch for {name}")
        p_codec = _select_codec_for_tensor(name, sh, spec)
        AD.require(p_codec == exp_codec, "ERR_DS_PACKER_ALIAS", f"packer alias mismatch for {name}")

    return {
        "canonical_header_sha256": hashlib.sha256(AD.canonical_json_bytes(canonical_hdr)).hexdigest(),
        "upstream_meta_exact_parity": upstream_parity_verified,
        "validation": val_info,
        "inventory": inv,
        "packer_backbone_codec_matches": packer_codec_matches,
        "analytical_category_parity_verified": len(analytical_cat_params),
        "active_backbone_params_excl_embed": active_backbone_excl_embed,
        "v5_routing": v5_routing,
        "deepseek_mla_aliases_verified": len(ds_checks),
    }, adapter, hdr_obj


# ---------------------------------------------------------------------------
# Suite 2: Exact Fraction 64K-Context 8 GiB VRAM & Cost Verifier (0 Floats)
# ---------------------------------------------------------------------------

def run_suite2_exact_vram_verifier(adapter: AD.Eka1MLALatentMoEAdapter, inv: Mapping[str, Any]) -> dict[str, Any]:
    b_nvfp4 = adapter.compute_exact_vram_budget(ctx_tokens=65536, kv_mode="nvfp4", inventory=inv)
    b_bf16 = adapter.compute_exact_vram_budget(ctx_tokens=65536, kv_mode="bf16", inventory=inv)

    # Exact byte-for-byte parity with v5_hf_packer.compute_exact_budget(silieka1_26b_v2)
    spec = SLUG_TO_SPEC["silieka1_26b_v2"]
    b_packer = compute_exact_budget(spec, ctx_tokens=65536)
    AD.require(
        b_packer["total_vram_bytes"] == b_nvfp4["total_vram_bytes"] == 7667264384,
        "ERR_PACKER_VRAM_PARITY",
        f"packer {b_packer['total_vram_bytes']} != adapter {b_nvfp4['total_vram_bytes']}",
    )
    AD.require(
        b_packer["host_ram_bytes"] == b_nvfp4["host_ram_bytes"] == 1246502912,
        "ERR_PACKER_RAM_PARITY",
        f"packer {b_packer['host_ram_bytes']} != adapter {b_nvfp4['host_ram_bytes']}",
    )
    AD.require(
        b_packer["global_kv_bytes_per_tok"] == b_nvfp4["mla_kv_bytes_per_tok"] == 1080,
        "ERR_PACKER_KV_PARITY",
        f"packer {b_packer['global_kv_bytes_per_tok']} != adapter {b_nvfp4['mla_kv_bytes_per_tok']}",
    )
    AD.require(
        b_packer["hf_job_cost_usd_exact"] == b_nvfp4["hf_job_stage1_usd_fraction"] == "77/20",
        "ERR_PACKER_COST_PARITY",
        f"packer {b_packer['hf_job_cost_usd_exact']} != adapter {b_nvfp4['hf_job_stage1_usd_fraction']}",
    )

    v5_r = adapter.build_v5_routing_fields()
    AD.require(v5_r["global_head_dim"] == 320, "ERR_V5_GHD_320", f"got {v5_r['global_head_dim']}")
    AD.require(
        v5_r["n_global_attn_layers"] * 1 * v5_r["global_head_dim"] == b_nvfp4["mla_kv_elems_per_tok"] == 1920,
        "ERR_V5_KV_PARITY",
        "v5_ext global_head_dim stride mismatch vs exact MLA KV budget",
    )

    AD.require(b_nvfp4["fits_7p7_baseline"] is True, "ERR_VRAM_NVFP4", "NVFP4 64K must fit 7.7 GiB")
    AD.require(b_bf16["fits_7p7_baseline"] is True, "ERR_VRAM_BF16", "BF16 64K must fit 7.7 GiB baseline")
    AD.require(b_bf16["total_vram_bytes"] == 7848143744, "ERR_EXACT_BF16_B", f"got {b_bf16['total_vram_bytes']}")
    AD.require(b_bf16["mla_kv_bytes_per_tok"] == 3840, "ERR_KV_BPT_B", f"got {b_bf16['mla_kv_bytes_per_tok']}")
    AD.require(b_nvfp4["fp32_protection_delta_bytes"] == 31117197, "ERR_FP32_DELTA", "FP32 protection delta mismatch")

    # Realistic CUDA context + allocator + prefill reserve checks (+448 MiB sharpness wall)
    AD.require(b_nvfp4["realistic_extra_reserve_bytes"] == 448 * AD.MIB, "ERR_CUDA_RES", "bad reserve bytes")
    AD.require(b_nvfp4["total_vram_with_cuda_reserve_bytes"] == 8137026432, "ERR_REAL_NVFP4_B", "bad realistic NVFP4 bytes")
    AD.require(b_bf16["total_vram_with_cuda_reserve_bytes"] == 8317905792, "ERR_REAL_BF16_B", "bad realistic BF16 bytes")
    AD.require(b_nvfp4["fits_7p7_with_cuda_reserve"] is True, "ERR_REAL_NVFP4_FIT", "NVFP4 must fit 7.7 GiB with reserve")
    AD.require(b_bf16["fits_7p7_with_cuda_reserve"] is False, "ERR_REAL_BF16_TIGHT", "BF16 breaches 7.7 GiB with reserve")
    AD.require(b_bf16["fits_8p0_with_cuda_reserve"] is True, "ERR_REAL_BF16_8G", "BF16 fits raw 8.0 GiB")
    AD.require(b_nvfp4["fits_host_usable_ram_26gib"] is True and b_nvfp4["host_usable_ram_cap_bytes"] == 26 * AD.GIB, "ERR_HOST_CAP", "bad host cap")

    adapter_mxfp8_r = AD.Eka1MLALatentMoEAdapter(adapter.cfg, router_codec="MXFP8_G32")
    b_mxfp8_r = adapter_mxfp8_r.compute_exact_vram_budget(ctx_tokens=65536, kv_mode="nvfp4")
    AD.require(b_mxfp8_r["total_vram_bytes"] == 7643771264, "ERR_MXFP8_R_B", f"got {b_mxfp8_r['total_vram_bytes']}")

    f_nvfp4 = Fraction(b_nvfp4["total_vram_gib_fraction"])
    f_bf16 = Fraction(b_bf16["total_vram_gib_fraction"])
    AD.require(f_nvfp4 < Fraction(77, 10) and f_bf16 < Fraction(77, 10), "ERR_FRAC_BOUND", "Fraction > 7.7 GiB")

    return {
        "fp32_router_64k_nvfp4_kv": b_nvfp4,
        "fp32_router_64k_bf16_kv": b_bf16,
        "packer_budget_exact_byte_parity": True,
        "mxfp8_router_64k_nvfp4_kv_bytes": b_mxfp8_r["total_vram_bytes"],
        "mxfp8_router_64k_nvfp4_kv_gib_fraction": b_mxfp8_r["total_vram_gib_fraction"],
    }


# ---------------------------------------------------------------------------
# Suite 3: Synthetic Scaled-Down EKA-1 .slqw v5 Pack -> Dequant -> Forward/SQNR
# ---------------------------------------------------------------------------

def _make_scaled_eka1_config(*, rotary_interleaved: bool = False) -> AD.Eka1ArchConfig:
    return AD.Eka1ArchConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=3,
        hybrid_override_pattern="ME*",
        num_attention_heads=2,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=64,
        qk_layernorm=True,
        rotary_interleaved=rotary_interleaved,
        yarn_factor=16,
        yarn_orig_max_pos=4096,
        max_position_embeddings=65536,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        moe_latent_size=64,
        moe_intermediate_size=64,
        routed_scaling_factor_num=5,
        routed_scaling_factor_den=2,
        norm_topk_prob=True,
        mamba_num_heads=64,
        mamba_head_dim=4,
        mamba_state_dim=16,
        mamba_num_groups=4,
        mamba_d_conv=4,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        mtp_num_layers=1,
    )


def _rand_vec(rng: random.Random, n: int, scale: float) -> list[float]:
    return [rng.gauss(0.0, scale) for _ in range(n)]


def _ones_jitter(rng: random.Random, n: int) -> list[float]:
    return [1.0 + rng.uniform(-0.08, 0.08) for _ in range(n)]


def _independent_mla_reference(
    hidden_seq: Sequence[Sequence[float]],
    mla_ref_w: Mapping[str, Sequence[float]],
    cfg: AD.Eka1ArchConfig,
    cos_t: Sequence[Sequence[float]],
    sin_t: Sequence[Sequence[float]],
    *,
    rotary_interleaved: bool,
) -> list[list[float]]:
    """Independent explicit per-head MLA reference supporting both half-split and interleaved RoPE."""
    H = cfg.hidden_size
    n_h = cfg.num_attention_heads
    r_q = cfg.q_lora_rank
    r_kv = cfg.kv_lora_rank
    d_q = cfg.q_head_dim
    d_nope = cfg.qk_nope_head_dim
    d_v = cfg.v_head_dim
    half_r = cfg.qk_rope_head_dim // 2
    rms_eps = float(Fraction(cfg.rms_norm_eps_num, cfg.rms_norm_eps_den))
    ms_all = AD.yarn_mscale(float(cfg.yarn_factor), float(Fraction(cfg.yarn_mscale_all_dim_num, cfg.yarn_mscale_all_dim_den)))
    s_scale = (float(d_q) ** -0.5) * ms_all * ms_all

    def _rot(vec: Sequence[float], c_row: Sequence[float], s_row: Sequence[float]) -> list[float]:
        if rotary_interleaved:
            out_r = [0.0] * (2 * half_r)
            for i in range(half_r):
                out_r[2 * i] = vec[2 * i] * c_row[i] - vec[2 * i + 1] * s_row[i]
                out_r[2 * i + 1] = vec[2 * i + 1] * c_row[i] + vec[2 * i] * s_row[i]
            return out_r
        return (
            [vec[i] * c_row[i] - vec[half_r + i] * s_row[i] for i in range(half_r)]
            + [vec[half_r + i] * c_row[i] + vec[i] * s_row[i] for i in range(half_r)]
        )

    ind_k_all: list[list[list[float]]] = []
    ind_v_all: list[list[list[float]]] = []
    ind_outs: list[list[float]] = []
    for t in range(len(hidden_seq)):
        xn = AD._rmsnorm_vec(hidden_seq[t], mla_ref_w["input_layernorm.weight"], eps=rms_eps)
        ql = AD._rmsnorm_vec(AD._matvec(mla_ref_w["self_attention.linear_q_down_proj.weight"], r_q, H, xn), mla_ref_w["self_attention.q_layernorm.weight"], eps=rms_eps)
        qf = AD._matvec(mla_ref_w["self_attention.linear_q_up_proj.weight"], n_h * d_q, r_q, ql)
        kvd = AD._matvec(mla_ref_w["self_attention.linear_kv_down_proj.weight"], r_kv + cfg.qk_rope_head_dim, H, xn)
        ckv = AD._rmsnorm_vec(kvd[:r_kv], mla_ref_w["self_attention.kv_layernorm.weight"], eps=rms_eps)
        kpe = _rot(kvd[r_kv:], cos_t[t], sin_t[t])
        kvup = AD._matvec(mla_ref_w["self_attention.linear_kv_up_proj.weight"], n_h * (d_nope + d_v), r_kv, ckv)
        kh_t, vh_t = [], []
        for h_i in range(n_h):
            seg = kvup[h_i * (d_nope + d_v) : (h_i + 1) * (d_nope + d_v)]
            kh_t.append(seg[:d_nope] + kpe)
            vh_t.append(seg[d_nope:])
        ind_k_all.append(kh_t)
        ind_v_all.append(vh_t)
        cat_h: list[float] = []
        for h_i in range(n_h):
            qh = qf[h_i * d_q : (h_i + 1) * d_q]
            qpe = _rot(qh[d_nope:], cos_t[t], sin_t[t])
            qfull_h = qh[:d_nope] + qpe
            sc = [sum(qfull_h[j] * ind_k_all[s][h_i][j] for j in range(d_q)) * s_scale for s in range(t + 1)]
            mx = max(sc)
            ex = [math.exp(v - mx) for v in sc]
            sm = sum(ex)
            pr = [v / sm for v in ex]
            cat_h.extend([sum(pr[s] * ind_v_all[s][h_i][j] for s in range(t + 1)) for j in range(d_v)])
        ind_outs.append(AD._matvec(mla_ref_w["self_attention.linear_proj.weight"], H, n_h * d_v, cat_h))
    return ind_outs


def run_suite3_synthetic_slqw5_roundtrip(*, verify_c11: bool = False) -> dict[str, Any]:
    rng = random.Random(20261205)
    cfg = _make_scaled_eka1_config(rotary_interleaved=False)
    adapter = AD.Eka1MLALatentMoEAdapter(cfg, router_codec="FP32_RAW")

    H = cfg.hidden_size
    V = cfg.vocab_size
    d_lat = cfg.moe_latent_size
    d_int = cfg.moe_intermediate_size
    d_sh = cfg.shared_intermediate_size
    E_n = cfg.n_routed_experts
    n_h = cfg.num_attention_heads
    r_q = cfg.q_lora_rank
    r_kv = cfg.kv_lora_rank
    d_q = cfg.q_head_dim
    d_nope = cfg.qk_nope_head_dim
    d_v = cfg.v_head_dim
    d_in = cfg.mamba_d_inner
    d_bc = cfg.mamba_d_ssm_bc
    m_h = cfg.mamba_num_heads
    k_c = cfg.mamba_d_conv

    raw_tensors: dict[str, tuple[str, tuple[int, ...], list[float]]] = {
        "model.embedding.word_embeddings.weight": ("F32", (V, H), _rand_vec(rng, V * H, 0.12)),
        "output_layer.weight": ("F32", (V, H), _rand_vec(rng, V * H, 0.10)),
        "model.decoder.final_norm.weight": ("F32", (H,), _ones_jitter(rng, H)),
        "model.decoder.layers.0.mixer.in_proj.layer_norm_weight": ("F32", (H,), _ones_jitter(rng, H)),
        "model.decoder.layers.0.mixer.in_proj.weight.z": ("F32", (d_in, H), _rand_vec(rng, d_in * H, 0.08)),
        "model.decoder.layers.0.mixer.in_proj.weight.x": ("F32", (d_in, H), _rand_vec(rng, d_in * H, 0.08)),
        "model.decoder.layers.0.mixer.in_proj.weight.B": ("F32", (d_bc, H), _rand_vec(rng, d_bc * H, 0.08)),
        "model.decoder.layers.0.mixer.in_proj.weight.C": ("F32", (d_bc, H), _rand_vec(rng, d_bc * H, 0.08)),
        "model.decoder.layers.0.mixer.in_proj.weight.dt": ("F32", (m_h, H), _rand_vec(rng, m_h * H, 0.08)),
        "model.decoder.layers.0.mixer.conv1d.weight.x": ("F32", (d_in, 1, k_c), _rand_vec(rng, d_in * k_c, 0.10)),
        "model.decoder.layers.0.mixer.conv1d.weight.B": ("F32", (d_bc, 1, k_c), _rand_vec(rng, d_bc * k_c, 0.10)),
        "model.decoder.layers.0.mixer.conv1d.weight.C": ("F32", (d_bc, 1, k_c), _rand_vec(rng, d_bc * k_c, 0.10)),
        "model.decoder.layers.0.mixer.conv1d.bias.x": ("F32", (d_in,), _rand_vec(rng, d_in, 0.05)),
        "model.decoder.layers.0.mixer.conv1d.bias.B": ("F32", (d_bc,), _rand_vec(rng, d_bc, 0.05)),
        "model.decoder.layers.0.mixer.conv1d.bias.C": ("F32", (d_bc,), _rand_vec(rng, d_bc, 0.05)),
        "model.decoder.layers.0.mixer.A_log": ("F32", (m_h,), _rand_vec(rng, m_h, 0.25)),
        "model.decoder.layers.0.mixer.D": ("F32", (m_h,), _ones_jitter(rng, m_h)),
        "model.decoder.layers.0.mixer.dt_bias": ("F32", (m_h,), _rand_vec(rng, m_h, 0.05)),
        "model.decoder.layers.0.mixer.norm.weight": ("F32", (d_in,), _ones_jitter(rng, d_in)),
        "model.decoder.layers.0.mixer.out_proj.weight": ("F32", (H, d_in), _rand_vec(rng, H * d_in, 0.08)),
        "model.decoder.layers.1.pre_mlp_layernorm.weight": ("F32", (H,), _ones_jitter(rng, H)),
        "model.decoder.layers.1.mlp.router.weight": ("F32", (E_n, H), _rand_vec(rng, E_n * H, 0.15)),
        "model.decoder.layers.1.mlp.router.e_score_correction_bias": ("F32", (E_n,), _rand_vec(rng, E_n, 0.05)),
        "model.decoder.layers.1.mlp.fc1_latent_proj.weight": ("F32", (d_lat, H), _rand_vec(rng, d_lat * H, 0.10)),
        "model.decoder.layers.1.mlp.fc1_latent_norm.weight": ("F32", (d_lat,), _ones_jitter(rng, d_lat)),
        "model.decoder.layers.1.mlp.fc2_latent_norm.weight": ("F32", (d_lat,), _ones_jitter(rng, d_lat)),
        "model.decoder.layers.1.mlp.fc2_latent_proj.weight": ("F32", (H, d_lat), _rand_vec(rng, H * d_lat, 0.10)),
        "model.decoder.layers.1.mlp.shared_experts.linear_fc1.gate_proj.weight": ("F32", (d_sh, H), _rand_vec(rng, d_sh * H, 0.09)),
        "model.decoder.layers.1.mlp.shared_experts.linear_fc1.up_proj.weight": ("F32", (d_sh, H), _rand_vec(rng, d_sh * H, 0.09)),
        "model.decoder.layers.1.mlp.shared_experts.linear_fc2.weight": ("F32", (H, d_sh), _rand_vec(rng, H * d_sh, 0.09)),
        "model.decoder.layers.2.input_layernorm.weight": ("F32", (H,), _ones_jitter(rng, H)),
        "model.decoder.layers.2.self_attention.linear_q_down_proj.weight": ("F32", (r_q, H), _rand_vec(rng, r_q * H, 0.10)),
        "model.decoder.layers.2.self_attention.q_layernorm.weight": ("F32", (r_q,), _ones_jitter(rng, r_q)),
        "model.decoder.layers.2.self_attention.linear_q_up_proj.weight": ("F32", (n_h * d_q, r_q), _rand_vec(rng, n_h * d_q * r_q, 0.10)),
        "model.decoder.layers.2.self_attention.linear_kv_down_proj.weight": ("F32", (cfg.mla_kv_latent_elems, H), _rand_vec(rng, cfg.mla_kv_latent_elems * H, 0.10)),
        "model.decoder.layers.2.self_attention.kv_layernorm.weight": ("F32", (r_kv,), _ones_jitter(rng, r_kv)),
        "model.decoder.layers.2.self_attention.linear_kv_up_proj.weight": ("F32", (n_h * (d_nope + d_v), r_kv), _rand_vec(rng, n_h * (d_nope + d_v) * r_kv, 0.10)),
        "model.decoder.layers.2.self_attention.linear_proj.weight": ("F32", (H, n_h * d_v), _rand_vec(rng, H * n_h * d_v, 0.10)),
        "mtp.layers.0.eh_proj.weight": ("F32", (H, 2 * H), _rand_vec(rng, H * 2 * H, 0.05)),
    }
    for e_i in range(E_n):
        raw_tensors[f"model.decoder.layers.1.mlp.experts.{e_i}.linear_fc1.gate_proj.weight"] = (
            "F32", (d_int, d_lat), _rand_vec(rng, d_int * d_lat, 0.11),
        )
        raw_tensors[f"model.decoder.layers.1.mlp.experts.{e_i}.linear_fc1.up_proj.weight"] = (
            "F32", (d_int, d_lat), _rand_vec(rng, d_int * d_lat, 0.11),
        )
        raw_tensors[f"model.decoder.layers.1.mlp.experts.{e_i}.linear_fc2.weight"] = (
            "F32", (d_lat, d_int), _rand_vec(rng, d_lat * d_int, 0.11),
        )

    with tempfile.TemporaryDirectory(prefix="eka1_synth_") as td:
        td_path = Path(td)
        st_path = td_path / "model.safetensors"
        slqw_path = td_path / "silieka1_synth.slqw"

        _write_safetensors_raw(
            st_path,
            {k: (dt, sh, _f32_bytes(vals)) for k, (dt, sh, vals) in raw_tensors.items()},
        )

        st_hdr, _, _ = AD.read_safetensors_header(st_path)
        synth_inv = adapter.audit_checkpoint_inventory(st_hdr, require_mtp_present=True)
        AD.require(synth_inv["stripped_mtp_tensors"] == 1, "ERR_SYNTH_MTP", "expected 1 stripped MTP tensor")

        loaded_raw = AD.read_safetensors_subset_raw(st_path, sorted(k for k in st_hdr if k != "__metadata__"))
        packed_items: list[tuple[AD.TensorPlanEntry, bytes]] = []
        ref_f32_map: dict[str, list[float]] = {}
        for k in sorted(loaded_raw.keys()):
            meta, raw_b = loaded_raw[k]
            sh = tuple(int(d) for d in meta["shape"])
            ent = adapter.classify_tensor(k, sh, str(meta["dtype"]))
            if ent.placement == "STRIPPED":
                continue
            vals = _f32_from_bytes(raw_b, ent.num_params)
            ref_f32_map[k] = vals
            packed_b = AD.pack_tensor_by_codec(vals, str(ent.codec))
            AD.require(len(packed_b) == ent.packed_bytes, "ERR_PACKED_LEN", f"{k}: {len(packed_b)} != {ent.packed_bytes}")
            packed_items.append((ent, packed_b))

        write_res = AD.write_slqw5_eka1(slqw_path, adapter, packed_items, slug="silieka1_synth_v2")
        read_res = AD.read_and_verify_slqw5(slqw_path)
        read_stream = AD.read_and_verify_slqw5(slqw_path, return_payload=False, chunk_bytes=4096)
        AD.require(
            read_stream["payload"] is None
            and read_stream["archive_sha256"] == write_res["archive_sha256"]
            and read_stream["payload_sha256"] == write_res["payload_sha256"],
            "ERR_SLQW_STREAM",
            "streaming verify mismatch",
        )
        # Cross-verify shared codecs_ref.parse_slqw_header_py parses the archive cleanly
        hdr_ref = parse_slqw_header_py(AD.safe_read_bytes(slqw_path)[:SLQW_HEADER_BYTES])
        AD.require(
            hdr_ref["version"] == SLQW_VERSION_V5
            and hdr_ref["v5_ext"] == read_res["v5_ext"],
            "ERR_HDR_CROSS_PARSE",
            "codecs_ref header parser mismatch",
        )
        AD.require(read_res["v5_ext"]["family_id"] == 10, "ERR_V5_FAM", "expected family_id=10")
        AD.require(read_res["v5_ext"]["attn_mask"] == 0x25, "ERR_V5_MASK", "expected attn_mask=0x25")
        AD.require(read_res["v5_ext"]["global_head_dim"] == cfg.mla_kv_latent_elems, "ERR_V5_GHD", "bad global_head_dim")
        AD.require(read_res["manifest"]["mla_ext"]["global_kv_heads"] == 1, "ERR_MLA_KVH", "expected global_kv_heads=1")
        AD.require(read_res["manifest"]["mla_ext"]["rotary_interleaved"] is False, "ERR_MLA_ROPE_EXT", "expected False")
        AD.require(read_res["v5_ext"]["ssm_kind"] == SSM_KIND_IDS["mamba2"], "ERR_V5_SSM", "bad ssm_kind")
        synth_lme = read_res["manifest"]["latent_moe_ext"]
        AD.require(
            synth_lme["router_weight_upstream_dtype"] == "F32"
            and synth_lme["router_weight_promotion"] == "F32_to_FP32_RAW_exact_copy"
            and synth_lme["router_bias_upstream_dtype"] == "F32",
            "ERR_ROUTER_PROVENANCE_F32",
            f"write_slqw5_eka1 mislabeled F32 router provenance: {synth_lme}",
        )

        c11_native_verified = False
        if verify_c11:
            from sili_vertical.native_bridge import NativeEngine
            from sili_vertical.slqw4_native_runtime import Slqw5ArchiveLoader

            eng = NativeEngine()
            with Slqw5ArchiveLoader(slqw_path, engine=eng) as loader:
                rd = loader.routing_descriptor()
                AD.require(
                    rd["version"] == SLQW_VERSION_V5
                    and rd["v5_ext"]["family_id"] == 10
                    and rd["v5_ext"]["attn_mask"] == 0x25
                    and rd["v5_ext"]["global_head_dim"] == cfg.mla_kv_latent_elems
                    and rd["mla_ext"]["global_kv_heads"] == 1
                    and rd["mla_ext"]["compressed_kv_elems_per_tok_per_layer"] == cfg.mla_kv_latent_elems
                    and rd["tensor_count"] == len(packed_items),
                    "ERR_C11_LOADER",
                    f"C11 Slqw5ArchiveLoader mismatch: {rd}",
                )
            c11_native_verified = True

        # End-to-end: pack a mock EKA-1 checkpoint via v5_hf_packer.run_live_pack -> read_and_verify_slqw5 (+ C11 loader)
        packer_src = td_path / "packer_eka1_src"
        packer_src.mkdir()
        packer_out = td_path / "packer_eka1_out"
        packer_cfg = {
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
        AD.safe_atomic_write_bytes(packer_src / "config.json", AD.canonical_json_bytes(packer_cfg) + b"\n")
        mock_tok = {
            "version": "1.0",
            "added_tokens": [{"id": 0, "content": "<unk>", "special": True}],
            "model": {"type": "WordLevel", "vocab": {"<unk>": 0, "a": 1, "b": 2}, "unk_token": "<unk>"},
        }
        AD.safe_atomic_write_bytes(packer_src / "tokenizer.json", AD.canonical_json_bytes(mock_tok) + b"\n")
        rw_bf16 = b"".join(struct.pack("<f", v)[2:4] for v in _rand_vec(rng, 4 * 128, 0.15))
        _write_safetensors_raw(
            packer_src / "model.safetensors",
            {
                "model.embedding.word_embeddings.weight": ("F32", (64, 128), _f32_bytes(_rand_vec(rng, 64 * 128, 0.12))),
                "output_layer.weight": ("F32", (64, 128), _f32_bytes(_rand_vec(rng, 64 * 128, 0.10))),
                "model.decoder.layers.1.mlp.router.weight": ("BF16", (4, 128), rw_bf16),
                "model.decoder.layers.1.mlp.router.e_score_correction_bias": ("F32", (4,), _f32_bytes([0.01, -0.02, 0.03, -0.01])),
                "model.decoder.layers.1.mlp.experts.0.linear_fc2.weight": ("F32", (64, 64), _f32_bytes(_rand_vec(rng, 64 * 64, 0.11))),
                "model.decoder.layers.5.self_attention.linear_kv_down_proj.weight": ("F32", (320, 128), _f32_bytes(_rand_vec(rng, 320 * 128, 0.10))),
                "mtp.layers.0.eh_proj.weight": ("F32", (128, 256), _f32_bytes([0.01] * (128 * 256))),
            },
        )
        lp_res = run_live_pack(
            slug="silieka1_26b_v2",
            model_dir=packer_src,
            out_dir=packer_out,
            namespace="example-org",
            confirm_paid_run=True,
            prefer_torch=False,
            env={"HF_JOB_ID": "job-eka1-adapter-e2e"},
        )
        packer_slqw = packer_out / "silieka1_26b_v2.slqw"
        packer_ver = AD.read_and_verify_slqw5(packer_slqw)
        p_man = packer_ver["manifest"]
        AD.require(
            lp_res["stripped_tensors"] == 1
            and lp_res["tensor_count"] == 6
            and packer_ver["v5_ext"]["family_id"] == 10
            and packer_ver["v5_ext"]["attn_mask"] == 0x25
            and packer_ver["v5_ext"]["global_head_dim"] == 320
            and p_man["mla_ext"]["compressed_kv_elems_per_tok_per_layer"] == 320
            and p_man["codec_histogram"] == {"D4_SHIFT256_H64": 1, "E8_H64": 2, "FP32_RAW": 2, "MXFP8_G32": 1}
            and p_man["header_contract"] == AD.HEADER_ABI_CONTRACT
            and p_man["latent_moe_ext"]["router_weight_upstream_dtype"] == "BF16"
            and p_man["latent_moe_ext"]["router_weight_promotion"] == "BF16_to_FP32_RAW_lossless_upcast",
            "ERR_PACKER_E2E_CONTRACT",
            f"packer->verifier mismatch: {p_man}",
        )
        if verify_c11:
            with Slqw5ArchiveLoader(packer_slqw, engine=eng) as p_ldr:
                prd = p_ldr.routing_descriptor()
                AD.require(
                    prd["v5_ext"]["family_id"] == 10
                    and prd["mla_ext"]["compressed_kv_elems_per_tok_per_layer"] == 320
                    and prd["header_contract"] == AD.HEADER_ABI_CONTRACT
                    and prd["tensor_count"] == 6,
                    "ERR_PACKER_E2E_C11",
                    f"packer->C11 loader mismatch: {prd}",
                )

        # Dequantize all tensors & verify Stage-2 SQNR Gate across every active codec & every tensor
        payload = read_res["payload"]
        AD.require(payload is not None, "ERR_PAYLOAD_NONE", "missing payload bytes")
        deq_map: dict[str, list[float]] = {}
        per_tensor_sqnr: list[dict[str, Any]] = []
        for tmeta in read_res["manifest"]["tensors"]:
            tname = str(tmeta["name"])
            cname = str(tmeta["codec"])
            off = int(tmeta["offset"])
            nb = int(tmeta["nbytes"])
            elems = 1
            for d in tmeta["shape"]:
                elems *= int(d)
            rec = AD.unpack_tensor_by_codec(payload[off : off + nb], cname, elems)
            deq_map[tname] = rec
            sq = AD.compute_sqnr_db(ref_f32_map[tname], rec)
            per_tensor_sqnr.append({"name": tname, "codec": cname, "sqnr_db": round(sq, 4)})

        sq_vals = [item["sqnr_db"] for item in per_tensor_sqnr]
        stage2_gate = AD.evaluate_stage2_sqnr_gate(
            {
                "status": "VERIFIED",
                "tensors_verified_count": len(per_tensor_sqnr),
                "min_sqnr_db": round(min(sq_vals), 4),
                "mean_sqnr_db": round(sum(sq_vals) / float(len(sq_vals)), 4),
                "per_tensor": per_tensor_sqnr,
            },
            codec_histogram=read_res["manifest"]["codec_histogram"],
            expected_tensor_names=set(deq_map.keys()),
        )
        AD.require(stage2_gate["passed"] is True, "ERR_S2_GATE", "Stage-2 SQNR gate failed")
        AD.require(stage2_gate["tensors_checked"] == len(packed_items), "ERR_S2_CNT", "Stage-2 count mismatch")
        AD.require(
            stage2_gate["codecs_covered"] == ["D4_SHIFT256_H64", "E8_H64", "FP32_RAW", "MXFP8_G32"],
            "ERR_S2_CODECS",
            f"expected all 4 codecs, got {stage2_gate['codecs_covered']}",
        )

        # RoPE verification: BOTH rotary_interleaved=False (half-split) and True (interleaved)
        cos_t, sin_t = AD.yarn_cos_sin_table(
            cfg.qk_rope_head_dim, 16,
            base=float(Fraction(cfg.rope_theta_num, cfg.rope_theta_den)),
            scaling_factor=float(cfg.yarn_factor),
            orig_max_pos=cfg.yarn_orig_max_pos,
        )
        probe_q = [float((i * 11 - 19) % 23 - 11) * 0.13 for i in range(cfg.qk_rope_head_dim)]
        probe_k = [float((i * 7 + 5) % 19 - 9) * 0.17 for i in range(cfg.qk_rope_head_dim)]
        half_r = cfg.qk_rope_head_dim // 2

        q_half = AD.apply_megatron_mla_rope(probe_q, cos_t[3], sin_t[3], rotary_interleaved=False)
        q_intlv = AD.apply_megatron_mla_rope(probe_q, cos_t[3], sin_t[3], rotary_interleaved=True)
        # pos=0 MUST act as exact scalar identity (emb_scale * v) for BOTH half-split and interleaved modes
        for r_mode0 in (False, True):
            q0 = AD.apply_megatron_mla_rope(probe_q, cos_t[0], sin_t[0], rotary_interleaved=r_mode0)
            exp0 = [v * cos_t[0][0] for v in probe_q]
            id_err0 = max(abs(a - b) for a, b in zip(q0, exp0))
            AD.require(id_err0 < 1e-12, "ERR_ROPE_POS0_IDENTITY", f"mode={r_mode0} pos=0 err={id_err0}")
        exp_half = (
            [probe_q[i] * cos_t[3][i] - probe_q[half_r + i] * sin_t[3][i] for i in range(half_r)]
            + [probe_q[half_r + i] * cos_t[3][i] + probe_q[i] * sin_t[3][i] for i in range(half_r)]
        )
        exp_intlv = [0.0] * cfg.qk_rope_head_dim
        for i in range(half_r):
            exp_intlv[2 * i] = probe_q[2 * i] * cos_t[3][i] - probe_q[2 * i + 1] * sin_t[3][i]
            exp_intlv[2 * i + 1] = probe_q[2 * i + 1] * cos_t[3][i] + probe_q[2 * i] * sin_t[3][i]
        rope_half_err = max(abs(a - b) for a, b in zip(q_half, exp_half))
        rope_intlv_err = max(abs(a - b) for a, b in zip(q_intlv, exp_intlv))
        rope_mode_diff = max(abs(a - b) for a, b in zip(q_half, q_intlv))
        AD.require(rope_half_err < 1e-12, "ERR_ROPE_HALF_MATH", f"half-split err {rope_half_err}")
        AD.require(rope_intlv_err < 1e-12, "ERR_ROPE_INTLV_MATH", f"interleaved err {rope_intlv_err}")
        AD.require(rope_mode_diff > 1e-2, "ERR_ROPE_DEAD_BRANCH", f"False vs True diff {rope_mode_diff}")
        for r_mode in (False, True):
            d_2_5 = sum(
                a * b for a, b in zip(
                    AD.apply_megatron_mla_rope(probe_q, cos_t[2], sin_t[2], rotary_interleaved=r_mode),
                    AD.apply_megatron_mla_rope(probe_k, cos_t[5], sin_t[5], rotary_interleaved=r_mode),
                )
            )
            d_9_12 = sum(
                a * b for a, b in zip(
                    AD.apply_megatron_mla_rope(probe_q, cos_t[9], sin_t[9], rotary_interleaved=r_mode),
                    AD.apply_megatron_mla_rope(probe_k, cos_t[12], sin_t[12], rotary_interleaved=r_mode),
                )
            )
            AD.require(abs(d_2_5 - d_9_12) < 1e-11, "ERR_ROPE_REL_INV", f"rel pos invariance drift {abs(d_2_5 - d_9_12)}")

        # Forward 1: A3-MLA absorbed == unabsorbed == independent per-head reference for BOTH RoPE modes
        hidden_seq = [_rand_vec(rng, H, 0.7) for _ in range(4)]
        mla_prefix = "model.decoder.layers.2."
        mla_ref_w = {k[len(mla_prefix):]: v for k, v in ref_f32_map.items() if k.startswith(mla_prefix)}
        mla_deq_w = {k[len(mla_prefix):]: v for k, v in deq_map.items() if k.startswith(mla_prefix)}

        out_unabs, _ = AD.mla_forward_reference(hidden_seq, mla_ref_w, cfg, absorbed_kv_cache=False)
        out_abs, abs_stats = AD.mla_forward_reference(hidden_seq, mla_ref_w, cfg, absorbed_kv_cache=True)
        max_abs_diff = max(abs(a - b) for a, b in zip(_flatten(out_unabs), _flatten(out_abs)))
        AD.require(max_abs_diff < 1e-5, "ERR_MLA_ABSORB_DRIFT", f"absorbed vs unabsorbed diff {max_abs_diff}")
        AD.require(abs_stats["rotary_interleaved"] is False, "ERR_MLA_ROPE_STAT", "expected rotary_interleaved=False")

        cfg_intlv = _make_scaled_eka1_config(rotary_interleaved=True)
        out_unabs_i, _ = AD.mla_forward_reference(hidden_seq, mla_ref_w, cfg_intlv, absorbed_kv_cache=False)
        out_abs_i, abs_stats_i = AD.mla_forward_reference(hidden_seq, mla_ref_w, cfg_intlv, absorbed_kv_cache=True)
        max_abs_diff_intlv = max(abs(a - b) for a, b in zip(_flatten(out_unabs_i), _flatten(out_abs_i)))
        mla_rope_mode_out_diff = max(abs(a - b) for a, b in zip(_flatten(out_abs), _flatten(out_abs_i)))
        AD.require(max_abs_diff_intlv < 1e-5, "ERR_MLA_ABSORB_INTLV", f"interleaved absorbed diff {max_abs_diff_intlv}")
        AD.require(abs_stats_i["rotary_interleaved"] is True, "ERR_MLA_ROPE_STAT_I", "expected rotary_interleaved=True")
        AD.require(mla_rope_mode_out_diff > 1e-4, "ERR_MLA_ROPE_DEAD", f"MLA output identical across modes: {mla_rope_mode_out_diff}")

        # Independent explicit per-head score reference verified for BOTH False and True RoPE modes
        ind_outs_half = _independent_mla_reference(hidden_seq, mla_ref_w, cfg, cos_t, sin_t, rotary_interleaved=False)
        ind_outs_intlv = _independent_mla_reference(hidden_seq, mla_ref_w, cfg_intlv, cos_t, sin_t, rotary_interleaved=True)
        ind_mla_diff_half = max(abs(a - b) for a, b in zip(_flatten(ind_outs_half), _flatten(out_abs)))
        ind_mla_diff_intlv = max(abs(a - b) for a, b in zip(_flatten(ind_outs_intlv), _flatten(out_abs_i)))
        AD.require(ind_mla_diff_half < 1e-5, "ERR_IND_MLA_HALF", f"independent half-split MLA diff {ind_mla_diff_half}")
        AD.require(ind_mla_diff_intlv < 1e-5, "ERR_IND_MLA_INTLV", f"independent interleaved MLA diff {ind_mla_diff_intlv}")

        out_abs_nvfp4, nvfp4_stats = AD.mla_forward_reference(
            hidden_seq, mla_ref_w, cfg, absorbed_kv_cache=True, quantize_kv_nvfp4=True,
        )
        mla_nvfp4_cos = _cosine_similarity(_flatten(out_abs), _flatten(out_abs_nvfp4))
        AD.require(mla_nvfp4_cos > 0.99, "ERR_MLA_NVFP4_COS", f"NVFP4 KV cosine {mla_nvfp4_cos} <= 0.99")
        AD.require(nvfp4_stats["nvfp4_kv_min_sqnr_db"] > 12.0, "ERR_MLA_NVFP4_SQNR", "low NVFP4 KV SQNR")

        out_deq_mla, _ = AD.mla_forward_reference(hidden_seq, mla_deq_w, cfg, absorbed_kv_cache=True)
        mla_slqw5_cos = _cosine_similarity(_flatten(out_abs), _flatten(out_deq_mla))
        AD.require(mla_slqw5_cos > 0.95, "ERR_MLA_SLQW5_COS", f"dequant MLA cosine {mla_slqw5_cos} <= 0.95")

        # Forward 2: LatentMoE exact routing parity (FP32 router) + forward cosine
        moe_prefix = "model.decoder.layers.1."
        moe_ref_w = {k[len(moe_prefix):]: v for k, v in ref_f32_map.items() if k.startswith(moe_prefix)}
        moe_deq_w = {k[len(moe_prefix):]: v for k, v in deq_map.items() if k.startswith(moe_prefix)}
        out_moe_ref, moe_ref_stats = AD.latent_moe_forward_reference(hidden_seq, moe_ref_w, cfg)
        out_moe_deq, moe_deq_stats = AD.latent_moe_forward_reference(hidden_seq, moe_deq_w, cfg)
        AD.require(
            moe_ref_stats["selected_experts"] == moe_deq_stats["selected_experts"],
            "ERR_ROUTER_DRIFT",
            "FP32-protected router selected different experts after .slqw v5 roundtrip",
        )
        moe_slqw5_cos = _cosine_similarity(_flatten(out_moe_ref), _flatten(out_moe_deq))
        AD.require(moe_slqw5_cos > 0.80, "ERR_MOE_SLQW5_COS", f"dequant LatentMoE cosine {moe_slqw5_cos} <= 0.80")

        # Forward 3: Mamba-2 split in_proj/conv1d assembly via mamba2_concat_split_weights + SSM step parity
        m2_prefix = "model.decoder.layers.0."
        m2_deq_w = {k[len(m2_prefix):]: v for k, v in deq_map.items() if k.startswith(m2_prefix)}
        m2_concat = AD.mamba2_concat_split_weights(m2_deq_w, cfg)
        x_m2 = AD._rmsnorm_vec(hidden_seq[0], m2_deq_w["mixer.in_proj.layer_norm_weight"], eps=1e-5)
        z_s = AD._matvec(m2_deq_w["mixer.in_proj.weight.z"], d_in, H, x_m2)
        x_s = AD._matvec(m2_deq_w["mixer.in_proj.weight.x"], d_in, H, x_m2)
        b_s = AD._matvec(m2_deq_w["mixer.in_proj.weight.B"], d_bc, H, x_m2)
        c_s = AD._matvec(m2_deq_w["mixer.in_proj.weight.C"], d_bc, H, x_m2)
        dt_s = AD._matvec(m2_deq_w["mixer.in_proj.weight.dt"], m_h, H, x_m2)
        proj_cat = AD._matvec(m2_concat["in_proj"], cfg.mamba_in_proj_dim, H, x_m2)
        m2_proj_diff = max(abs(a - b) for a, b in zip(proj_cat, z_s + x_s + b_s + c_s + dt_s))
        AD.require(m2_proj_diff < 1e-12, "ERR_M2_SPLIT_PROJ", f"Mamba-2 split vs concat diff {m2_proj_diff}")
        # Negative order check: swapping B and C breaks projection equivalence (> 1e-2)
        w_swapped = dict(m2_deq_w)
        w_swapped["mixer.in_proj.weight.B"] = m2_deq_w["mixer.in_proj.weight.C"]
        w_swapped["mixer.in_proj.weight.C"] = m2_deq_w["mixer.in_proj.weight.B"]
        proj_swapped = AD._matvec(AD.mamba2_concat_split_weights(w_swapped, cfg)["in_proj"], cfg.mamba_in_proj_dim, H, x_m2)
        m2_swap_diff = max(abs(a - b) for a, b in zip(proj_cat, proj_swapped))
        AD.require(m2_swap_diff > 1e-2, "ERR_M2_SWAP_NOT_DETECTED", f"swapped B/C diff {m2_swap_diff} too small")

        conv_w_cat = m2_concat["conv1d_weight"]
        conv_b_cat = m2_concat["conv1d_bias"]
        xbc_cat = proj_cat[d_in : d_in + cfg.mamba_conv_channels]
        xbc_conv_cat = [AD._silu(xbc_cat[i] * conv_w_cat[i * k_c + (k_c - 1)] + conv_b_cat[i]) for i in range(cfg.mamba_conv_channels)]
        x_c_s = [AD._silu(x_s[i] * m2_deq_w["mixer.conv1d.weight.x"][i * k_c + (k_c - 1)] + m2_deq_w["mixer.conv1d.bias.x"][i]) for i in range(d_in)]
        b_c_s = [AD._silu(b_s[i] * m2_deq_w["mixer.conv1d.weight.B"][i * k_c + (k_c - 1)] + m2_deq_w["mixer.conv1d.bias.B"][i]) for i in range(d_bc)]
        c_c_s = [AD._silu(c_s[i] * m2_deq_w["mixer.conv1d.weight.C"][i * k_c + (k_c - 1)] + m2_deq_w["mixer.conv1d.bias.C"][i]) for i in range(d_bc)]
        m2_conv_diff = max(abs(a - b) for a, b in zip(xbc_conv_cat, x_c_s + b_c_s + c_c_s))
        AD.require(m2_conv_diff < 1e-12, "ERR_M2_CONV_DIFF", f"Mamba-2 conv1d split diff {m2_conv_diff}")
        dt0 = math.log1p(math.exp(dt_s[0] + m2_deq_w["mixer.dt_bias"][0]))
        p_dim = cfg.mamba_head_dim
        s_dim = cfg.mamba_state_dim
        y_split_h0 = [
            sum(c_c_s[n] * (dt0 * b_c_s[n] * x_c_s[p]) for n in range(s_dim)) + m2_deq_w["mixer.D"][0] * x_c_s[p]
            for p in range(p_dim)
        ]
        y_cat_h0 = [
            sum(xbc_conv_cat[d_in + d_bc + n] * (dt0 * xbc_conv_cat[d_in + n] * xbc_conv_cat[p]) for n in range(s_dim))
            + m2_deq_w["mixer.D"][0] * xbc_conv_cat[p]
            for p in range(p_dim)
        ]
        m2_ssm_diff = max(abs(a - b) for a, b in zip(y_split_h0, y_cat_h0))
        AD.require(m2_ssm_diff < 1e-12, "ERR_M2_SSM_DIFF", f"Mamba-2 SSM step diff {m2_ssm_diff}")

        # Golden-vector codec wire parity against codecs_ref
        g_vec64 = [((i * 17 - 53) % 29 - 14) * 0.037 for i in range(64)]
        g_vec16 = [((i * 7 - 5) % 13 - 6) * 0.25 for i in range(16)]
        e8_golden_hex = "21efdfed002100e000e684a88cec84208ce8cc68c46444e0cca440a8402448a048"
        d4_ref_golden_hex = "275a4675c98eb720846269625e80847a48"
        nvfp4_golden_hex = "e4d5c6a6072f4e5e"
        AD.require(AD.pack_e8_h64_block(g_vec64).hex() == e8_golden_hex, "ERR_GOLDEN_E8", "E8 golden pack mismatch")
        d4_unp_ref = AD.unpack_d4_shift256_h64_block(bytes.fromhex(d4_ref_golden_hex))
        AD.require(
            max(abs(a - b) for a, b in zip(d4_unp_ref[:4], (-0.29296875, -0.05859375, -0.234375, 0.3515625))) == 0.0,
            "ERR_GOLDEN_D4",
            "D4_SHIFT256_H64 cross-unpack mismatch",
        )
        nv_p, nv_sc = AD.nvfp4_pack_16(g_vec16)
        AD.require(nv_p.hex() == nvfp4_golden_hex and nv_sc == 0x68, "ERR_GOLDEN_NVFP4", "NVFP4 golden pack mismatch")
        nv_u = AD.nvfp4_unpack_16(nv_p, nv_sc)
        AD.require(
            max(abs(a - b) for a, b in zip(nv_u[:4], (0.5, -1.0, 0.75, -0.75))) == 0.0,
            "ERR_GOLDEN_NVFP4_U",
            "NVFP4 golden unpack mismatch",
        )

        by_codec_min: dict[str, float] = {}
        for item in per_tensor_sqnr:
            cn = item["codec"]
            by_codec_min[cn] = min(by_codec_min.get(cn, 999.0), item["sqnr_db"])

        return {
            "archive_sha256": read_res["archive_sha256"],
            "payload_sha256": read_res["payload_sha256"],
            "archive_bytes": read_res["file_bytes"],
            "streaming_verify_bit_exact": True,
            "c11_native_loader_verified": c11_native_verified,
            "packer_to_verifier_e2e_verified": True,
            "packer_e2e_archive_sha256": packer_ver["archive_sha256"],
            "backbone_tensors_packed": len(packed_items),
            "stripped_mtp_tensors": synth_inv["stripped_mtp_tensors"],
            "codec_histogram": read_res["manifest"]["codec_histogram"],
            "stage2_sqnr_gate": stage2_gate,
            "min_sqnr_by_codec_db": {k: round(v, 4) for k, v in sorted(by_codec_min.items())},
            "rope_half_split_exact_err_lt_1e12": rope_half_err < 1e-12,
            "rope_interleaved_exact_err_lt_1e12": rope_intlv_err < 1e-12,
            "rope_false_vs_true_max_diff": round(rope_mode_diff, 6),
            "mla_absorbed_vs_unabsorbed_half_lt_1e5": max_abs_diff < 1e-5,
            "mla_absorbed_vs_unabsorbed_intlv_lt_1e5": max_abs_diff_intlv < 1e-5,
            "mla_independent_ref_half_lt_1e5": ind_mla_diff_half < 1e-5,
            "mla_independent_ref_intlv_lt_1e5": ind_mla_diff_intlv < 1e-5,
            "mla_rope_mode_output_max_diff": round(mla_rope_mode_out_diff, 6),
            "mla_cached_elems_per_tok": abs_stats["cached_elems_per_tok"],
            "mla_nvfp4_kv_min_sqnr_db": nvfp4_stats["nvfp4_kv_min_sqnr_db"],
            "mla_nvfp4_kv_cosine": round(mla_nvfp4_cos, 6),
            "mla_slqw5_dequant_cosine": round(mla_slqw5_cos, 6),
            "latent_moe_slqw5_dequant_cosine": round(moe_slqw5_cos, 6),
            "mamba2_concat_shapes": {
                "in_proj_shape": m2_concat["in_proj_shape"],
                "conv1d_weight_shape": m2_concat["conv1d_weight_shape"],
                "conv1d_bias_shape": m2_concat["conv1d_bias_shape"],
                "in_proj_segments": m2_concat["in_proj_segments"],
                "conv1d_segments": m2_concat["conv1d_segments"],
            },
            "mamba2_split_ssm_step_lt_1e12": m2_ssm_diff < 1e-12,
            "mamba2_swap_order_detected": m2_swap_diff > 1e-2,
            "codecs_ref_golden_vectors_verified": True,
        }


# ---------------------------------------------------------------------------
# Suite 4: Bidirectional CrossShardScaleResolver Verification
# ---------------------------------------------------------------------------

def run_suite4_cross_shard_resolver() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="eka1_xshard_") as td:
        td_path = Path(td)
        s1 = td_path / "model-00001-of-00002.safetensors"
        s2 = td_path / "model-00002-of-00002.safetensors"

        k_wa = "model.decoder.layers.5.self_attention.linear_q_down_proj.weight"
        k_wa_sc = f"{k_wa}_scale_inv"
        k_wb = "model.decoder.layers.1.mlp.experts.0.linear_fc2.weight_blocks"
        k_wb_sc = "model.decoder.layers.1.mlp.experts.0.linear_fc2.weight_scales"

        _write_safetensors_raw(s1, {
            k_wa: ("F8_E4M3", (64, 64), bytes([0x38] * (64 * 64))),
            k_wb_sc: ("U8", (64, 2), bytes([127] * (64 * 2))),
        })
        _write_safetensors_raw(s2, {
            k_wa_sc: ("F32", (1, 1), _f32_bytes([0.25])),
            k_wb: ("U8", (64, 32), bytes([0x11] * (64 * 32))),
        })

        weight_map = {k_wa: s1.name, k_wb_sc: s1.name, k_wa_sc: s2.name, k_wb: s2.name}
        shard_paths = {s1.name: s1, s2.name: s2}

        def _fetcher(sf_name: str) -> tuple[Path, Path | None]:
            return shard_paths[sf_name], None

        resolver = AD.CrossShardScaleResolver(weight_map, shard_fetcher=_fetcher)
        AD.require(len(resolver.deferred_cross_shard_aux) == 2, "ERR_XS_COUNT", "expected 2 deferred cross-shard scales")

        hdr1, _, _ = AD.read_safetensors_header(s1)
        prefetched = resolver.prefetch_from_local_shard(s1, sorted(hdr1.keys()))
        AD.require(prefetched == [k_wb_sc], "ERR_XS_PREFETCH", f"expected [{k_wb_sc}], got {prefetched}")
        ext1 = resolver.fetch_companions([k_wa_sc])
        AD.require(k_wa_sc in ext1 and _f32_from_bytes(ext1[k_wa_sc][1], 1) == [0.25], "ERR_XS_FETCH", "bad k_wa_sc")
        resolver.mark_consumed(k_wa_sc)

        ext2 = resolver.fetch_companions([k_wb_sc])
        AD.require(k_wb_sc in ext2 and len(ext2[k_wb_sc][1]) == 128, "ERR_XS_MEM", "bad k_wb_sc")
        resolver.mark_consumed(k_wb_sc)

        resolver.verify_all_consumed()
        AD.require(resolver.resolved_cross_shard_count == 2, "ERR_XS_RESOLVED", "expected 2 resolved")
        AD.require(
            resolver.aux_shard_fetch_count == {s2.name: 1},
            "ERR_XS_FETCH_CNT",
            f"expected zero re-fetch of shard 1, got {resolver.aux_shard_fetch_count}",
        )

        # Same-shard companion scale fail-closed guard
        k_same = "model.decoder.layers.5.self_attention.linear_proj.weight"
        k_same_sc = f"{k_same}_scale_inv"
        r_same = AD.CrossShardScaleResolver({k_same: s1.name, k_same_sc: s1.name})
        AD.require(len(r_same.same_shard_aux) == 1, "ERR_SAME_CNT", "expected 1 same-shard scale")
        ok_uncons, c_uncons = _expect_error(r_same.verify_all_consumed, ("UNCONSUMED_WEIGHT_SCALE",))
        AD.require(ok_uncons, "ERR_SAME_FAILCLOSED", f"unconsumed same-shard scale not caught: {c_uncons}")
        r_same.mark_consumed(k_same_sc)
        r_same.verify_all_consumed()

        return {
            "bidirectional_resolved_count": resolver.resolved_cross_shard_count,
            "aux_shard_fetch_count": dict(sorted(resolver.aux_shard_fetch_count.items())),
            "zero_refetch_on_scale_first_direction": True,
            "same_shard_scale_guard_verified": True,
        }


# ---------------------------------------------------------------------------
# Suite 5: Domain-Valid Fail-Closed Negative Controls (22/22 Catches)
# ---------------------------------------------------------------------------

def run_suite5_negative_controls(
    adapter: AD.Eka1MLALatentMoEAdapter,
    real_hdr: Mapping[str, Any],
) -> dict[str, Any]:
    controls: dict[str, dict[str, Any]] = {}

    # 1. Misaligned MLA dims
    ok1a, c1a = _expect_error(
        lambda: adapter.classify_tensor(
            "model.decoder.layers.5.self_attention.linear_kv_down_proj.weight", (300, 2688), "BF16",
        ),
        ("ERR_MLA_DIM_MISMATCH",),
    )
    ok1b, c1b = _expect_error(
        lambda: AD.Eka1MLALatentMoEAdapter(AD.Eka1ArchConfig(kv_lora_rank=250)),
        ("ERR_H64_MISALIGNED", "ERR_MLA_DIM_MISMATCH"),
    )
    controls["nc_01_misaligned_mla_dim"] = {"passed": ok1a and ok1b, "codes": [c1a, c1b]}

    # 2. Missing LatentMoE fc2_latent_proj
    broken_hdr = {k: v for k, v in real_hdr.items() if k != "model.decoder.layers.1.mlp.fc2_latent_proj.weight"}
    ok2, c2 = _expect_error(
        lambda: adapter.audit_checkpoint_inventory(broken_hdr),
        ("ERR_LATENT_MOE_MISSING_PROJ",),
    )
    controls["nc_02_missing_latent_moe_proj"] = {"passed": ok2, "code": c2}

    # 3. Router & norm under-quantization rejected
    ok3a, c3a = _expect_error(
        lambda: AD.Eka1MLALatentMoEAdapter(adapter.cfg, router_codec="D4_SHIFT256_H64"),
        ("ERR_ROUTER_UNDERQUANTIZED",),
    )
    ok3b, c3b = _expect_error(
        lambda: adapter.classify_tensor(
            "model.decoder.layers.1.mlp.router.weight", (128, 2688), "BF16",
            router_codec_override="E8_H64",
        ),
        ("ERR_ROUTER_UNDERQUANTIZED",),
    )
    ok3c, c3c = _expect_error(
        lambda: adapter.classify_tensor(
            "model.decoder.layers.1.mlp.fc1_latent_norm.weight", (1344,), "BF16",
            norm_codec_override="E8_H64",
        ),
        ("ERR_NORM_UNDERQUANTIZED",),
    )
    controls["nc_03_router_and_norm_underquantized"] = {"passed": ok3a and ok3b and ok3c, "codes": [c3a, c3b, c3c]}

    # 4. VRAM overflow (> 7.7 GiB usable cap)
    ok4a, c4a = _expect_error(
        lambda: adapter.compute_exact_vram_budget(
            ctx_tokens=65536, kv_mode="nvfp4", simulate_uncompressed_mha_kv=True, enforce_fit=True,
        ),
        ("ERR_VRAM_EXCEEDS_8GIB",),
    )
    ok4b, c4b = _expect_error(
        lambda: adapter.compute_exact_vram_budget(
            ctx_tokens=1048576, kv_mode="nvfp4", enforce_fit=True,
        ),
        ("ERR_VRAM_EXCEEDS_8GIB",),
    )
    controls["nc_04_vram_overflow_8gib"] = {"passed": ok4a and ok4b, "codes": [c4a, c4b]}

    # 5. Unconsumed cross-shard companion scale
    def _unconsumed_xs() -> None:
        r = AD.CrossShardScaleResolver({
            "model.decoder.layers.5.self_attention.linear_proj.weight": "s1.safetensors",
            "model.decoder.layers.5.self_attention.linear_proj.weight_scale_inv": "s2.safetensors",
        })
        r.verify_all_consumed()

    ok5, c5 = _expect_error(_unconsumed_xs, ("UNCONSUMED_WEIGHT_SCALE",))
    controls["nc_05_unconsumed_cross_shard_scale"] = {"passed": ok5, "code": c5}

    # 6. Corrupted `.slqw v5` payload byte caught by CRC-32
    def _corrupt_slqw() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_crc_") as td:
            p = Path(td) / "corrupt.slqw"
            ent = adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "BF16")
            raw = AD.pack_tensor_by_codec([1.0] * 2688, "FP32_RAW")
            AD.write_slqw5_eka1(p, adapter, [(ent, raw)])
            blob = bytearray(AD.safe_read_bytes(p))
            blob[-1] ^= 0xFF
            AD.safe_atomic_write_bytes(p, bytes(blob))
            AD.read_and_verify_slqw5(p)

    ok6, c6 = _expect_error(_corrupt_slqw, ("SLQW_BAD_CRC32",))
    controls["nc_06_slqw5_corrupted_payload_crc"] = {"passed": ok6, "code": c6}

    # 7. Stage-2 SQNR gate rejects below-floor tensor
    ok7, c7 = _expect_error(
        lambda: AD.evaluate_stage2_sqnr_gate(
            {
                "status": "VERIFIED",
                "tensors_verified_count": 1,
                "per_tensor": [{"name": "exp0", "codec": "D4_SHIFT256_H64", "sqnr_db": 4.5}],
            },
            codec_histogram={"D4_SHIFT256_H64": 1},
        ),
        ("STAGE2_SQNR_BELOW_THRESHOLD",),
    )
    controls["nc_07_stage2_sqnr_below_floor"] = {"passed": ok7, "code": c7}

    # 8. Banned operator rejected
    ok8, c8 = _expect_error(
        lambda: AD.validate_no_banned_operators(["A3_MLA_320Elem", "QSI_MOE_ROUTER"]),
        ("BANNED_OPERATOR",),
    )
    controls["nc_08_banned_operator_rejected"] = {"passed": ok8, "code": c8}

    def _write_crafted_slqw5(
        out_p: Path,
        *,
        manifest_mutator: Any = None,
        hdr_v5_override: Mapping[str, int] | None = None,
        num_layers_override: int | None = None,
    ) -> None:
        ent = adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "BF16")
        raw = AD.pack_tensor_by_codec([1.0] * 2688, "FP32_RAW")
        AD.write_slqw5_eka1(out_p, adapter, [(ent, raw)])
        blob = AD.safe_read_bytes(out_p)
        unpacked = list(AD._SLQW5_HDR_STRUCT.unpack_from(blob, 0))
        m_off, m_len, p_off, p_len = unpacked[21], unpacked[22], unpacked[23], unpacked[24]
        manifest_obj = AD.load_json_strict_bytes(blob[m_off : m_off + m_len])
        payload_b = blob[p_off : p_off + p_len]
        if manifest_mutator is not None:
            manifest_mutator(manifest_obj)
        if num_layers_override is not None:
            unpacked[5] = num_layers_override
        if hdr_v5_override is not None:
            idx_map = {
                "family_id": 30, "attn_mask": 31, "ssm_kind": 32, "ffn_act": 33,
                "n_global_attn_layers": 34, "n_ssm_layers": 35, "swa_window": 36, "global_head_dim": 37,
            }
            for hk, hv in hdr_v5_override.items():
                unpacked[idx_map[hk]] = hv
        m_raw = AD.canonical_json_bytes(manifest_obj)
        new_m_len = len(m_raw)
        new_p_off = ((SLQW_HEADER_BYTES + new_m_len + 63) // 64) * 64
        pad = b"\x00" * (new_p_off - (SLQW_HEADER_BYTES + new_m_len))
        m_crc = zlib.crc32(m_raw) & 0xFFFFFFFF
        p_crc = zlib.crc32(payload_b) & 0xFFFFFFFF
        p_sha = hashlib.sha256(payload_b).digest()
        iris_step = AD.iris_fmix32_py(p_crc ^ m_crc)
        iris_full = AD.iris_fmix32_py(iris_step ^ len(payload_b))
        unpacked[21], unpacked[22], unpacked[23], unpacked[24] = SLQW_HEADER_BYTES, new_m_len, new_p_off, len(payload_b)
        unpacked[25], unpacked[26], unpacked[27], unpacked[28], unpacked[29] = p_crc, iris_step, iris_full, m_crc, p_sha
        new_hdr = AD._SLQW5_HDR_STRUCT.pack(*unpacked)
        AD.safe_atomic_write_bytes(out_p, new_hdr + m_raw + pad + payload_b)

    # 9. MLA stride=192 and attn_mask=33 (missing K_EQ_V) fail closed
    def _bad_ghd() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_ghd_") as td:
            p = Path(td) / "bad_ghd.slqw"
            _write_crafted_slqw5(
                p,
                manifest_mutator=lambda m: m["v5_ext"].update({"global_head_dim": 192}),
                hdr_v5_override={"global_head_dim": 192},
            )
            AD.read_and_verify_slqw5(p)

    def _bad_mask() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_msk_") as td:
            p = Path(td) / "bad_mask.slqw"
            _write_crafted_slqw5(
                p,
                manifest_mutator=lambda m: m["v5_ext"].update({"attn_mask": 33}),
                hdr_v5_override={"attn_mask": 33},
            )
            AD.read_and_verify_slqw5(p)

    ok9a, c9a = _expect_error(_bad_ghd, ("SLQW_BAD_MLA_CONTRACT",))
    ok9b, c9b = _expect_error(_bad_mask, ("SLQW_BAD_MLA_CONTRACT", "SLQW5_BAD_ATTN_MASK"))
    controls["nc_09_mla_stride_192_and_mask_33_rejected"] = {"passed": ok9a and ok9b, "codes": [c9a, c9b]}

    # 10. Non-bool rotary_interleaved fails closed
    ok10a, c10a = _expect_error(
        lambda: AD.apply_megatron_mla_rope([1.0, 2.0, 3.0, 4.0], [1.0] * 4, [0.0] * 4, rotary_interleaved="false"),  # type: ignore[arg-type]
        ("ERR_BAD_CONFIG",),
    )
    ok10b, c10b = _expect_error(
        lambda: AD.Eka1ArchConfig(rotary_interleaved="false").validate(),  # type: ignore[arg-type]
        ("ERR_CONFIG_TYPE",),
    )
    controls["nc_10_rope_nonbool_rejected"] = {"passed": ok10a and ok10b, "codes": [c10a, c10b]}

    # 11. Valid-CRC/SHA/IRIS archive with spoofed manifest v5_ext, OOB offset, bad nbytes, overlap, or bad schema fails closed
    def _v5_ext_drift() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_v5d_") as td:
            p = Path(td) / "v5_drift.slqw"
            _write_crafted_slqw5(p, manifest_mutator=lambda m: m["v5_ext"].update({"global_head_dim": 999999}))
            AD.read_and_verify_slqw5(p)

    def _oob_offset() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_oob_") as td:
            p = Path(td) / "oob_off.slqw"
            _write_crafted_slqw5(p, manifest_mutator=lambda m: m["tensors"][0].update({"offset": 99999936}))
            AD.read_and_verify_slqw5(p)

    def _bad_nbytes() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_nb_") as td:
            p = Path(td) / "bad_nb.slqw"
            _write_crafted_slqw5(p, manifest_mutator=lambda m: m["tensors"][0].update({"nbytes": 4}))
            AD.read_and_verify_slqw5(p)

    def _overlap() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_ovl_") as td:
            p = Path(td) / "overlap.slqw"
            e1 = adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "BF16")
            e2 = adapter.classify_tensor("model.decoder.layers.5.input_layernorm.weight", (2688,), "BF16")
            raw1 = AD.pack_tensor_by_codec([1.0] * 2688, "FP32_RAW")
            AD.write_slqw5_eka1(p, adapter, [(e1, raw1), (e2, raw1)])
            blob = AD.safe_read_bytes(p)
            unpacked = list(AD._SLQW5_HDR_STRUCT.unpack_from(blob, 0))
            m_off, m_len, p_off, p_len = unpacked[21], unpacked[22], unpacked[23], unpacked[24]
            m_obj = AD.load_json_strict_bytes(blob[m_off : m_off + m_len])
            m_obj["tensors"][1]["offset"] = 0
            payload_b = blob[p_off : p_off + p_len]
            m_raw = AD.canonical_json_bytes(m_obj)
            new_m_len = len(m_raw)
            new_p_off = ((SLQW_HEADER_BYTES + new_m_len + 63) // 64) * 64
            pad = b"\x00" * (new_p_off - (SLQW_HEADER_BYTES + new_m_len))
            m_crc = zlib.crc32(m_raw) & 0xFFFFFFFF
            p_crc = zlib.crc32(payload_b) & 0xFFFFFFFF
            p_sha = hashlib.sha256(payload_b).digest()
            unpacked[21], unpacked[22], unpacked[23], unpacked[24] = SLQW_HEADER_BYTES, new_m_len, new_p_off, len(payload_b)
            unpacked[25], unpacked[26], unpacked[27], unpacked[28], unpacked[29] = (
                p_crc, AD.iris_fmix32_py(p_crc ^ m_crc), AD.iris_fmix32_py(AD.iris_fmix32_py(p_crc ^ m_crc) ^ len(payload_b)), m_crc, p_sha,
            )
            AD.safe_atomic_write_bytes(p, AD._SLQW5_HDR_STRUCT.pack(*unpacked) + m_raw + pad + payload_b)
            AD.read_and_verify_slqw5(p)

    def _bad_schema() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_sch_") as td:
            p = Path(td) / "bad_schema.slqw"
            _write_crafted_slqw5(p, manifest_mutator=lambda m: m.update({"schema": "evil.v1"}))
            AD.read_and_verify_slqw5(p)

    ok11a, c11a = _expect_error(_v5_ext_drift, ("SLQW_V5_EXT_MISMATCH",))
    ok11b, c11b = _expect_error(_oob_offset, ("SLQW_BAD_TENSOR_BOUNDS",))
    ok11c, c11c = _expect_error(_bad_nbytes, ("SLQW_BAD_TENSOR_SIZE",))
    ok11d, c11d = _expect_error(_overlap, ("SLQW_TENSOR_OVERLAP",))
    ok11e, c11e = _expect_error(_bad_schema, ("SLQW_BAD_MANIFEST",))
    controls["nc_11_slqw5_manifest_and_tensor_table_hardened"] = {
        "passed": ok11a and ok11b and ok11c and ok11d and ok11e,
        "codes": [c11a, c11b, c11c, c11d, c11e],
    }

    # 12. Legacy header bounds opt-in rejects family_id=10 / attn_mask=0x25
    ok12a, c12a = _expect_error(
        lambda: adapter.build_v5_routing_fields(allow_extended_v5_enums=False),
        ("SLQW_HEADER_ENUM_BUMP_REQUIRED",),
    )

    def _strict_legacy_read() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_leg_") as td:
            p = Path(td) / "eka1.slqw"
            ent = adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "BF16")
            raw = AD.pack_tensor_by_codec([1.0] * 2688, "FP32_RAW")
            AD.write_slqw5_eka1(p, adapter, [(ent, raw)])
            AD.read_and_verify_slqw5(p, strict_legacy_header_bounds=True)

    ok12b, c12b = _expect_error(_strict_legacy_read, ("SLQW_HEADER_ENUM_BUMP_REQUIRED",))
    controls["nc_12_legacy_header_bounds_fail_closed"] = {"passed": ok12a and ok12b, "codes": [c12a, c12b]}

    # 13. Router dtype provenance fail-closed checks
    ok13a, c13a = _expect_error(
        lambda: adapter.classify_tensor("model.decoder.layers.1.mlp.router.e_score_correction_bias", (128,), "BF16"),
        ("ERR_ROUTER_BIAS_DTYPE",),
    )
    ok13b, c13b = _expect_error(
        lambda: adapter.classify_tensor("model.decoder.layers.1.mlp.router.weight", (128, 2688), "I8"),
        ("ERR_ROUTER_WEIGHT_DTYPE",),
    )
    controls["nc_13_router_dtype_provenance_fail_closed"] = {"passed": ok13a and ok13b, "codes": [c13a, c13b]}

    # 14. Safetensors span mismatch, byte/elem cap, symlink rejection, shard traversal rejection
    def _span_mismatch() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_st1_") as td:
            p = Path(td) / "bad_span.safetensors"
            hdr = {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 32]}}
            hb = AD.canonical_json_bytes(hdr)
            AD.safe_atomic_write_bytes(p, struct.pack("<Q", len(hb)) + hb + b"\x00" * 32)
            AD.read_safetensors_subset_raw(p, ["w"])

    def _byte_cap() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_st2_") as td:
            p = Path(td) / "big.safetensors"
            _write_safetensors_raw(p, {"w": ("F32", (16,), _f32_bytes([1.0] * 16))})
            AD.read_safetensors_subset_raw(p, ["w"], max_tensor_bytes=32)

    def _elem_cap() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_st3_") as td:
            p = Path(td) / "elems.safetensors"
            _write_safetensors_raw(p, {"w": ("U8", (32,), b"\x00" * 32)})
            AD.read_safetensors_subset_raw(p, ["w"], max_tensor_elems=16)

    def _symlink_parent() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_st4_") as td:
            real_dir = Path(td) / "real"
            real_dir.mkdir()
            target = real_dir / "t.safetensors"
            _write_safetensors_raw(target, {"w": ("U8", (4,), b"\x00" * 4)})
            link_dir = Path(td) / "link_dir"
            os.symlink(str(real_dir), str(link_dir))
            AD.read_safetensors_subset_raw(link_dir / "t.safetensors", ["w"])

    def _symlink_leaf() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_st5_") as td:
            target = Path(td) / "t.safetensors"
            _write_safetensors_raw(target, {"w": ("U8", (4,), b"\x00" * 4)})
            link_file = Path(td) / "t_link.safetensors"
            os.symlink(str(target), str(link_file))
            AD.read_safetensors_subset_raw(link_file, ["w"])

    ok14a, c14a = _expect_error(_span_mismatch, ("ST_SPAN_MISMATCH",))
    ok14b, c14b = _expect_error(_byte_cap, ("ST_TENSOR_TOO_LARGE",))
    ok14c, c14c = _expect_error(_elem_cap, ("ST_ELEMS_OOB",))
    ok14d, c14d = _expect_error(_symlink_parent, ("IO_SYMLINK_REJECTED",))
    ok14e, c14e = _expect_error(_symlink_leaf, ("IO_SYMLINK_REJECTED",))
    ok14f, c14f = _expect_error(
        lambda: AD.CrossShardScaleResolver({"a.weight": "../escape.safetensors"}),
        ("ERR_BAD_SHARD_NAME",),
    )
    controls["nc_14_safetensors_bounds_symlink_and_traversal"] = {
        "passed": ok14a and ok14b and ok14c and ok14d and ok14e and ok14f,
        "codes": [c14a, c14b, c14c, c14d, c14e, c14f],
    }

    # 15. Stage-2 SQNR completeness, count mismatch, duplicate tensor, and spoofed min_sqnr
    ok15a, c15a = _expect_error(
        lambda: AD.evaluate_stage2_sqnr_gate(
            {
                "status": "VERIFIED",
                "tensors_verified_count": 4,
                "per_tensor": [
                    {"name": "t1", "codec": "D4_SHIFT256_H64", "sqnr_db": 10.5},
                    {"name": "t2", "codec": "E8_H64", "sqnr_db": 18.2},
                    {"name": "t3", "codec": "MXFP8_G32", "sqnr_db": 32.0},
                    {"name": "t4", "codec": "FP32_RAW", "sqnr_db": 120.0},
                ],
            },
            codec_histogram={"D4_SHIFT256_H64": 8832, "E8_H64": 284, "MXFP8_G32": 1, "FP32_RAW": 387},
        ),
        ("STAGE2_SQNR_TENSOR_COVERAGE_INCOMPLETE",),
    )
    ok15b, c15b = _expect_error(
        lambda: AD.evaluate_stage2_sqnr_gate(
            {"status": "VERIFIED", "tensors_verified_count": 2, "per_tensor": [{"name": "t1", "codec": "E8_H64", "sqnr_db": 18.0}]},
            codec_histogram={"E8_H64": 1},
        ),
        ("STAGE2_SQNR_COUNT_MISMATCH",),
    )
    ok15c, c15c = _expect_error(
        lambda: AD.evaluate_stage2_sqnr_gate(
            {
                "status": "VERIFIED",
                "tensors_verified_count": 2,
                "per_tensor": [
                    {"name": "dup_t", "codec": "E8_H64", "sqnr_db": 18.0},
                    {"name": "dup_t", "codec": "E8_H64", "sqnr_db": 18.0},
                ],
            },
            codec_histogram={"E8_H64": 2},
        ),
        ("STAGE2_DUPLICATE_TENSOR",),
    )
    ok15d, c15d = _expect_error(
        lambda: AD.evaluate_stage2_sqnr_gate(
            {"status": "VERIFIED", "tensors_verified_count": 1, "min_sqnr_db": 99.0, "per_tensor": [{"name": "t1", "codec": "E8_H64", "sqnr_db": 18.0}]},
            codec_histogram={"E8_H64": 1},
        ),
        ("STAGE2_NONFINITE_METRIC",),
    )
    controls["nc_15_stage2_sqnr_completeness_and_dup_rejected"] = {
        "passed": ok15a and ok15b and ok15c and ok15d,
        "codes": [c15a, c15b, c15c, c15d],
    }

    # 16. String "false" for boolean config field fails closed
    valid_cfg_dict = {
        "model_type": "eka_v1",
        "architectures": ["EkaForCausalLM"],
        "multi_latent_attention": True,
        "enable_mamba": True,
        "vocab_size": 256000,
        "hidden_size": 2688,
        "num_hidden_layers": 52,
        "hybrid_override_pattern": AD.EKA1_HYBRID_PATTERN,
        "num_attention_heads": 32,
        "q_lora_rank": 512,
        "kv_lora_rank": 256,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "qk_layernorm": True,
        "rotary_interleaved": False,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        "max_position_embeddings": 65536,
        "tie_word_embeddings": False,
        "n_routed_experts": 128,
        "num_experts_per_tok": 6,
        "n_shared_experts": 2,
        "moe_latent_size": 1344,
        "moe_intermediate_size": 1856,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": True,
        "mamba_num_heads": 64,
        "mamba_head_dim": 64,
        "mamba_state_dim": 128,
        "mamba_num_groups": 8,
        "mamba_d_conv": 4,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "mtp_num_layers": 1,
    }
    AD.require(AD.Eka1ArchConfig.from_hf_config(valid_cfg_dict) == AD.Eka1ArchConfig(), "ERR_VALID_CFG_PARITY", "valid cfg mismatch")
    bad_cfg_dict = dict(valid_cfg_dict)
    bad_cfg_dict["rotary_interleaved"] = "false"
    ok16, c16 = _expect_error(lambda: AD.Eka1ArchConfig.from_hf_config(bad_cfg_dict), ("ERR_BAD_CONFIG",))
    controls["nc_16_string_bool_config_rejected"] = {"passed": ok16, "code": c16}

    # 17. write_slqw5_eka1 rejects duplicate tensor names and payload size mismatch
    def _write_dup() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_dup_") as td:
            p = Path(td) / "dup.slqw"
            ent = adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "BF16")
            raw = AD.pack_tensor_by_codec([1.0] * 2688, "FP32_RAW")
            AD.write_slqw5_eka1(p, adapter, [(ent, raw), (ent, raw)])

    def _write_bad_len() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_blen_") as td:
            p = Path(td) / "badlen.slqw"
            ent = adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "BF16")
            AD.write_slqw5_eka1(p, adapter, [(ent, b"\x00" * 16)])

    ok17a, c17a = _expect_error(_write_dup, ("SLQW_DUP_TENSOR",))
    ok17b, c17b = _expect_error(_write_bad_len, ("SLQW_BAD_TENSOR_SIZE",))
    controls["nc_17_write_slqw5_dup_and_size_rejected"] = {"passed": ok17a and ok17b, "codes": [c17a, c17b]}

    # 18. INT64_RAW in Stage-2 SQNR gate fails closed (both INT64-only histogram and INT64 entry in per_tensor)
    ok18a, c18a = _expect_error(
        lambda: AD.evaluate_stage2_sqnr_gate(
            {"status": "VERIFIED", "tensors_verified_count": 1, "per_tensor": [{"name": "idx", "codec": "INT64_RAW", "sqnr_db": 100.0}]},
            codec_histogram={"INT64_RAW": 1},
        ),
        ("STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE",),
    )
    ok18b, c18b = _expect_error(
        lambda: AD.evaluate_stage2_sqnr_gate(
            {
                "status": "VERIFIED",
                "tensors_verified_count": 2,
                "per_tensor": [
                    {"name": "w", "codec": "E8_H64", "sqnr_db": 18.0},
                    {"name": "idx", "codec": "INT64_RAW", "sqnr_db": 100.0},
                ],
            },
            codec_histogram={"E8_H64": 1, "INT64_RAW": 1},
        ),
        ("STAGE2_EXACT_INT_CODEC_IN_SQNR",),
    )
    controls["nc_18_int64_raw_sqnr_gate_rejected"] = {"passed": ok18a and ok18b, "codes": [c18a, c18b]}

    # 19. CrossShardScaleResolver.mark_consumed rejects unknown companion key
    def _unknown_consumed() -> None:
        r = AD.CrossShardScaleResolver({"a.weight": "s1.safetensors", "a.weight_scale_inv": "s2.safetensors"})
        r.mark_consumed("nonexistent.weight_scale_inv")

    ok19, c19 = _expect_error(_unknown_consumed, ("ERR_UNKNOWN_COMPANION_KEY",))
    controls["nc_19_unknown_companion_key_rejected"] = {"passed": ok19, "code": c19}

    # 20. DeepSeek alias on OOB or non-MLA layer index fails closed
    ok20a, c20a = _expect_error(
        lambda: adapter.classify_tensor("model.layers.0.self_attn.q_a_proj.weight", (512, 2688), "BF16", allow_deepseek_aliases=True),
        ("ERR_UNKNOWN_MLA_TENSOR",),
    )
    ok20b, c20b = _expect_error(
        lambda: adapter.classify_tensor("model.layers.99.self_attn.q_a_proj.weight", (512, 2688), "BF16", allow_deepseek_aliases=True),
        ("ERR_LAYER_OOB",),
    )
    controls["nc_20_deepseek_alias_layer_guards"] = {"passed": ok20a and ok20b, "codes": [c20a, c20b]}

    # 21. Invalid header invariants: n_global + n_ssm > num_layers, bad pinned SHA, bad dtype
    def _bad_layer_sum() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_lsum_") as td:
            p = Path(td) / "bad_lsum.slqw"
            _write_crafted_slqw5(p, num_layers_override=4)
            AD.read_and_verify_slqw5(p)

    def _bad_pinned_sha() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_sha_") as td:
            p = Path(td) / "bad_sha.slqw"
            ent = adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "BF16")
            raw = AD.pack_tensor_by_codec([1.0] * 2688, "FP32_RAW")
            AD.write_slqw5_eka1(p, adapter, [(ent, raw)], pinned_sha="not_a_40_char_hex_sha")

    ok21a, c21a = _expect_error(_bad_layer_sum, ("SLQW_BAD_HEADER",))
    ok21b, c21b = _expect_error(_bad_pinned_sha, ("ERR_UNPINNED_SHA",))
    ok21c, c21c = _expect_error(
        lambda: adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "I8"),
        ("ERR_WEIGHT_DTYPE",),
    )
    controls["nc_21_header_layer_sum_sha_and_dtype_guards"] = {
        "passed": ok21a and ok21b and ok21c,
        "codes": [c21a, c21b, c21c],
    }

    # 22. NaN/Inf inputs rejected by all reference codecs (NVFP4, D4_SHIFT256_H64, E8_H64, MXFP8_G32)
    ok22a, c22a = _expect_error(lambda: AD.nvfp4_pack_16([float("nan")] + [0.0] * 15), ("NVFP4_NAN_INPUT",))
    ok22b, c22b = _expect_error(lambda: AD.pack_d4_shift256_h64_block([float("inf")] + [0.0] * 63), ("D4_NAN_INPUT",))
    ok22c, c22c = _expect_error(lambda: AD.pack_e8_h64_block([float("-inf")] + [0.0] * 63), ("E8_NAN_INPUT",))
    ok22d, c22d = _expect_error(lambda: AD.pack_mxfp8_g32([float("nan")] + [0.0] * 31), ("MXFP8_NAN_INPUT",))
    controls["nc_22_codec_nan_inf_inputs_rejected"] = {
        "passed": ok22a and ok22b and ok22c and ok22d,
        "codes": [c22a, c22b, c22c, c22d],
    }

    # 23. MLA archive with n_global_attn_layers == 0 rejected fail-closed in adapter + codecs_ref
    def _mla_nglob0_adapter() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_ng0_") as td:
            p = Path(td) / "ng0.slqw"
            _write_crafted_slqw5(
                p,
                manifest_mutator=lambda m: m["v5_ext"].update({"n_global_attn_layers": 0}),
                hdr_v5_override={"n_global_attn_layers": 0},
            )
            AD.read_and_verify_slqw5(p)

    def _mla_nglob0_codecs_ref() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_ng0r_") as td:
            p = Path(td) / "ng0r.slqw"
            _write_crafted_slqw5(
                p,
                manifest_mutator=lambda m: m["v5_ext"].update({"n_global_attn_layers": 0}),
                hdr_v5_override={"n_global_attn_layers": 0},
            )
            parse_slqw_header_py(AD.safe_read_bytes(p)[:SLQW_HEADER_BYTES])

    ok23a, c23a = _expect_error(_mla_nglob0_adapter, ("SLQW_BAD_MLA_CONTRACT",))
    ok23b, c23b = _expect_error(_mla_nglob0_codecs_ref, ("SLQW5_BAD_HEADER",))
    controls["nc_23_mla_n_global_zero_rejected"] = {"passed": ok23a and ok23b, "codes": [c23a, c23b]}

    # 24. write_slqw5_eka1 enforces production router roles/dtypes directly & preserves F32/BF16/NOT_OBSERVED provenance
    from dataclasses import replace as _dc_replace

    def _bad_write_dtype() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_wdt_") as td:
            p = Path(td) / "bad_wdt.slqw"
            base_norm = adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "BF16")
            bad_ent = _dc_replace(base_norm, dtype="I8")
            AD.write_slqw5_eka1(p, adapter, [(bad_ent, AD.pack_tensor_by_codec([1.0] * 2688, "FP32_RAW"))])

    def _bad_write_rb_dtype() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_wrb_") as td:
            p = Path(td) / "bad_wrb.slqw"
            real_rb = adapter.classify_tensor("model.decoder.layers.1.mlp.router.e_score_correction_bias", (128,), "F32")
            AD.require(real_rb.role == "LATENT_MOE_ROUTER_BIAS", "ERR_TEST_ROLE", f"unexpected role {real_rb.role!r}")
            bad_rb = _dc_replace(real_rb, dtype="BF16")
            AD.write_slqw5_eka1(p, adapter, [(bad_rb, AD.pack_tensor_by_codec([0.0] * 128, "FP32_RAW"))])

    def _bad_write_rw_dtype() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_wrw_") as td:
            p = Path(td) / "bad_wrw.slqw"
            real_rw = adapter.classify_tensor("model.decoder.layers.1.mlp.router.weight", (128, 2688), "F32")
            AD.require(real_rw.role == "LATENT_MOE_ROUTER_WEIGHT", "ERR_TEST_ROLE", f"unexpected role {real_rw.role!r}")
            bad_rw = _dc_replace(real_rw, dtype="F16")
            AD.write_slqw5_eka1(p, adapter, [(bad_rw, AD.pack_tensor_by_codec([0.0] * (128 * 2688), "FP32_RAW"))])

    def _bad_write_rw_codec() -> None:
        with tempfile.TemporaryDirectory(prefix="eka1_wrwc_") as td:
            p = Path(td) / "bad_wrwc.slqw"
            real_rw = adapter.classify_tensor("model.decoder.layers.1.mlp.router.weight", (128, 2688), "F32")
            bad_rw = _dc_replace(
                real_rw,
                codec="D4_SHIFT256_H64",
                packed_bytes=AD._ceil_mul_frac(128 * 2688, AD.CODEC_RATES["D4_SHIFT256_H64"][0]),
            )
            AD.write_slqw5_eka1(p, adapter, [(bad_rw, b"\x00" * bad_rw.packed_bytes)])

    ok24a, c24a = _expect_error(_bad_write_dtype, ("ERR_WEIGHT_DTYPE",))
    ok24b, c24b = _expect_error(_bad_write_rb_dtype, ("ERR_ROUTER_BIAS_DTYPE",))
    ok24c, c24c = _expect_error(_bad_write_rw_dtype, ("ERR_ROUTER_WEIGHT_DTYPE",))
    ok24d, c24d = _expect_error(_bad_write_rw_codec, ("ERR_ROUTER_UNDERQUANTIZED",))

    # Positive F32 / BF16 / NOT_OBSERVED provenance verification through real classify_tensor -> write_slqw5_eka1
    with tempfile.TemporaryDirectory(prefix="eka1_wprov_") as td:
        td_p = Path(td)
        rw_f32_ent = adapter.classify_tensor("model.decoder.layers.1.mlp.router.weight", (128, 2688), "F32")
        rw_bf16_ent = adapter.classify_tensor("model.decoder.layers.1.mlp.router.weight", (128, 2688), "BF16")
        rb_f32_ent = adapter.classify_tensor("model.decoder.layers.1.mlp.router.e_score_correction_bias", (128,), "F32")
        fn_ent = adapter.classify_tensor("model.decoder.final_norm.weight", (2688,), "BF16")
        rw_raw = AD.pack_tensor_by_codec([0.125] * (128 * 2688), "FP32_RAW")
        rb_raw = AD.pack_tensor_by_codec([0.0] * 128, "FP32_RAW")
        fn_raw = AD.pack_tensor_by_codec([1.0] * 2688, "FP32_RAW")

        p_f32 = td_p / "rw_f32.slqw"
        AD.write_slqw5_eka1(p_f32, adapter, [(rw_f32_ent, rw_raw)])
        lme_f32 = AD.read_and_verify_slqw5(p_f32, return_payload=False)["manifest"]["latent_moe_ext"]

        p_bf16 = td_p / "rw_bf16.slqw"
        AD.write_slqw5_eka1(p_bf16, adapter, [(rw_bf16_ent, rw_raw), (rb_f32_ent, rb_raw)])
        lme_bf16 = AD.read_and_verify_slqw5(p_bf16, return_payload=False)["manifest"]["latent_moe_ext"]

        p_no_r = td_p / "no_router.slqw"
        AD.write_slqw5_eka1(p_no_r, adapter, [(fn_ent, fn_raw)])
        lme_none = AD.read_and_verify_slqw5(p_no_r, return_payload=False)["manifest"]["latent_moe_ext"]

        ok24_pos = (
            lme_f32["router_weight_upstream_dtype"] == "F32"
            and lme_f32["router_weight_promotion"] == "F32_to_FP32_RAW_exact_copy"
            and lme_f32["router_bias_upstream_dtype"] == "NOT_OBSERVED"
            and lme_bf16["router_weight_upstream_dtype"] == "BF16"
            and lme_bf16["router_weight_promotion"] == "BF16_to_FP32_RAW_lossless_upcast"
            and lme_bf16["router_bias_upstream_dtype"] == "F32"
            and lme_none["router_weight_upstream_dtype"] == "NOT_OBSERVED"
            and lme_none["router_weight_promotion"] == "NOT_OBSERVED"
            and lme_none["router_bias_upstream_dtype"] == "NOT_OBSERVED"
        )

    controls["nc_24_write_slqw5_dtype_enforcement"] = {
        "passed": ok24a and ok24b and ok24c and ok24d and ok24_pos,
        "codes": [c24a, c24b, c24c, c24d],
        "f32_bf16_not_observed_verified": ok24_pos,
    }

    # 25. CrossShardScaleResolver unconsumed prefetched_raw + strict JSON underflow & int-digits parity
    def _unconsumed_prefetch() -> None:
        r = AD.CrossShardScaleResolver({"a.weight": "s1.safetensors", "a.weight_scale_inv": "s2.safetensors"})
        r.mark_consumed("a.weight_scale_inv")
        r.prefetched_raw["orphan.weight_scale_inv"] = ({"dtype": "F32", "shape": [1]}, b"\x00\x00\x80\x3f")
        r.verify_all_consumed()

    ok25a, c25a = _expect_error(_unconsumed_prefetch, ("UNCONSUMED_WEIGHT_SCALE",))
    ok25b, c25b = _expect_error(lambda: AD.load_json_strict_bytes(b'{"x": 1e-999}'), ("JSON_FLOAT_UNDERFLOW",))
    ok25c, c25c = _expect_error(lambda: AD.load_json_strict_bytes(b'{"x": ' + b"9" * 4097 + b"}"), ("JSON_INT_DIGITS",))
    controls["nc_25_prefetch_leak_and_json_underflow_parity"] = {
        "passed": ok25a and ok25b and ok25c,
        "codes": [c25a, c25b, c25c],
    }

    passed_n = sum(1 for v in controls.values() if v["passed"] is True)
    AD.require(passed_n == len(controls), "ERR_NC_FAILED", f"negative controls failed: {passed_n}/{len(controls)}")
    return {"passed": passed_n, "total": len(controls), "controls": controls}


# ---------------------------------------------------------------------------
# Suite 6: HF Jobs Dry-Run Manifest Parity & Zero Host-Path Leak Check
# ---------------------------------------------------------------------------

def run_suite6_dry_run_manifest(
    adapter: AD.Eka1MLALatentMoEAdapter,
    inv: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = AD.build_dry_run_hf_jobs_manifest(adapter, inv, namespace="M-Labs", slug="silieka1_26b_v2")
    raw_bytes = (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")

    AD.require(manifest["live_jobs_submitted"] == 0, "ERR_LIVE_SUBMIT", "must submit 0 live jobs")
    AD.require(manifest["dry_run_only"] is True, "ERR_NOT_DRY_RUN", "dry_run_only must be True")
    AD.require(manifest["v5_routing"]["family_id"] == 10, "ERR_DRY_FAM", "manifest family_id must be 10")
    AD.require(manifest["v5_routing"]["global_head_dim"] == 320, "ERR_DRY_GHD", "manifest global_head_dim must be 320")
    AD.require(manifest["v5_routing"]["attn_mask"] == 37, "ERR_DRY_MASK", "manifest attn_mask must be 37 (0x25)")
    AD.require(manifest["header_contract"]["sv_family_max"] == 10, "ERR_DRY_HDR_FAM", "expected sv_family_max=10")
    AD.require(manifest["header_contract"]["sv_attn_mask_valid"] == 63, "ERR_DRY_HDR_MASK", "expected sv_attn_mask_valid=63")
    AD.require(manifest["mla_kv_contract"]["absorbed_kv_elems_per_tok"] == 1920, "ERR_DRY_MLA_KV", "bad mla_kv_contract")
    for job in manifest["jobs"]:
        AD.require("--dry-run" in job["stage1_cmd"], "ERR_MISSING_DRY_RUN_FLAG", "missing --dry-run flag")

    host_needle = ("/ho" + "me/").encode("ascii")
    AD.require(host_needle not in raw_bytes, "ERR_HOST_PATH_LEAK", "host path leaked in dry-run manifest")

    return {
        "manifest_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "live_jobs_submitted": manifest["live_jobs_submitted"],
        "stage1_usd_fraction": manifest["cost_summary"]["stage1_usd_fraction"],
        "stage1_usd_decimal_str": manifest["cost_summary"]["stage1_usd_decimal_str"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EKA-1 A3-MLA + LatentMoE deterministic verification suite")
    parser.add_argument(
        "--upstream-meta-dir",
        default="",
        help="Optional local directory containing upstream config.json and model_safetensors_header.json for parity check",
    )
    parser.add_argument(
        "--verify-c11",
        action="store_true",
        help="Also verify .slqw v5 synthetic archive through compiled build/libsili_vertical.so C11 mmap loader",
    )
    args = parser.parse_args(argv)

    up_dir = Path(args.upstream_meta_dir) if args.upstream_meta_dir else None
    s1, adapter, real_hdr = run_suite1_schema_audit(up_dir)
    s2 = run_suite2_exact_vram_verifier(adapter, s1["inventory"])
    s3 = run_suite3_synthetic_slqw5_roundtrip(verify_c11=args.verify_c11)
    s4 = run_suite4_cross_shard_resolver()
    s5 = run_suite5_negative_controls(adapter, real_hdr)
    s6 = run_suite6_dry_run_manifest(adapter, s1["inventory"])

    report = {
        "schema": "sili_vertical.eka1_adapter_verification.v1",
        "overall_pass": True,
        "suite1_schema_audit": s1,
        "suite2_exact_vram": s2,
        "suite3_synthetic_slqw5_roundtrip": s3,
        "suite4_cross_shard_resolver": s4,
        "suite5_negative_controls": s5,
        "suite6_dry_run_manifest": s6,
    }
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
