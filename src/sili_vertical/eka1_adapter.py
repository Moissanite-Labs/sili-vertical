# SPDX-License-Identifier: Apache-2.0
"""A3-MLA + LatentMoE + A2-Mamba-2 Adapter, Exact-Fraction 8 GiB VRAM Verifier,
Bidirectional CrossShardScaleResolver, and `.slqw v5` Codec Bridge for `soketlabs/EKA-1`.

Pure Python standard library at import time (zero top-level numpy/torch imports,
zero bare asserts, zero GPU allocations, zero upstream weight downloads).

Covers all 9,910 / 9,910 tensors of `soketlabs/EKA-1` (Apache-2.0, pinned commit
`f563592e4ddbbdb1ec87258392860a3d52348caf`): 9,504 backbone tensors across 23 Mamba-2,
23 LatentMoE, and 6 MLA layers plus 406 stripped auxiliary `mtp.layers.0.*` tensors.
"""
from __future__ import annotations

from dataclasses import dataclass
import errno
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import struct
from typing import Any, Callable, Mapping, Sequence
import zlib

from .codecs_ref import (
    ATTN_MASK_GLOBAL,
    ATTN_MASK_K_EQ_V,
    ATTN_MASK_MLA,
    ATTN_MASK_VALID,
    BANNED_OPERATORS,
    CODEC_D4_4D4_H64,
    CODEC_D4_4D4STAR_H64,
    CODEC_D4_SHIFT256_H64,
    CODEC_D4_SHIFT256_H128,
    CODEC_E8_H64,
    CODEC_E8_PLE_OFFLINE,
    CODEC_FP32_RAW,
    CODEC_INT64_RAW,
    CODEC_MXFP8_G32,
    D4_SHIFT256_LUT,
    FAMILY_IDS,
    FFN_ACT_IDS,
    FP8_E4M3FN_LUT,
    GIB,
    KIB,
    MIB,
    SLQW_HEADER_BYTES,
    SLQW_MAGIC,
    SLQW_VERSION_V5,
    SSM_KIND_IDS,
    SiliVerticalError,
    canonical_json_bytes,
    iris_fmix32_py,
    nvfp4_pack_py,
    nvfp4_unpack_py,
    pack_d4_shift256_h64_py,
    pack_e8_h64_py,
    pack_mxfp8_g32_py,
    unpack_d4_shift256_h64_py,
    unpack_e8_h64_py,
    unpack_mxfp8_g32_py,
    validate_no_banned_operators,
)

# ---------------------------------------------------------------------------
# Exact Binary, Codec, Hardware, and Pricing Constants
# ---------------------------------------------------------------------------

RTX3080_TOTAL_VRAM_BYTES = 8 * GIB
RTX3080_USABLE_VRAM_BYTES = (7700 * GIB) // 1000  # 7.700 GiB conservative usable cap
HOST_TOTAL_RAM_BYTES = 31 * GIB
HOST_USABLE_RAM_BYTES = 26 * GIB
DELTA_W_CTX_DBLBUF_BYTES = 11 * MIB
CUDA_SCRATCH_DEFAULT_BYTES = 320 * MIB
# Realistic runtime reserves on top of baseline scratch:
# 384 MiB CUDA driver/cuBLAS/allocator fragmentation + 64 MiB prefill activations = 448 MiB
CUDA_CONTEXT_RESERVE_BYTES = 384 * MIB
PREFILL_ACTIVATION_RESERVE_BYTES = 64 * MIB
REALISTIC_EXTRA_VRAM_RESERVE_BYTES = CUDA_CONTEXT_RESERVE_BYTES + PREFILL_ACTIVATION_RESERVE_BYTES
HOST_RUNTIME_OVERHEAD_BYTES = 512 * MIB
ARCHIVE_HEADER_OVERHEAD_BYTES = 16 * MIB

MAX_SAFETENSORS_SHARD_BYTES = 64 * GIB
MAX_SAFETENSORS_TENSOR_BYTES = 4 * GIB
MAX_SAFETENSORS_TENSOR_ELEMS = 1 * GIB
MAX_SAFETENSORS_SUBSET_TOTAL_BYTES = 4 * GIB
MAX_SLQW_ARCHIVE_BYTES = 32 * GIB
MAX_SLQW_PAYLOAD_RETURN_BYTES = 256 * MIB

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

# Explicit non-stripped upstream weight dtype whitelist
ALLOWED_WEIGHT_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32", "FP32"})

# Bit-exact .slqw v5 256-byte header layout (21*4 + 4*8 + 4*4 + 32 + 8*4 + 60 = 256)
_SLQW5_HDR_STRUCT = struct.Struct("<21I4Q4I32s8I60s")

# Header ABI constants (matches csrc/sili_vertical.h SV_FAMILY_MAX=10U, SV_ATTN_MASK_VALID=0x3FU)
LEGACY_SV_FAMILY_MAX = 9
LEGACY_SV_ATTN_MASK_VALID = 0x1F
SV_FAMILY_MAX = max(FAMILY_IDS.values())
SV_ATTN_MASK_VALID = ATTN_MASK_VALID
EKA1_FAMILY_ID = FAMILY_IDS["eka1_mla_latent_moe"]
EKA1_ATTN_MASK = ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA  # 0x25 = 37

HEADER_ABI_CONTRACT: dict[str, Any] = {
    "sv_family_max": SV_FAMILY_MAX,
    "sv_attn_mask_valid": SV_ATTN_MASK_VALID,
    "sv_attn_mask_valid_hex": f"0x{SV_ATTN_MASK_VALID:02x}",
    "legacy_sv_family_max": LEGACY_SV_FAMILY_MAX,
    "legacy_sv_attn_mask_valid": LEGACY_SV_ATTN_MASK_VALID,
    "legacy_sv_attn_mask_valid_hex": f"0x{LEGACY_SV_ATTN_MASK_VALID:02x}",
    "eka1_family_id": EKA1_FAMILY_ID,
    "eka1_attn_mask": EKA1_ATTN_MASK,
    "eka1_attn_mask_hex": f"0x{EKA1_ATTN_MASK:02x}",
    "header_abi_synced": (
        SV_FAMILY_MAX >= EKA1_FAMILY_ID and (EKA1_ATTN_MASK & ~SV_ATTN_MASK_VALID) == 0
    ),
}

CODEC_ID_MAP: dict[str, int] = {
    "D4_4D4STAR_H64": CODEC_D4_4D4STAR_H64,
    "D4_4D4_H64": CODEC_D4_4D4_H64,
    "E8_H64": CODEC_E8_H64,
    "MXFP8_G32": CODEC_MXFP8_G32,
    "FP32_RAW": CODEC_FP32_RAW,
    "INT64_RAW": CODEC_INT64_RAW,
    "E8_PLE_OFFLINE": CODEC_E8_PLE_OFFLINE,
    "D4_SHIFT256_H64": CODEC_D4_SHIFT256_H64,
    "D4_SHIFT256_H128": CODEC_D4_SHIFT256_H128,
}
ID_TO_CODEC: dict[int, str] = {v: k for k, v in CODEC_ID_MAP.items()}

CODEC_RATES: dict[str, tuple[Fraction, int]] = {
    "D4_4D4STAR_H64": (Fraction(25, 128), 128),
    "D4_SHIFT256_H64": (Fraction(17, 64), 64),
    "D4_SHIFT256_H128": (Fraction(33, 128), 128),
    "E8_H64": (Fraction(33, 64), 64),
    "MXFP8_G32": (Fraction(33, 32), 32),
    "FP32_RAW": (Fraction(4, 1), 1),
    "INT64_RAW": (Fraction(8, 1), 1),
}

KV_BYTES_PER_ELEM: dict[str, Fraction] = {
    "nvfp4": Fraction(9, 16),
    "had16_2p0625": Fraction(33, 128),
    "bf16": Fraction(2, 1),
}

HF_JOB_PRICE_PER_HR: dict[str, Fraction] = {
    "cpu-basic": Fraction(1, 100),    # $0.01/hr
    "rtx-pro-6000": Fraction(11, 4),  # $2.75/hr
    "h200": Fraction(5, 1),           # $5.00/hr
}

STAGE2_CODEC_MIN_SQNR_DB: dict[str, float] = {
    "D4_4D4STAR_H64": 6.0,
    "D4_SHIFT256_H128": 8.0,
    "D4_SHIFT256_H64": 8.0,
    "E8_H64": 14.0,
    "E8_PLE_OFFLINE": 14.0,
    "MXFP8_G32": 20.0,
    "FP32_RAW": 60.0,
}

# Permitted high-precision codecs for LatentMoE router weights (reject E8 / D4*)
ROUTER_PROTECTED_CODECS: frozenset[str] = frozenset({"FP32_RAW", "MXFP8_G32"})

_STRIP_PREFIXES: tuple[str, ...] = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "vision_adapter.",
    "vision_projection.",
    "embed_vision.",
    "multi_modal_projector.",
    "audio_tower.",
    "embed_audio.",
    "model.visual.",
    "model.vision_tower.",
    "model.vision_model.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.embed_vision.",
    "model.multi_modal_projector.",
    "model.audio_tower.",
    "model.embed_audio.",
    "model.language_model.visual.",
    "model.language_model.vision_tower.",
    "model.language_model.vision_model.",
    "model.language_model.vision_adapter.",
    "model.language_model.vision_projection.",
    "model.language_model.embed_vision.",
    "model.language_model.multi_modal_projector.",
    "model.language_model.audio_tower.",
    "model.language_model.embed_audio.",
    "mtp.",
    "mtp_head.",
    "model.mtp.",
)

_RX_COMMIT_SHA40 = re.compile(r"^[0-9a-f]{40}$")
_RX_HF_NAMESPACE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RX_WEIGHT_SCALE_COMPANION = re.compile(
    r"^(.*(?:_weight|\.weight|_proj))_(?:scale(?:_[A-Za-z0-9]+)?|scales|amax(?:_[A-Za-z0-9]+)?|outer_scale_denominator)$"
)

# Pinned upstream soketlabs/EKA-1 metadata
EKA1_REPO_ID = "soketlabs/EKA-1"
EKA1_PINNED_SHA = "f563592e4ddbbdb1ec87258392860a3d52348caf"
EKA1_HYBRID_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
EKA1_MLA_LAYER_INDICES: tuple[int, ...] = (5, 12, 19, 26, 33, 42)


# ---------------------------------------------------------------------------
# Fail-Closed Error Handling & Strict I/O Utilities
# ---------------------------------------------------------------------------

class Eka1AdapterError(SiliVerticalError):
    """Fail-closed structured error (subclass of SiliVerticalError, never stripped under -O)."""


def require(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise Eka1AdapterError(code, message)


def require_exact_int(val: Any, code: str, name: str) -> int:
    require(type(val) is int, code, f"{name} must be exact int, got {type(val).__name__}")
    return val


def require_exact_bool(val: Any, code: str, name: str) -> bool:
    require(type(val) is bool, code, f"{name} must be exact bool, got {type(val).__name__}")
    return val


def require_finite_float(val: Any, code: str, name: str) -> float:
    require(
        type(val) is not bool and isinstance(val, (int, float)),
        code,
        f"{name} must be numeric, got {type(val).__name__}",
    )
    try:
        f = float(val)
    except OverflowError as exc:
        raise Eka1AdapterError(code, f"{name} overflows float64") from exc
    require(math.isfinite(f), code, f"{name} must be finite, got {val!r}")
    return f


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise Eka1AdapterError("JSON_DUP_KEY", f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_nonfinite_json(tok: str) -> Any:
    raise Eka1AdapterError("JSON_NONFINITE", f"non-finite JSON constant rejected: {tok!r}")


def _parse_int_bounded(tok: str) -> int:
    if len(tok) > 4096:
        raise Eka1AdapterError("JSON_INT_DIGITS", "integer token exceeds 4096 digits")
    return int(tok)


def _parse_float_finite(tok: str) -> float:
    val = float(tok)
    if not math.isfinite(val):
        raise Eka1AdapterError("JSON_NONFINITE", f"non-finite JSON float rejected: {tok!r}")
    if val == 0.0 and any(ch in "123456789" for ch in tok.lower().split("e")[0]):
        raise Eka1AdapterError("JSON_FLOAT_UNDERFLOW", f"underflow to 0.0: {tok!r}")
    return val


def load_json_strict_bytes(raw: bytes, *, allow_crlf: bool = False) -> Any:
    """Strict UTF-8 JSON loader rejecting NaN/Inf, float underflow, >4096-digit ints, duplicate keys, and CRLF by default."""
    require(isinstance(raw, (bytes, bytearray)), "JSON_TYPE", "expected raw bytes")
    require_exact_bool(allow_crlf, "JSON_BAD_ARGS", "allow_crlf")
    data = bytes(raw)
    if b"\r" in data:
        require(allow_crlf, "JSON_CRLF", "CRLF rejected in strict JSON (pass allow_crlf=True if upstream)")
        data = data.replace(b"\r\n", b"\n")
        require(b"\r" not in data, "JSON_CRLF", "bare CR byte rejected in JSON")
    try:
        return json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_nonfinite_json,
            parse_int=_parse_int_bounded,
            parse_float=_parse_float_finite,
        )
    except Eka1AdapterError:
        raise
    except Exception as exc:
        raise Eka1AdapterError("JSON_INVALID", f"invalid JSON payload: {exc}") from exc


def _safe_open_dir_fd(dir_path: Path) -> int:
    """Open a directory walking every path segment with O_DIRECTORY|O_NOFOLLOW (rejecting `..`)."""
    p_str = str(dir_path)
    require(len(p_str) > 0 and "\x00" not in p_str, "IO_BAD_PATH", "invalid directory path")
    is_abs = p_str.startswith("/")
    raw_parts = [seg for seg in p_str.split("/") if seg and seg != "."]
    for seg in raw_parts:
        require(seg != "..", "IO_PATH_TRAVERSAL", f"parent traversal rejected in {dir_path.name!r}")
    flags_dir = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    dirfd = os.open("/" if is_abs else ".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    cur_seg = ""
    try:
        for seg in raw_parts:
            cur_seg = seg
            nxt = os.open(seg, flags_dir, dir_fd=dirfd)
            os.close(dirfd)
            dirfd = nxt
        return dirfd
    except OSError as exc:
        is_sym = exc.errno == errno.ELOOP
        if not is_sym and exc.errno == errno.ENOTDIR and dirfd >= 0 and cur_seg:
            try:
                is_sym = stat.S_ISLNK(os.lstat(cur_seg, dir_fd=dirfd).st_mode)
            except OSError:
                is_sym = False
        if dirfd >= 0:
            os.close(dirfd)
        code = "IO_SYMLINK_REJECTED" if is_sym else "IO_OPEN_FAILED"
        raise Eka1AdapterError(code, f"fail-closed dir open rejected {dir_path.name!r}: {exc}") from exc
    except Exception:
        if dirfd >= 0:
            os.close(dirfd)
        raise


def _safe_open_regular_fd(path: Path, max_bytes: int = MAX_SAFETENSORS_SHARD_BYTES) -> tuple[int, int]:
    """Fail-closed regular file open walking every ancestor with O_DIRECTORY|O_NOFOLLOW."""
    p_str = str(path)
    require(len(p_str) > 0 and "\x00" not in p_str, "IO_BAD_PATH", "empty/invalid path")
    is_abs = p_str.startswith("/")
    parts = [seg for seg in p_str.split("/") if seg and seg != "."]
    require(len(parts) > 0, "IO_BAD_PATH", f"invalid file path {path.name!r}")
    for seg in parts:
        require(seg != "..", "IO_PATH_TRAVERSAL", f"parent traversal rejected in {path.name!r}")
    flags_dir = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    flags_leaf = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    dirfd = os.open("/" if is_abs else ".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    cur_seg = ""
    try:
        for seg in parts[:-1]:
            cur_seg = seg
            nxt = os.open(seg, flags_dir, dir_fd=dirfd)
            os.close(dirfd)
            dirfd = nxt
        cur_seg = parts[-1]
        fd = os.open(parts[-1], flags_leaf, dir_fd=dirfd)
        try:
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode), "IO_NOT_REGULAR", f"{path.name} is not a regular file")
            require(0 <= st.st_size <= max_bytes, "IO_TOO_LARGE", f"{path.name} exceeds {max_bytes} B")
            return fd, int(st.st_size)
        except Exception:
            os.close(fd)
            raise
    except OSError as exc:
        is_sym = exc.errno == errno.ELOOP
        if not is_sym and exc.errno == errno.ENOTDIR and dirfd >= 0 and cur_seg:
            try:
                is_sym = stat.S_ISLNK(os.lstat(cur_seg, dir_fd=dirfd).st_mode)
            except OSError:
                is_sym = False
        code = "IO_SYMLINK_REJECTED" if is_sym else "IO_OPEN_FAILED"
        raise Eka1AdapterError(code, f"fail-closed open rejected {path.name}: {exc}") from exc
    finally:
        if dirfd >= 0:
            os.close(dirfd)


def safe_read_bytes(path: Path, max_bytes: int = 64 * MIB) -> bytes:
    fd, fsize = _safe_open_regular_fd(path, max_bytes=max_bytes)
    try:
        chunks: list[bytes] = []
        tot = 0
        while True:
            blk = os.read(fd, 4 * MIB)
            if not blk:
                break
            tot += len(blk)
            require(tot <= max_bytes, "IO_TOO_LARGE", f"{path.name} read exceeded limit")
            chunks.append(blk)
        st_post = os.fstat(fd)
        require(tot == fsize and st_post.st_size == fsize, "IO_SIZE_CHANGED", f"{path.name} size changed")
        return b"".join(chunks)
    finally:
        os.close(fd)


def safe_atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomic symlink-safe write via dirfd O_DIRECTORY|O_NOFOLLOW + unique O_EXCL tmp + fsync."""
    name = path.name
    require(len(name) > 0 and name not in (".", "..") and "/" not in name, "IO_BAD_PATH", f"bad filename {name!r}")
    parent_fd = _safe_open_dir_fd(path.parent)
    tmp_name = f".{name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = -1
    try:
        fd = os.open(tmp_name, flags, 0o600, dir_fd=parent_fd)
        mv = memoryview(data)
        sent = 0
        while sent < len(mv):
            n = os.write(fd, mv[sent:])
            require(n > 0, "IO_SHORT_WRITE", f"short write on {name}")
            sent += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_name, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        os.fsync(parent_fd)
    except Exception:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp_name, dir_fd=parent_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(parent_fd)


def _ceil_mul_frac(count: int, rate: Fraction) -> int:
    require_exact_int(count, "MATH_INT", "count")
    require(count >= 0, "MATH_NEG", f"count must be >= 0, got {count}")
    return (count * rate.numerator + rate.denominator - 1) // rate.denominator


def _format_fraction_decimal(frac: Fraction, digits: int) -> str:
    """Exact integer-scaled half-up decimal formatting of a Fraction (0 floats)."""
    neg = frac < 0
    f = -frac if neg else frac
    scale = 10 ** digits
    scaled_num = f.numerator * scale
    den = f.denominator
    q, rem = divmod(scaled_num, den)
    if rem * 2 >= den:
        q += 1
    whole, frac_part = divmod(q, scale)
    sign = "-" if neg and q > 0 else ""
    return f"{sign}{whole}.{frac_part:0{digits}d}"


# ---------------------------------------------------------------------------
# EKA-1 Architecture Config & Canonical 9,910-Tensor Header Generator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Eka1ArchConfig:
    """Verified structural geometry for `soketlabs/EKA-1` (`EkaV1ForCausalLM`)."""

    vocab_size: int = 256000
    hidden_size: int = 2688
    num_hidden_layers: int = 52
    hybrid_override_pattern: str = EKA1_HYBRID_PATTERN
    # MLA geometry
    num_attention_heads: int = 32
    q_lora_rank: int = 512
    kv_lora_rank: int = 256
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    qk_layernorm: bool = True
    rotary_interleaved: bool = False
    rope_theta_num: int = 10000
    rope_theta_den: int = 1
    yarn_factor: int = 16
    yarn_orig_max_pos: int = 4096
    yarn_beta_fast: int = 32
    yarn_beta_slow: int = 1
    yarn_mscale_num: int = 1
    yarn_mscale_den: int = 1
    yarn_mscale_all_dim_num: int = 1
    yarn_mscale_all_dim_den: int = 1
    max_position_embeddings: int = 65536
    # LatentMoE geometry
    n_routed_experts: int = 128
    num_experts_per_tok: int = 6
    n_shared_experts: int = 2
    moe_latent_size: int = 1344
    moe_intermediate_size: int = 1856
    routed_scaling_factor_num: int = 5
    routed_scaling_factor_den: int = 2
    norm_topk_prob: bool = True
    # Mamba-2 geometry
    mamba_num_heads: int = 64
    mamba_head_dim: int = 64
    mamba_state_dim: int = 128
    mamba_num_groups: int = 8
    mamba_d_conv: int = 4
    # Norm epsilons (exact Fraction num/den; rms_norm_eps from config.json = 1e-6)
    rms_norm_eps_num: int = 1
    rms_norm_eps_den: int = 1000000
    mamba_norm_eps_num: int = 1
    mamba_norm_eps_den: int = 100000
    mamba_norm_eps_from_config: bool = False
    # Token / misc
    bos_token_id: int = 1
    eos_token_id: int = 2
    tie_word_embeddings: bool = False
    mtp_num_layers: int = 1

    @property
    def q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def mla_kv_latent_elems(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def shared_intermediate_size(self) -> int:
        return self.moe_intermediate_size * self.n_shared_experts

    @property
    def mamba_d_inner(self) -> int:
        return self.mamba_num_heads * self.mamba_head_dim

    @property
    def mamba_d_ssm_bc(self) -> int:
        return self.mamba_num_groups * self.mamba_state_dim

    @property
    def mamba_conv_channels(self) -> int:
        return self.mamba_d_inner + 2 * self.mamba_d_ssm_bc

    @property
    def mamba_in_proj_dim(self) -> int:
        return 2 * self.mamba_d_inner + 2 * self.mamba_d_ssm_bc + self.mamba_num_heads

    @property
    def mamba_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, ch in enumerate(self.hybrid_override_pattern) if ch == "M")

    @property
    def moe_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, ch in enumerate(self.hybrid_override_pattern) if ch == "E")

    @property
    def mla_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, ch in enumerate(self.hybrid_override_pattern) if ch == "*")

    @property
    def n_mamba_layers(self) -> int:
        return len(self.mamba_layer_indices)

    @property
    def n_moe_layers(self) -> int:
        return len(self.moe_layer_indices)

    @property
    def n_mla_layers(self) -> int:
        return len(self.mla_layer_indices)

    def linear_dims(self) -> tuple[int, ...]:
        return (
            self.hidden_size,
            self.vocab_size,
            self.moe_latent_size,
            self.moe_intermediate_size,
            self.shared_intermediate_size,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.mla_kv_latent_elems,
            self.num_attention_heads * self.q_head_dim,
            self.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim),
            self.num_attention_heads * self.v_head_dim,
            self.mamba_d_inner,
            self.mamba_d_ssm_bc,
            self.mamba_in_proj_dim,
            self.mamba_num_heads,
            self.n_routed_experts,
        )

    def validate(self, *, require_h64_all: bool = True) -> dict[str, Any]:
        for name, val in (
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("q_lora_rank", self.q_lora_rank),
            ("kv_lora_rank", self.kv_lora_rank),
            ("qk_nope_head_dim", self.qk_nope_head_dim),
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("v_head_dim", self.v_head_dim),
            ("n_routed_experts", self.n_routed_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("n_shared_experts", self.n_shared_experts),
            ("moe_latent_size", self.moe_latent_size),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("mamba_num_heads", self.mamba_num_heads),
            ("mamba_head_dim", self.mamba_head_dim),
            ("mamba_state_dim", self.mamba_state_dim),
            ("mamba_num_groups", self.mamba_num_groups),
            ("mamba_d_conv", self.mamba_d_conv),
            ("max_position_embeddings", self.max_position_embeddings),
        ):
            require_exact_int(val, "ERR_CONFIG_TYPE", name)
            require(val > 0, "ERR_CONFIG_RANGE", f"{name} must be > 0, got {val}")

        require(
            len(self.hybrid_override_pattern) == self.num_hidden_layers,
            "ERR_PATTERN_LEN",
            f"pattern len {len(self.hybrid_override_pattern)} != num_hidden_layers {self.num_hidden_layers}",
        )
        for ch in self.hybrid_override_pattern:
            require(ch in ("M", "E", "*"), "ERR_PATTERN_CHAR", f"unexpected pattern char {ch!r}")
        require(
            self.n_mla_layers > 0 and self.n_moe_layers > 0 and self.n_mamba_layers > 0,
            "ERR_HYBRID_EMPTY",
            "hybrid pattern must contain M, E, and * layers",
        )
        require(
            self.num_experts_per_tok <= self.n_routed_experts,
            "ERR_TOPK_RANGE",
            f"top_k {self.num_experts_per_tok} > n_routed_experts {self.n_routed_experts}",
        )
        require((self.qk_rope_head_dim % 2) == 0, "ERR_MLA_DIM_MISMATCH", "qk_rope_head_dim must be even")
        require_exact_bool(self.qk_layernorm, "ERR_CONFIG_TYPE", "qk_layernorm")
        require_exact_bool(self.rotary_interleaved, "ERR_CONFIG_TYPE", "rotary_interleaved")
        require_exact_bool(self.norm_topk_prob, "ERR_CONFIG_TYPE", "norm_topk_prob")
        require_exact_bool(self.tie_word_embeddings, "ERR_CONFIG_TYPE", "tie_word_embeddings")
        require_exact_bool(self.mamba_norm_eps_from_config, "ERR_CONFIG_TYPE", "mamba_norm_eps_from_config")
        require(self.qk_layernorm is True, "ERR_MLA_QK_LN", "EKA-1 requires qk_layernorm=True")
        require_exact_int(self.rms_norm_eps_num, "ERR_CONFIG_TYPE", "rms_norm_eps_num")
        require_exact_int(self.rms_norm_eps_den, "ERR_CONFIG_TYPE", "rms_norm_eps_den")
        require(self.rms_norm_eps_num > 0 and self.rms_norm_eps_den > 0, "ERR_CONFIG_RANGE", "rms_norm_eps must be > 0")
        require_exact_int(self.mamba_norm_eps_num, "ERR_CONFIG_TYPE", "mamba_norm_eps_num")
        require_exact_int(self.mamba_norm_eps_den, "ERR_CONFIG_TYPE", "mamba_norm_eps_den")
        require(self.mamba_norm_eps_num > 0 and self.mamba_norm_eps_den > 0, "ERR_CONFIG_RANGE", "mamba_norm_eps must be > 0")

        quant_in_dims = (
            self.hidden_size,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.num_attention_heads * self.v_head_dim,
            self.moe_latent_size,
            self.moe_intermediate_size,
            self.shared_intermediate_size,
            self.mamba_d_inner,
        )
        g_quant = math.gcd(*quant_in_dims)
        g_all = math.gcd(*self.linear_dims())
        if require_h64_all:
            require(
                (g_quant % 64) == 0,
                "ERR_H64_MISALIGNED",
                f"quantized linear dims gcd={g_quant} not divisible by 64",
            )
            require(
                (self.mla_kv_latent_elems % 64) == 0,
                "ERR_MLA_DIM_MISMATCH",
                f"mla_kv_latent_elems={self.mla_kv_latent_elems} not divisible by 64",
            )
        return {
            "linear_gcd_all": g_all,
            "linear_gcd_quant_in": g_quant,
            "n_mamba_layers": self.n_mamba_layers,
            "n_moe_layers": self.n_moe_layers,
            "n_mla_layers": self.n_mla_layers,
            "mla_layer_indices": list(self.mla_layer_indices),
            "mla_kv_latent_elems": self.mla_kv_latent_elems,
            "marlin_128_unaligned_dims": sorted({d for d in self.linear_dims() if (d % 128) != 0}),
            "marlin_128_unaligned_moe_dims": [
                d for d in (self.moe_latent_size, self.moe_intermediate_size) if (d % 128) != 0
            ],
        }

    @classmethod
    def from_hf_config(cls, cfg: Mapping[str, Any]) -> "Eka1ArchConfig":
        require(isinstance(cfg, Mapping), "ERR_BAD_CONFIG", "config must be a mapping")
        require(cfg.get("model_type") == "eka_v1", "ERR_MODEL_TYPE", f"expected eka_v1, got {cfg.get('model_type')!r}")
        require(cfg.get("multi_latent_attention") is True, "ERR_NOT_MLA", "multi_latent_attention must be True")
        require(cfg.get("enable_mamba") is True, "ERR_NOT_MAMBA", "enable_mamba must be True")
        require(cfg.get("tie_word_embeddings") is False, "ERR_TIED_EMB", "EKA-1 has untied embeddings")
        rs = cfg.get("rope_scaling")
        require(isinstance(rs, Mapping) and rs.get("type") == "yarn", "ERR_ROPE_YARN", "expected YaRN rope_scaling")

        def _req_pos_frac(val: Any, name: str) -> Fraction:
            fv = require_finite_float(val, "ERR_BAD_CONFIG", name)
            require(fv > 0.0, "ERR_BAD_CONFIG", f"{name} must be > 0, got {val!r}")
            return Fraction(str(val))

        routed_sf = _req_pos_frac(cfg.get("routed_scaling_factor"), "routed_scaling_factor")
        rope_theta = _req_pos_frac(cfg.get("rope_theta"), "rope_theta")
        mscale = _req_pos_frac(rs.get("mscale"), "rope_scaling.mscale")
        mscale_all = _req_pos_frac(rs.get("mscale_all_dim"), "rope_scaling.mscale_all_dim")
        rms_eps = _req_pos_frac(cfg.get("rms_norm_eps", 1e-6), "rms_norm_eps")

        mamba_eps_present = "mamba_rms_norm_eps" in cfg
        mamba_eps = _req_pos_frac(cfg["mamba_rms_norm_eps"], "mamba_rms_norm_eps") if mamba_eps_present else Fraction(1, 100000)

        mamba_d_conv_raw = cfg.get("mamba_d_conv", cfg.get("conv_kernel", 4))
        mamba_d_conv = require_exact_int(mamba_d_conv_raw, "ERR_BAD_CONFIG", "mamba_d_conv")

        raw_pattern = cfg.get("hybrid_override_pattern")
        require(type(raw_pattern) is str and len(raw_pattern) > 0, "ERR_BAD_CONFIG", "hybrid_override_pattern must be non-empty str")

        obj = cls(
            vocab_size=require_exact_int(cfg.get("vocab_size"), "ERR_BAD_CONFIG", "vocab_size"),
            hidden_size=require_exact_int(cfg.get("hidden_size"), "ERR_BAD_CONFIG", "hidden_size"),
            num_hidden_layers=require_exact_int(cfg.get("num_hidden_layers"), "ERR_BAD_CONFIG", "num_hidden_layers"),
            hybrid_override_pattern=raw_pattern,
            num_attention_heads=require_exact_int(cfg.get("num_attention_heads"), "ERR_BAD_CONFIG", "num_attention_heads"),
            q_lora_rank=require_exact_int(cfg.get("q_lora_rank"), "ERR_BAD_CONFIG", "q_lora_rank"),
            kv_lora_rank=require_exact_int(cfg.get("kv_lora_rank"), "ERR_BAD_CONFIG", "kv_lora_rank"),
            qk_nope_head_dim=require_exact_int(cfg.get("qk_nope_head_dim"), "ERR_BAD_CONFIG", "qk_nope_head_dim"),
            qk_rope_head_dim=require_exact_int(cfg.get("qk_rope_head_dim"), "ERR_BAD_CONFIG", "qk_rope_head_dim"),
            v_head_dim=require_exact_int(cfg.get("v_head_dim"), "ERR_BAD_CONFIG", "v_head_dim"),
            qk_layernorm=require_exact_bool(cfg.get("qk_layernorm"), "ERR_BAD_CONFIG", "qk_layernorm"),
            rotary_interleaved=require_exact_bool(
                cfg.get("rotary_interleaved", False), "ERR_BAD_CONFIG", "rotary_interleaved"
            ),
            rope_theta_num=rope_theta.numerator,
            rope_theta_den=rope_theta.denominator,
            yarn_factor=require_exact_int(rs.get("factor"), "ERR_BAD_CONFIG", "rope_scaling.factor"),
            yarn_orig_max_pos=require_exact_int(
                rs.get("original_max_position_embeddings"), "ERR_BAD_CONFIG", "original_max_position_embeddings"
            ),
            yarn_beta_fast=require_exact_int(rs.get("beta_fast"), "ERR_BAD_CONFIG", "beta_fast"),
            yarn_beta_slow=require_exact_int(rs.get("beta_slow"), "ERR_BAD_CONFIG", "beta_slow"),
            yarn_mscale_num=mscale.numerator,
            yarn_mscale_den=mscale.denominator,
            yarn_mscale_all_dim_num=mscale_all.numerator,
            yarn_mscale_all_dim_den=mscale_all.denominator,
            max_position_embeddings=require_exact_int(
                cfg.get("max_position_embeddings"), "ERR_BAD_CONFIG", "max_position_embeddings"
            ),
            n_routed_experts=require_exact_int(cfg.get("n_routed_experts"), "ERR_BAD_CONFIG", "n_routed_experts"),
            num_experts_per_tok=require_exact_int(
                cfg.get("num_experts_per_tok"), "ERR_BAD_CONFIG", "num_experts_per_tok"
            ),
            n_shared_experts=require_exact_int(cfg.get("n_shared_experts"), "ERR_BAD_CONFIG", "n_shared_experts"),
            moe_latent_size=require_exact_int(cfg.get("moe_latent_size"), "ERR_BAD_CONFIG", "moe_latent_size"),
            moe_intermediate_size=require_exact_int(
                cfg.get("moe_intermediate_size"), "ERR_BAD_CONFIG", "moe_intermediate_size"
            ),
            routed_scaling_factor_num=routed_sf.numerator,
            routed_scaling_factor_den=routed_sf.denominator,
            norm_topk_prob=require_exact_bool(cfg.get("norm_topk_prob"), "ERR_BAD_CONFIG", "norm_topk_prob"),
            mamba_num_heads=require_exact_int(cfg.get("mamba_num_heads"), "ERR_BAD_CONFIG", "mamba_num_heads"),
            mamba_head_dim=require_exact_int(cfg.get("mamba_head_dim"), "ERR_BAD_CONFIG", "mamba_head_dim"),
            mamba_state_dim=require_exact_int(cfg.get("mamba_state_dim"), "ERR_BAD_CONFIG", "mamba_state_dim"),
            mamba_num_groups=require_exact_int(cfg.get("mamba_num_groups"), "ERR_BAD_CONFIG", "mamba_num_groups"),
            mamba_d_conv=mamba_d_conv,
            rms_norm_eps_num=rms_eps.numerator,
            rms_norm_eps_den=rms_eps.denominator,
            mamba_norm_eps_num=mamba_eps.numerator,
            mamba_norm_eps_den=mamba_eps.denominator,
            mamba_norm_eps_from_config=mamba_eps_present,
            bos_token_id=require_exact_int(cfg.get("bos_token_id"), "ERR_BAD_CONFIG", "bos_token_id"),
            eos_token_id=require_exact_int(cfg.get("eos_token_id"), "ERR_BAD_CONFIG", "eos_token_id"),
            tie_word_embeddings=require_exact_bool(
                cfg.get("tie_word_embeddings"), "ERR_BAD_CONFIG", "tie_word_embeddings"
            ),
            mtp_num_layers=require_exact_int(cfg.get("mtp_num_layers", 0), "ERR_BAD_CONFIG", "mtp_num_layers"),
        )
        obj.validate(require_h64_all=True)
        return obj


def build_canonical_eka1_header_map(
    cfg: Eka1ArchConfig | None = None,
    *,
    include_mtp: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build the exact canonical safetensors header schema for `soketlabs/EKA-1` (9,910 tensors)."""
    c = Eka1ArchConfig() if cfg is None else cfg
    c.validate(require_h64_all=True)
    H = c.hidden_size
    V = c.vocab_size
    d_lat = c.moe_latent_size
    d_int = c.moe_intermediate_size
    d_sh = c.shared_intermediate_size
    d_in = c.mamba_d_inner
    d_bc = c.mamba_d_ssm_bc
    n_h = c.mamba_num_heads
    k_c = c.mamba_d_conv
    q_up_out = c.num_attention_heads * c.q_head_dim
    kv_up_out = c.num_attention_heads * (c.qk_nope_head_dim + c.v_head_dim)
    o_in = c.num_attention_heads * c.v_head_dim

    hdr: dict[str, dict[str, Any]] = {
        "model.embedding.word_embeddings.weight": {"dtype": "BF16", "shape": [V, H]},
        "output_layer.weight": {"dtype": "BF16", "shape": [V, H]},
        "model.decoder.final_norm.weight": {"dtype": "BF16", "shape": [H]},
    }
    for l_idx in c.mla_layer_indices:
        p = f"model.decoder.layers.{l_idx}"
        hdr[f"{p}.input_layernorm.weight"] = {"dtype": "BF16", "shape": [H]}
        hdr[f"{p}.self_attention.linear_q_down_proj.weight"] = {"dtype": "BF16", "shape": [c.q_lora_rank, H]}
        hdr[f"{p}.self_attention.q_layernorm.weight"] = {"dtype": "BF16", "shape": [c.q_lora_rank]}
        hdr[f"{p}.self_attention.linear_q_up_proj.weight"] = {"dtype": "BF16", "shape": [q_up_out, c.q_lora_rank]}
        hdr[f"{p}.self_attention.linear_kv_down_proj.weight"] = {"dtype": "BF16", "shape": [c.mla_kv_latent_elems, H]}
        hdr[f"{p}.self_attention.kv_layernorm.weight"] = {"dtype": "BF16", "shape": [c.kv_lora_rank]}
        hdr[f"{p}.self_attention.linear_kv_up_proj.weight"] = {"dtype": "BF16", "shape": [kv_up_out, c.kv_lora_rank]}
        hdr[f"{p}.self_attention.linear_proj.weight"] = {"dtype": "BF16", "shape": [H, o_in]}

    for l_idx in c.moe_layer_indices:
        p = f"model.decoder.layers.{l_idx}"
        hdr[f"{p}.pre_mlp_layernorm.weight"] = {"dtype": "BF16", "shape": [H]}
        hdr[f"{p}.mlp.router.weight"] = {"dtype": "BF16", "shape": [c.n_routed_experts, H]}
        hdr[f"{p}.mlp.router.e_score_correction_bias"] = {"dtype": "F32", "shape": [c.n_routed_experts]}
        hdr[f"{p}.mlp.fc1_latent_proj.weight"] = {"dtype": "BF16", "shape": [d_lat, H]}
        hdr[f"{p}.mlp.fc1_latent_norm.weight"] = {"dtype": "BF16", "shape": [d_lat]}
        hdr[f"{p}.mlp.fc2_latent_norm.weight"] = {"dtype": "BF16", "shape": [d_lat]}
        hdr[f"{p}.mlp.fc2_latent_proj.weight"] = {"dtype": "BF16", "shape": [H, d_lat]}
        hdr[f"{p}.mlp.shared_experts.linear_fc1.gate_proj.weight"] = {"dtype": "BF16", "shape": [d_sh, H]}
        hdr[f"{p}.mlp.shared_experts.linear_fc1.up_proj.weight"] = {"dtype": "BF16", "shape": [d_sh, H]}
        hdr[f"{p}.mlp.shared_experts.linear_fc2.weight"] = {"dtype": "BF16", "shape": [H, d_sh]}
        for e_idx in range(c.n_routed_experts):
            ep = f"{p}.mlp.experts.{e_idx}"
            hdr[f"{ep}.linear_fc1.gate_proj.weight"] = {"dtype": "BF16", "shape": [d_int, d_lat]}
            hdr[f"{ep}.linear_fc1.up_proj.weight"] = {"dtype": "BF16", "shape": [d_int, d_lat]}
            hdr[f"{ep}.linear_fc2.weight"] = {"dtype": "BF16", "shape": [d_lat, d_int]}

    for l_idx in c.mamba_layer_indices:
        p = f"model.decoder.layers.{l_idx}"
        hdr[f"{p}.mixer.in_proj.layer_norm_weight"] = {"dtype": "BF16", "shape": [H]}
        hdr[f"{p}.mixer.in_proj.weight.z"] = {"dtype": "BF16", "shape": [d_in, H]}
        hdr[f"{p}.mixer.in_proj.weight.x"] = {"dtype": "BF16", "shape": [d_in, H]}
        hdr[f"{p}.mixer.in_proj.weight.B"] = {"dtype": "BF16", "shape": [d_bc, H]}
        hdr[f"{p}.mixer.in_proj.weight.C"] = {"dtype": "BF16", "shape": [d_bc, H]}
        hdr[f"{p}.mixer.in_proj.weight.dt"] = {"dtype": "BF16", "shape": [n_h, H]}
        hdr[f"{p}.mixer.conv1d.weight.x"] = {"dtype": "BF16", "shape": [d_in, 1, k_c]}
        hdr[f"{p}.mixer.conv1d.weight.B"] = {"dtype": "BF16", "shape": [d_bc, 1, k_c]}
        hdr[f"{p}.mixer.conv1d.weight.C"] = {"dtype": "BF16", "shape": [d_bc, 1, k_c]}
        hdr[f"{p}.mixer.conv1d.bias.x"] = {"dtype": "BF16", "shape": [d_in]}
        hdr[f"{p}.mixer.conv1d.bias.B"] = {"dtype": "BF16", "shape": [d_bc]}
        hdr[f"{p}.mixer.conv1d.bias.C"] = {"dtype": "BF16", "shape": [d_bc]}
        hdr[f"{p}.mixer.A_log"] = {"dtype": "BF16", "shape": [n_h]}
        hdr[f"{p}.mixer.D"] = {"dtype": "BF16", "shape": [n_h]}
        hdr[f"{p}.mixer.dt_bias"] = {"dtype": "BF16", "shape": [n_h]}
        hdr[f"{p}.mixer.norm.weight"] = {"dtype": "BF16", "shape": [d_in]}
        hdr[f"{p}.mixer.out_proj.weight"] = {"dtype": "BF16", "shape": [H, d_in]}

    if include_mtp and c.mtp_num_layers > 0:
        for m_i in range(c.mtp_num_layers):
            mp = f"mtp.layers.{m_i}"
            tl = f"{mp}.transformer_layer"
            hdr[f"{mp}.eh_proj.weight"] = {"dtype": "BF16", "shape": [H, 2 * H]}
            hdr[f"{mp}.enorm.weight"] = {"dtype": "BF16", "shape": [H]}
            hdr[f"{mp}.hnorm.weight"] = {"dtype": "BF16", "shape": [H]}
            hdr[f"{mp}.final_layernorm.weight"] = {"dtype": "BF16", "shape": [H]}
            hdr[f"{tl}.input_layernorm.weight"] = {"dtype": "BF16", "shape": [H]}
            hdr[f"{tl}.self_attention.linear_q_down_proj.weight"] = {"dtype": "BF16", "shape": [c.q_lora_rank, H]}
            hdr[f"{tl}.self_attention.q_layernorm.weight"] = {"dtype": "BF16", "shape": [c.q_lora_rank]}
            hdr[f"{tl}.self_attention.linear_q_up_proj.weight"] = {"dtype": "BF16", "shape": [q_up_out, c.q_lora_rank]}
            hdr[f"{tl}.self_attention.linear_kv_down_proj.weight"] = {"dtype": "BF16", "shape": [c.mla_kv_latent_elems, H]}
            hdr[f"{tl}.self_attention.kv_layernorm.weight"] = {"dtype": "BF16", "shape": [c.kv_lora_rank]}
            hdr[f"{tl}.self_attention.linear_kv_up_proj.weight"] = {"dtype": "BF16", "shape": [kv_up_out, c.kv_lora_rank]}
            hdr[f"{tl}.self_attention.linear_proj.weight"] = {"dtype": "BF16", "shape": [H, o_in]}
            hdr[f"{tl}.pre_mlp_layernorm.weight"] = {"dtype": "BF16", "shape": [H]}
            hdr[f"{tl}.mlp.router.weight"] = {"dtype": "BF16", "shape": [c.n_routed_experts, H]}
            hdr[f"{tl}.mlp.router.e_score_correction_bias"] = {"dtype": "F32", "shape": [c.n_routed_experts]}
            hdr[f"{tl}.mlp.fc1_latent_proj.weight"] = {"dtype": "BF16", "shape": [d_lat, H]}
            hdr[f"{tl}.mlp.fc1_latent_norm.weight"] = {"dtype": "BF16", "shape": [d_lat]}
            hdr[f"{tl}.mlp.fc2_latent_norm.weight"] = {"dtype": "BF16", "shape": [d_lat]}
            hdr[f"{tl}.mlp.fc2_latent_proj.weight"] = {"dtype": "BF16", "shape": [H, d_lat]}
            hdr[f"{tl}.mlp.shared_experts.linear_fc1.gate_proj.weight"] = {"dtype": "BF16", "shape": [d_sh, H]}
            hdr[f"{tl}.mlp.shared_experts.linear_fc1.up_proj.weight"] = {"dtype": "BF16", "shape": [d_sh, H]}
            hdr[f"{tl}.mlp.shared_experts.linear_fc2.weight"] = {"dtype": "BF16", "shape": [H, d_sh]}
            for e_idx in range(c.n_routed_experts):
                ep = f"{tl}.mlp.experts.{e_idx}"
                hdr[f"{ep}.linear_fc1.gate_proj.weight"] = {"dtype": "BF16", "shape": [d_int, d_lat]}
                hdr[f"{ep}.linear_fc1.up_proj.weight"] = {"dtype": "BF16", "shape": [d_int, d_lat]}
                hdr[f"{ep}.linear_fc2.weight"] = {"dtype": "BF16", "shape": [d_lat, d_int]}
    return hdr


@dataclass(frozen=True)
class TensorPlanEntry:
    name: str
    role: str
    category: str
    codec: str | None  # None iff stripped
    placement: str  # "GPU", "CPU", "STRIPPED"
    shape: tuple[int, ...]
    dtype: str
    num_params: int
    packed_bytes: int
    layer_idx: int | None
    expert_idx: int | None


# ---------------------------------------------------------------------------
# Eka1MLALatentMoEAdapter: Fail-Closed Classifier, Schema Auditor & Budget Oracle
# ---------------------------------------------------------------------------

_RX_LAYER = re.compile(r"^model\.decoder\.layers\.(\d+)\.(.+)$")
_RX_EXPERT = re.compile(r"^mlp\.experts\.(\d+)\.(.+)$")
_RX_DS_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


class Eka1MLALatentMoEAdapter:
    """Fail-closed A3-MLA + LatentMoE + A2-Mamba-2 adapter for `soketlabs/EKA-1`."""

    def __init__(
        self,
        cfg: Eka1ArchConfig | None = None,
        *,
        router_codec: str = "FP32_RAW",
        codec_sensitive: str = "E8_H64",
        codec_moe: str = "D4_SHIFT256_H64",
        codec_lm_head: str = "E8_H64",
        codec_embed: str = "MXFP8_G32",
        require_h64_all: bool = True,
    ) -> None:
        self.cfg = Eka1ArchConfig() if cfg is None else cfg
        self.cfg.validate(require_h64_all=require_h64_all)
        require(
            router_codec in ROUTER_PROTECTED_CODECS,
            "ERR_ROUTER_UNDERQUANTIZED",
            f"router_codec {router_codec!r} violates FP32/MXFP8 protection floor {sorted(ROUTER_PROTECTED_CODECS)}",
        )
        for label, cname in (
            ("sensitive", codec_sensitive),
            ("moe", codec_moe),
            ("lm_head", codec_lm_head),
            ("embed", codec_embed),
        ):
            require(cname in CODEC_RATES, "ERR_UNKNOWN_CODEC", f"unknown {label} codec {cname!r}")
        self.router_codec = router_codec
        self.codec_sensitive = codec_sensitive
        self.codec_moe = codec_moe
        self.codec_lm_head = codec_lm_head
        self.codec_embed = codec_embed
        self._mamba_set = frozenset(self.cfg.mamba_layer_indices)
        self._moe_set = frozenset(self.cfg.moe_layer_indices)
        self._mla_set = frozenset(self.cfg.mla_layer_indices)

    def build_v5_routing_fields(self, *, allow_extended_v5_enums: bool = True) -> dict[str, int]:
        """Build `.slqw v5` 8-uint32 routing metadata for EKA-1.

        Emits `global_head_dim = mla_kv_latent_elems` (320 = kv_lora_rank + qk_rope_head_dim)
        and `attn_mask = ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA` (0x25 = 37)
        so absorbed MLA KV sizes as `n_global_attn_layers * 1 * 320 = 1,920 elems/tok`.
        Passing opt-in `allow_extended_v5_enums=False` enforces legacy 9 / 0x1F bounds.
        """
        require_exact_bool(allow_extended_v5_enums, "ERR_BAD_CONFIG", "allow_extended_v5_enums")
        family_id = EKA1_FAMILY_ID
        attn_mask = EKA1_ATTN_MASK
        require(
            (attn_mask & ~SV_ATTN_MASK_VALID) == 0,
            "SLQW5_BAD_ATTN_MASK",
            f"invalid attn_mask 0x{attn_mask:x}",
        )
        if not allow_extended_v5_enums:
            require(
                family_id <= LEGACY_SV_FAMILY_MAX and (attn_mask & ~LEGACY_SV_ATTN_MASK_VALID) == 0,
                "SLQW_HEADER_ENUM_BUMP_REQUIRED",
                (
                    f"EKA-1 requires SV_FAMILY_MAX>=10 & SV_ATTN_MASK_VALID>=0x3F: family_id={family_id} > "
                    f"legacy {LEGACY_SV_FAMILY_MAX}, attn_mask=0x{attn_mask:02x} outside legacy 0x{LEGACY_SV_ATTN_MASK_VALID:02x}"
                ),
            )
        return {
            "family_id": family_id,
            "attn_mask": attn_mask,
            "ssm_kind": SSM_KIND_IDS["mamba2"],
            "ffn_act": FFN_ACT_IDS["silu"],
            "n_global_attn_layers": self.cfg.n_mla_layers,
            "n_ssm_layers": self.cfg.n_mamba_layers,
            "swa_window": 0,
            "global_head_dim": self.cfg.mla_kv_latent_elems,
        }

    def build_v5_manifest_extensions(
        self,
        *,
        observed_router_weight_dtype: str | None = None,
        observed_router_bias_dtype: str | None = None,
    ) -> dict[str, Any]:
        """Structured MLA + LatentMoE + Mamba-2 manifest metadata for runtime & verifier."""
        rms_eps_frac = Fraction(self.cfg.rms_norm_eps_num, self.cfg.rms_norm_eps_den)
        mamba_eps_frac = Fraction(self.cfg.mamba_norm_eps_num, self.cfg.mamba_norm_eps_den)
        rw_dt = "NOT_OBSERVED" if observed_router_weight_dtype is None else observed_router_weight_dtype
        rb_dt = "NOT_OBSERVED" if observed_router_bias_dtype is None else observed_router_bias_dtype
        if rw_dt == "BF16" and self.router_codec == "FP32_RAW":
            router_promotion = "BF16_to_FP32_RAW_lossless_upcast"
        elif rw_dt in ("F32", "FP32") and self.router_codec == "FP32_RAW":
            router_promotion = f"{rw_dt}_to_FP32_RAW_exact_copy"
        elif rw_dt == "NOT_OBSERVED":
            router_promotion = "NOT_OBSERVED"
        else:
            router_promotion = f"{rw_dt}_to_{self.router_codec}"
        return {
            "header_contract": dict(HEADER_ABI_CONTRACT),
            "mla_ext": {
                "layer_indices": list(self.cfg.mla_layer_indices),
                "num_attention_heads": self.cfg.num_attention_heads,
                "global_kv_heads": 1,
                "global_head_dim": self.cfg.mla_kv_latent_elems,
                "global_k_eq_v": True,
                "q_head_dim": self.cfg.q_head_dim,
                "q_lora_rank": self.cfg.q_lora_rank,
                "kv_lora_rank": self.cfg.kv_lora_rank,
                "qk_nope_head_dim": self.cfg.qk_nope_head_dim,
                "qk_rope_head_dim": self.cfg.qk_rope_head_dim,
                "v_head_dim": self.cfg.v_head_dim,
                "compressed_kv_elems_per_tok_per_layer": self.cfg.mla_kv_latent_elems,
                "qk_layernorm": self.cfg.qk_layernorm,
                "rms_norm_eps_fraction": f"{rms_eps_frac.numerator}/{rms_eps_frac.denominator}",
                "rotary_interleaved": self.cfg.rotary_interleaved,
                "megatron_interleaved_pair_rope": self.cfg.rotary_interleaved,
                "rope_pairing_mode": "interleaved_even_odd" if self.cfg.rotary_interleaved else "half_split",
                "rope_scaling": {
                    "type": "yarn",
                    "factor": self.cfg.yarn_factor,
                    "original_max_position_embeddings": self.cfg.yarn_orig_max_pos,
                    "beta_fast": self.cfg.yarn_beta_fast,
                    "beta_slow": self.cfg.yarn_beta_slow,
                    "mscale": str(Fraction(self.cfg.yarn_mscale_num, self.cfg.yarn_mscale_den)),
                    "mscale_all_dim": str(
                        Fraction(self.cfg.yarn_mscale_all_dim_num, self.cfg.yarn_mscale_all_dim_den)
                    ),
                },
            },
            "latent_moe_ext": {
                "layer_indices": list(self.cfg.moe_layer_indices),
                "n_routed_experts": self.cfg.n_routed_experts,
                "num_experts_per_tok": self.cfg.num_experts_per_tok,
                "n_shared_experts": self.cfg.n_shared_experts,
                "moe_latent_size": self.cfg.moe_latent_size,
                "moe_intermediate_size": self.cfg.moe_intermediate_size,
                "shared_intermediate_size": self.cfg.shared_intermediate_size,
                "scoring_func": "sigmoid",
                "topk_method": "noaux_tc",
                "norm_topk_prob": self.cfg.norm_topk_prob,
                "routed_scaling_factor": str(
                    Fraction(self.cfg.routed_scaling_factor_num, self.cfg.routed_scaling_factor_den)
                ),
                "router_weight_upstream_dtype": rw_dt,
                "router_weight_codec": self.router_codec,
                "router_weight_promotion": router_promotion,
                "router_bias_upstream_dtype": rb_dt,
                "router_bias_codec": "FP32_RAW",
                "upstream_config_has_moe_router_dtype": False,
            },
            "mamba2_ext": {
                "layer_indices": list(self.cfg.mamba_layer_indices),
                "mamba_num_heads": self.cfg.mamba_num_heads,
                "mamba_head_dim": self.cfg.mamba_head_dim,
                "mamba_state_dim": self.cfg.mamba_state_dim,
                "mamba_num_groups": self.cfg.mamba_num_groups,
                "mamba_d_conv": self.cfg.mamba_d_conv,
                "split_in_proj_order": ["z", "x", "B", "C", "dt"],
                "split_conv1d_order": ["x", "B", "C"],
                "norm_eps_fraction": f"{mamba_eps_frac.numerator}/{mamba_eps_frac.denominator}",
                "norm_eps_source": (
                    "config_json:mamba_rms_norm_eps"
                    if self.cfg.mamba_norm_eps_from_config
                    else "mamba2_default_1e-5_not_in_config_json"
                ),
            },
        }

    def _make_entry(
        self,
        name: str,
        role: str,
        category: str,
        codec: str | None,
        placement: str,
        shape: tuple[int, ...],
        dtype: str,
        expected_shape: tuple[int, ...] | None,
        layer_idx: int | None = None,
        expert_idx: int | None = None,
        err_code: str = "ERR_SHAPE_MISMATCH",
    ) -> TensorPlanEntry:
        if expected_shape is not None:
            require(
                shape == expected_shape,
                err_code,
                f"{name}: expected shape {list(expected_shape)}, got {list(shape)}",
            )
        num_params = 1
        for d in shape:
            require_exact_int(d, "ERR_BAD_SHAPE", f"{name}.dim")
            require(d > 0, "ERR_BAD_SHAPE", f"{name} non-positive dim {d}")
            num_params *= d

        if codec is None:
            packed_bytes = 0
        else:
            rate, align = CODEC_RATES[codec]
            if len(shape) == 2 and align > 1:
                require(
                    (shape[-1] % align) == 0,
                    "ERR_H64_MISALIGNED" if align == 64 else "ERR_BLOCK_ALIGN",
                    f"{name}: shape[-1]={shape[-1]} not divisible by {align} for {codec}",
                )
            packed_bytes = _ceil_mul_frac(num_params, rate)

        return TensorPlanEntry(
            name=name,
            role=role,
            category=category,
            codec=codec,
            placement=placement,
            shape=shape,
            dtype=dtype,
            num_params=num_params,
            packed_bytes=packed_bytes,
            layer_idx=layer_idx,
            expert_idx=expert_idx,
        )

    def _classify_mla_sub(
        self,
        name: str,
        sub: str,
        shape: tuple[int, ...],
        dtype: str,
        layer_idx: int,
    ) -> TensorPlanEntry | None:
        c = self.cfg
        H = c.hidden_size
        q_up_out = c.num_attention_heads * c.q_head_dim
        kv_up_out = c.num_attention_heads * (c.qk_nope_head_dim + c.v_head_dim)
        o_in = c.num_attention_heads * c.v_head_dim

        table: dict[str, tuple[str, str, str, tuple[int, ...]]] = {
            "input_layernorm.weight": ("MLA_INPUT_LN", "NORM_BIAS_CONV_RAW", "FP32_RAW", (H,)),
            "self_attention.linear_q_down_proj.weight": ("MLA_Q_DOWN", "MLA_PROJ", self.codec_sensitive, (c.q_lora_rank, H)),
            "self_attention.q_layernorm.weight": ("MLA_Q_LN", "NORM_BIAS_CONV_RAW", "FP32_RAW", (c.q_lora_rank,)),
            "self_attention.linear_q_up_proj.weight": ("MLA_Q_UP", "MLA_PROJ", self.codec_sensitive, (q_up_out, c.q_lora_rank)),
            "self_attention.linear_kv_down_proj.weight": ("MLA_KV_DOWN", "MLA_PROJ", self.codec_sensitive, (c.mla_kv_latent_elems, H)),
            "self_attention.kv_layernorm.weight": ("MLA_KV_LN", "NORM_BIAS_CONV_RAW", "FP32_RAW", (c.kv_lora_rank,)),
            "self_attention.linear_kv_up_proj.weight": ("MLA_KV_UP", "MLA_PROJ", self.codec_sensitive, (kv_up_out, c.kv_lora_rank)),
            "self_attention.linear_proj.weight": ("MLA_O_PROJ", "MLA_PROJ", self.codec_sensitive, (H, o_in)),
        }
        if sub not in table:
            return None
        role, cat, codec, exp_shape = table[sub]
        return self._make_entry(
            name, role, cat, codec, "GPU", shape, dtype, exp_shape,
            layer_idx=layer_idx, err_code="ERR_MLA_DIM_MISMATCH",
        )

    def _classify_deepseek_mla_alias(
        self,
        name: str,
        sub: str,
        shape: tuple[int, ...],
        dtype: str,
        layer_idx: int,
    ) -> TensorPlanEntry | None:
        require(
            0 <= layer_idx < self.cfg.num_hidden_layers,
            "ERR_LAYER_OOB",
            f"{name}: alias layer {layer_idx} OOB [0, {self.cfg.num_hidden_layers})",
        )
        require(
            layer_idx in self._mla_set,
            "ERR_UNKNOWN_MLA_TENSOR",
            f"{name}: alias layer {layer_idx} is not an MLA layer",
        )
        alias_map = {
            "input_layernorm.weight": "input_layernorm.weight",
            "self_attn.q_a_proj.weight": "self_attention.linear_q_down_proj.weight",
            "self_attn.q_a_layernorm.weight": "self_attention.q_layernorm.weight",
            "self_attn.q_b_proj.weight": "self_attention.linear_q_up_proj.weight",
            "self_attn.kv_a_proj_with_mqa.weight": "self_attention.linear_kv_down_proj.weight",
            "self_attn.kv_a_layernorm.weight": "self_attention.kv_layernorm.weight",
            "self_attn.kv_b_proj.weight": "self_attention.linear_kv_up_proj.weight",
            "self_attn.o_proj.weight": "self_attention.linear_proj.weight",
        }
        mapped = alias_map.get(sub)
        if mapped is None:
            return None
        return self._classify_mla_sub(name, mapped, shape, dtype, layer_idx)

    def _classify_latent_moe_sub(
        self,
        name: str,
        sub: str,
        shape: tuple[int, ...],
        dtype: str,
        layer_idx: int,
        router_codec_override: str | None = None,
        norm_codec_override: str | None = None,
    ) -> TensorPlanEntry | None:
        c = self.cfg
        H = c.hidden_size
        d_lat = c.moe_latent_size
        d_int = c.moe_intermediate_size
        d_sh = c.shared_intermediate_size
        E_n = c.n_routed_experts

        eff_router_codec = self.router_codec if router_codec_override is None else router_codec_override
        eff_norm_codec = "FP32_RAW" if norm_codec_override is None else norm_codec_override

        if sub == "mlp.router.weight":
            require(
                eff_router_codec in ROUTER_PROTECTED_CODECS,
                "ERR_ROUTER_UNDERQUANTIZED",
                f"{name}: router codec {eff_router_codec!r} below FP32/MXFP8 floor",
            )
            require(
                dtype in ("BF16", "F32", "FP32"),
                "ERR_ROUTER_WEIGHT_DTYPE",
                f"{name}: unexpected upstream router.weight dtype {dtype!r} (expected BF16/F32)",
            )
            return self._make_entry(
                name, "LATENT_MOE_ROUTER_WEIGHT", "ROUTER_GATE", eff_router_codec, "GPU",
                shape, dtype, (E_n, H), layer_idx=layer_idx, err_code="ERR_LATENT_MOE_DIM",
            )

        if sub == "mlp.router.e_score_correction_bias":
            require(
                eff_norm_codec == "FP32_RAW",
                "ERR_ROUTER_UNDERQUANTIZED",
                f"{name}: router e_score_correction_bias must stay FP32_RAW, got {eff_norm_codec!r}",
            )
            require(
                dtype in ("F32", "FP32"),
                "ERR_ROUTER_BIAS_DTYPE",
                f"{name}: upstream e_score_correction_bias must be F32, got {dtype!r}",
            )
            return self._make_entry(
                name, "LATENT_MOE_ROUTER_BIAS", "NORM_BIAS_CONV_RAW", "FP32_RAW", "GPU",
                shape, dtype, (E_n,), layer_idx=layer_idx, err_code="ERR_LATENT_MOE_DIM",
            )

        if sub in ("pre_mlp_layernorm.weight", "mlp.fc1_latent_norm.weight", "mlp.fc2_latent_norm.weight"):
            require(
                eff_norm_codec == "FP32_RAW",
                "ERR_NORM_UNDERQUANTIZED",
                f"{name}: norm must stay FP32_RAW, got {eff_norm_codec!r}",
            )
            exp_sh = (H,) if sub == "pre_mlp_layernorm.weight" else (d_lat,)
            role = (
                "MOE_PRE_LN"
                if sub == "pre_mlp_layernorm.weight"
                else ("LATENT_MOE_FC1_NORM" if "fc1" in sub else "LATENT_MOE_FC2_NORM")
            )
            return self._make_entry(
                name, role, "NORM_BIAS_CONV_RAW", "FP32_RAW", "GPU",
                shape, dtype, exp_sh, layer_idx=layer_idx, err_code="ERR_LATENT_MOE_DIM",
            )

        if sub == "mlp.fc1_latent_proj.weight":
            return self._make_entry(
                name, "LATENT_MOE_FC1_PROJ", "LATENT_MOE_PROJ", self.codec_sensitive, "GPU",
                shape, dtype, (d_lat, H), layer_idx=layer_idx, err_code="ERR_LATENT_MOE_DIM",
            )
        if sub == "mlp.fc2_latent_proj.weight":
            return self._make_entry(
                name, "LATENT_MOE_FC2_PROJ", "LATENT_MOE_PROJ", self.codec_sensitive, "GPU",
                shape, dtype, (H, d_lat), layer_idx=layer_idx, err_code="ERR_LATENT_MOE_DIM",
            )

        shared_table: dict[str, tuple[str, tuple[int, ...]]] = {
            "mlp.shared_experts.linear_fc1.gate_proj.weight": ("SHARED_GATE", (d_sh, H)),
            "mlp.shared_experts.linear_fc1.up_proj.weight": ("SHARED_UP", (d_sh, H)),
            "mlp.shared_experts.linear_fc2.weight": ("SHARED_DOWN", (H, d_sh)),
        }
        if sub in shared_table:
            role, exp_sh = shared_table[sub]
            return self._make_entry(
                name, role, "SHARED_EXPERT", self.codec_sensitive, "GPU",
                shape, dtype, exp_sh, layer_idx=layer_idx, err_code="ERR_LATENT_MOE_DIM",
            )

        m_exp = _RX_EXPERT.match(sub)
        if m_exp is not None:
            e_idx = int(m_exp.group(1))
            require(0 <= e_idx < E_n, "ERR_EXPERT_INDEX", f"{name}: expert {e_idx} OOB [0, {E_n})")
            e_sub = m_exp.group(2)
            exp_table: dict[str, tuple[str, tuple[int, ...]]] = {
                "linear_fc1.gate_proj.weight": ("ROUTED_GATE", (d_int, d_lat)),
                "linear_fc1.up_proj.weight": ("ROUTED_UP", (d_int, d_lat)),
                "linear_fc2.weight": ("ROUTED_DOWN", (d_lat, d_int)),
            }
            if e_sub in exp_table:
                role, exp_sh = exp_table[e_sub]
                return self._make_entry(
                    name, role, "ROUTED_EXPERT", self.codec_moe, "GPU",
                    shape, dtype, exp_sh, layer_idx=layer_idx, expert_idx=e_idx,
                    err_code="ERR_LATENT_MOE_DIM",
                )
        return None

    def _classify_mamba2_sub(
        self,
        name: str,
        sub: str,
        shape: tuple[int, ...],
        dtype: str,
        layer_idx: int,
    ) -> TensorPlanEntry | None:
        c = self.cfg
        H = c.hidden_size
        d_in = c.mamba_d_inner
        d_bc = c.mamba_d_ssm_bc
        n_h = c.mamba_num_heads
        k_c = c.mamba_d_conv

        table: dict[str, tuple[str, str, str, tuple[int, ...]]] = {
            "mixer.in_proj.layer_norm_weight": ("MAMBA2_IN_LN", "NORM_BIAS_CONV_RAW", "FP32_RAW", (H,)),
            "mixer.in_proj.weight.z": ("MAMBA2_IN_Z", "MAMBA2_PROJ", self.codec_sensitive, (d_in, H)),
            "mixer.in_proj.weight.x": ("MAMBA2_IN_X", "MAMBA2_PROJ", self.codec_sensitive, (d_in, H)),
            "mixer.in_proj.weight.B": ("MAMBA2_IN_B", "MAMBA2_PROJ", self.codec_sensitive, (d_bc, H)),
            "mixer.in_proj.weight.C": ("MAMBA2_IN_C", "MAMBA2_PROJ", self.codec_sensitive, (d_bc, H)),
            "mixer.in_proj.weight.dt": ("MAMBA2_IN_DT", "MAMBA2_PROJ", self.codec_sensitive, (n_h, H)),
            "mixer.conv1d.weight.x": ("MAMBA2_CONV_W_X", "NORM_BIAS_CONV_RAW", "FP32_RAW", (d_in, 1, k_c)),
            "mixer.conv1d.weight.B": ("MAMBA2_CONV_W_B", "NORM_BIAS_CONV_RAW", "FP32_RAW", (d_bc, 1, k_c)),
            "mixer.conv1d.weight.C": ("MAMBA2_CONV_W_C", "NORM_BIAS_CONV_RAW", "FP32_RAW", (d_bc, 1, k_c)),
            "mixer.conv1d.bias.x": ("MAMBA2_CONV_B_X", "NORM_BIAS_CONV_RAW", "FP32_RAW", (d_in,)),
            "mixer.conv1d.bias.B": ("MAMBA2_CONV_B_B", "NORM_BIAS_CONV_RAW", "FP32_RAW", (d_bc,)),
            "mixer.conv1d.bias.C": ("MAMBA2_CONV_B_C", "NORM_BIAS_CONV_RAW", "FP32_RAW", (d_bc,)),
            "mixer.A_log": ("MAMBA2_A_LOG", "NORM_BIAS_CONV_RAW", "FP32_RAW", (n_h,)),
            "mixer.D": ("MAMBA2_D", "NORM_BIAS_CONV_RAW", "FP32_RAW", (n_h,)),
            "mixer.dt_bias": ("MAMBA2_DT_BIAS", "NORM_BIAS_CONV_RAW", "FP32_RAW", (n_h,)),
            "mixer.norm.weight": ("MAMBA2_OUT_LN", "NORM_BIAS_CONV_RAW", "FP32_RAW", (d_in,)),
            "mixer.out_proj.weight": ("MAMBA2_OUT_PROJ", "MAMBA2_PROJ", self.codec_sensitive, (H, d_in)),
        }
        if sub not in table:
            return None
        role, cat, codec, exp_sh = table[sub]
        return self._make_entry(
            name, role, cat, codec, "GPU", shape, dtype, exp_sh,
            layer_idx=layer_idx, err_code="ERR_MAMBA2_DIM",
        )

    def classify_tensor(
        self,
        name: str,
        shape: Sequence[int],
        dtype: str = "BF16",
        *,
        router_codec_override: str | None = None,
        norm_codec_override: str | None = None,
        allow_deepseek_aliases: bool = False,
    ) -> TensorPlanEntry:
        """Fail-closed exact classifier for any EKA-1 tensor (0 fallback guesses)."""
        require(type(name) is str and len(name) > 0, "ERR_UNKNOWN_TENSOR", "tensor name must be non-empty str")
        require(type(dtype) is str and len(dtype) > 0, "ERR_WEIGHT_DTYPE", f"{name}: dtype must be non-empty str")
        sh = tuple(require_exact_int(d, "ERR_BAD_SHAPE", f"{name}.dim") for d in shape)
        if name.startswith(_STRIP_PREFIXES):
            return self._make_entry(name, "STRIPPED_MTP", "STRIPPED_MTP", None, "STRIPPED", sh, dtype, None)

        # Router weight/bias keep specialized error codes before generic non-router dtype check
        m = _RX_LAYER.match(name)
        is_router_special = m is not None and m.group(2) in ("mlp.router.weight", "mlp.router.e_score_correction_bias")
        if not is_router_special:
            require(
                dtype in ALLOWED_WEIGHT_DTYPES,
                "ERR_WEIGHT_DTYPE",
                f"{name}: unsupported upstream weight dtype {dtype!r} (allowed {sorted(ALLOWED_WEIGHT_DTYPES)})",
            )

        c = self.cfg
        if name == "model.embedding.word_embeddings.weight":
            return self._make_entry(
                name, "EMBED_CPU", "EMBED_CPU", self.codec_embed, "CPU",
                sh, dtype, (c.vocab_size, c.hidden_size), err_code="ERR_EMBED_DIM",
            )
        if name == "output_layer.weight":
            return self._make_entry(
                name, "LM_HEAD", "LM_HEAD", self.codec_lm_head, "GPU",
                sh, dtype, (c.vocab_size, c.hidden_size), err_code="ERR_LMHEAD_DIM",
            )
        if name == "model.decoder.final_norm.weight":
            eff_nc = "FP32_RAW" if norm_codec_override is None else norm_codec_override
            require(eff_nc == "FP32_RAW", "ERR_NORM_UNDERQUANTIZED", f"{name} must stay FP32_RAW")
            return self._make_entry(
                name, "FINAL_NORM", "NORM_BIAS_CONV_RAW", "FP32_RAW", "GPU",
                sh, dtype, (c.hidden_size,), err_code="ERR_NORM_DIM",
            )

        if m is not None:
            l_idx = int(m.group(1))
            sub = m.group(2)
            require(0 <= l_idx < c.num_hidden_layers, "ERR_LAYER_OOB", f"{name}: layer {l_idx} OOB")
            if l_idx in self._mla_set:
                ent = self._classify_mla_sub(name, sub, sh, dtype, l_idx)
                require(ent is not None, "ERR_UNKNOWN_MLA_TENSOR", f"unexpected MLA tensor {name!r}")
                return ent
            if l_idx in self._moe_set:
                ent = self._classify_latent_moe_sub(
                    name, sub, sh, dtype, l_idx,
                    router_codec_override=router_codec_override,
                    norm_codec_override=norm_codec_override,
                )
                require(ent is not None, "ERR_UNKNOWN_MOE_TENSOR", f"unexpected LatentMoE tensor {name!r}")
                return ent
            if l_idx in self._mamba_set:
                ent = self._classify_mamba2_sub(name, sub, sh, dtype, l_idx)
                require(ent is not None, "ERR_UNKNOWN_MAMBA_TENSOR", f"unexpected Mamba-2 tensor {name!r}")
                return ent

        if allow_deepseek_aliases:
            m_ds = _RX_DS_LAYER.match(name)
            if m_ds is not None:
                l_idx = int(m_ds.group(1))
                sub = m_ds.group(2)
                ent = self._classify_deepseek_mla_alias(name, sub, sh, dtype, l_idx)
                if ent is not None:
                    return ent

        raise Eka1AdapterError("ERR_UNKNOWN_TENSOR", f"unrecognized EKA-1 tensor {name!r} shape={list(sh)}")

    def audit_checkpoint_inventory(
        self,
        header_map: Mapping[str, Mapping[str, Any]],
        *,
        require_mtp_present: bool = False,
    ) -> dict[str, Any]:
        """Classify and completeness-check every tensor in a safetensors header."""
        entries: list[TensorPlanEntry] = []
        by_category: dict[str, dict[str, int]] = {}
        by_codec: dict[str, dict[str, int]] = {}
        by_dtype: dict[str, int] = {}
        router_weight_dtypes: dict[str, int] = {}
        router_bias_dtypes: dict[str, int] = {}
        layer_roles: dict[int, set[str]] = {}
        layer_experts: dict[int, dict[int, set[str]]] = {}
        seen_top: set[str] = set()

        total_tensors = 0
        backbone_tensors = 0
        stripped_tensors = 0
        total_params = 0
        backbone_params = 0
        stripped_params = 0
        gpu_weights_bytes = 0
        cpu_embed_bytes = 0

        for k in sorted(header_map.keys()):
            if k == "__metadata__":
                continue
            meta = header_map[k]
            require(isinstance(meta, Mapping), "ERR_BAD_HEADER", f"header entry {k!r} not a dict")
            sh = tuple(require_exact_int(d, "ERR_BAD_SHAPE", f"{k}.shape") for d in meta["shape"])
            dt = str(meta["dtype"])
            ent = self.classify_tensor(k, sh, dt)
            entries.append(ent)

            total_tensors += 1
            total_params += ent.num_params
            by_dtype[dt] = by_dtype.get(dt, 0) + ent.num_params
            if ent.role == "LATENT_MOE_ROUTER_WEIGHT":
                router_weight_dtypes[dt] = router_weight_dtypes.get(dt, 0) + 1
            elif ent.role == "LATENT_MOE_ROUTER_BIAS":
                router_bias_dtypes[dt] = router_bias_dtypes.get(dt, 0) + 1

            cat_d = by_category.setdefault(ent.category, {"tensors": 0, "params": 0, "packed_bytes": 0})
            cat_d["tensors"] += 1
            cat_d["params"] += ent.num_params
            cat_d["packed_bytes"] += ent.packed_bytes

            if ent.placement == "STRIPPED":
                stripped_tensors += 1
                stripped_params += ent.num_params
            else:
                backbone_tensors += 1
                backbone_params += ent.num_params
                c_name = str(ent.codec)
                cod_d = by_codec.setdefault(c_name, {"tensors": 0, "params": 0, "packed_bytes": 0})
                cod_d["tensors"] += 1
                cod_d["params"] += ent.num_params
                cod_d["packed_bytes"] += ent.packed_bytes
                if ent.placement == "GPU":
                    gpu_weights_bytes += ent.packed_bytes
                elif ent.placement == "CPU":
                    cpu_embed_bytes += ent.packed_bytes

            if ent.layer_idx is None and ent.placement != "STRIPPED":
                seen_top.add(ent.role)
            elif ent.layer_idx is not None:
                if ent.expert_idx is not None:
                    layer_experts.setdefault(ent.layer_idx, {}).setdefault(ent.expert_idx, set()).add(ent.role)
                else:
                    layer_roles.setdefault(ent.layer_idx, set()).add(ent.role)

        for req_top in ("EMBED_CPU", "LM_HEAD", "FINAL_NORM"):
            require(req_top in seen_top, "ERR_MISSING_TOP_TENSOR", f"missing required top tensor {req_top}")

        req_mla_roles = {
            "MLA_INPUT_LN", "MLA_Q_DOWN", "MLA_Q_LN", "MLA_Q_UP",
            "MLA_KV_DOWN", "MLA_KV_LN", "MLA_KV_UP", "MLA_O_PROJ",
        }
        for idx in self.cfg.mla_layer_indices:
            missing = sorted(req_mla_roles - layer_roles.get(idx, set()))
            require(not missing, "ERR_MLA_MISSING_PROJ", f"layer {idx} missing MLA tensors: {missing}")

        req_moe_roles = {
            "MOE_PRE_LN",
            "LATENT_MOE_ROUTER_WEIGHT",
            "LATENT_MOE_ROUTER_BIAS",
            "LATENT_MOE_FC1_PROJ",
            "LATENT_MOE_FC1_NORM",
            "LATENT_MOE_FC2_NORM",
            "LATENT_MOE_FC2_PROJ",
            "SHARED_GATE",
            "SHARED_UP",
            "SHARED_DOWN",
        }
        req_exp_roles = {"ROUTED_GATE", "ROUTED_UP", "ROUTED_DOWN"}
        for idx in self.cfg.moe_layer_indices:
            missing = sorted(req_moe_roles - layer_roles.get(idx, set()))
            require(not missing, "ERR_LATENT_MOE_MISSING_PROJ", f"layer {idx} missing LatentMoE tensors: {missing}")
            exp_map = layer_experts.get(idx, {})
            require(
                len(exp_map) == self.cfg.n_routed_experts,
                "ERR_LATENT_MOE_MISSING_EXPERT",
                f"layer {idx} has {len(exp_map)}/{self.cfg.n_routed_experts} routed experts",
            )
            for e_i in range(self.cfg.n_routed_experts):
                em = sorted(req_exp_roles - exp_map.get(e_i, set()))
                require(not em, "ERR_LATENT_MOE_MISSING_EXPERT", f"layer {idx} expert {e_i} missing {em}")

        req_mamba_roles = {
            "MAMBA2_IN_LN", "MAMBA2_IN_Z", "MAMBA2_IN_X", "MAMBA2_IN_B", "MAMBA2_IN_C",
            "MAMBA2_IN_DT", "MAMBA2_CONV_W_X", "MAMBA2_CONV_W_B", "MAMBA2_CONV_W_C",
            "MAMBA2_CONV_B_X", "MAMBA2_CONV_B_B", "MAMBA2_CONV_B_C",
            "MAMBA2_A_LOG", "MAMBA2_D", "MAMBA2_DT_BIAS", "MAMBA2_OUT_LN", "MAMBA2_OUT_PROJ",
        }
        for idx in self.cfg.mamba_layer_indices:
            missing = sorted(req_mamba_roles - layer_roles.get(idx, set()))
            require(not missing, "ERR_MAMBA2_MISSING_TENSOR", f"layer {idx} missing Mamba-2 tensors: {missing}")

        if require_mtp_present:
            require(stripped_tensors > 0, "ERR_MISSING_MTP", "expected stripped mtp.* tensors")

        return {
            "total_tensors": total_tensors,
            "covered_tensors": len(entries),
            "backbone_tensors": backbone_tensors,
            "stripped_mtp_tensors": stripped_tensors,
            "coverage_exact": f"{len(entries)}/{total_tensors}",
            "total_params": total_params,
            "backbone_params": backbone_params,
            "stripped_mtp_params": stripped_params,
            "by_dtype_params": dict(sorted(by_dtype.items())),
            "router_weight_upstream_dtypes": dict(sorted(router_weight_dtypes.items())),
            "router_bias_upstream_dtypes": dict(sorted(router_bias_dtypes.items())),
            "router_weight_packed_codec": self.router_codec,
            "router_weight_lossless_upcast": (
                self.router_codec == "FP32_RAW" and set(router_weight_dtypes.keys()) <= {"BF16", "F32", "FP32"}
            ),
            "by_category": dict(sorted(by_category.items())),
            "by_codec": dict(sorted(by_codec.items())),
            "gpu_weights_bytes": gpu_weights_bytes,
            "cpu_embed_bytes": cpu_embed_bytes,
        }

    def compute_exact_vram_budget(
        self,
        *,
        ctx_tokens: int = 65536,
        kv_mode: str = "nvfp4",
        vram_cap_bytes: int = RTX3080_USABLE_VRAM_BYTES,
        inventory: Mapping[str, Any] | None = None,
        simulate_uncompressed_mha_kv: bool = False,
        enforce_fit: bool = True,
        include_stage2_cpu_verify: bool = False,
    ) -> dict[str, Any]:
        """Exact integer/Fraction VRAM, Host RAM, disk, and HF Jobs USD oracle (0 floats)."""
        require_exact_int(ctx_tokens, "ERR_BAD_CTX", "ctx_tokens")
        require(ctx_tokens > 0, "ERR_BAD_CTX", f"ctx_tokens must be > 0, got {ctx_tokens}")
        require_exact_int(vram_cap_bytes, "ERR_BAD_VRAM_CAP", "vram_cap_bytes")
        require(vram_cap_bytes > 0, "ERR_BAD_VRAM_CAP", "vram_cap_bytes must be > 0")
        require(kv_mode in KV_BYTES_PER_ELEM, "ERR_BAD_KV_MODE", f"unknown kv_mode {kv_mode!r}")

        c = self.cfg
        H = c.hidden_size
        V = c.vocab_size
        n_M = c.n_mamba_layers
        n_E = c.n_moe_layers
        n_A = c.n_mla_layers

        p_emb = V * H
        p_lmh = V * H
        p_final_norm = H

        p_mamba_2d = n_M * (c.mamba_in_proj_dim * H + H * c.mamba_d_inner)
        p_mamba_raw = n_M * (
            H + c.mamba_conv_channels * c.mamba_d_conv + c.mamba_conv_channels
            + 3 * c.mamba_num_heads + c.mamba_d_inner
        )
        p_mla_2d = n_A * (
            H * c.q_lora_rank
            + c.q_lora_rank * c.num_attention_heads * c.q_head_dim
            + H * c.mla_kv_latent_elems
            + c.kv_lora_rank * c.num_attention_heads * (c.qk_nope_head_dim + c.v_head_dim)
            + (c.num_attention_heads * c.v_head_dim) * H
        )
        p_mla_raw = n_A * (H + c.q_lora_rank + c.kv_lora_rank)

        p_moe_routed = n_E * c.n_routed_experts * 3 * c.moe_latent_size * c.moe_intermediate_size
        p_moe_shared = n_E * 3 * H * c.shared_intermediate_size
        p_moe_latent_2d = n_E * 2 * H * c.moe_latent_size
        p_moe_router_2d = n_E * c.n_routed_experts * H
        p_moe_raw = n_E * (H + 2 * c.moe_latent_size + c.n_routed_experts)

        p_raw_all = p_final_norm + p_mamba_raw + p_mla_raw + p_moe_raw
        p_sens_2d = p_mamba_2d + p_mla_2d + p_moe_shared + p_moe_latent_2d

        rate_sens, _ = CODEC_RATES[self.codec_sensitive]
        rate_moe, _ = CODEC_RATES[self.codec_moe]
        rate_lmh, _ = CODEC_RATES[self.codec_lm_head]
        rate_emb, _ = CODEC_RATES[self.codec_embed]
        rate_router, _ = CODEC_RATES[self.router_codec]
        rate_raw, _ = CODEC_RATES["FP32_RAW"]

        gpu_sens_2d_b = _ceil_mul_frac(p_sens_2d, rate_sens)
        gpu_router_b = _ceil_mul_frac(p_moe_router_2d, rate_router)
        gpu_raw_b = _ceil_mul_frac(p_raw_all, rate_raw)
        gpu_lmh_b = _ceil_mul_frac(p_lmh, rate_lmh)
        gpu_moe_b = _ceil_mul_frac(p_moe_routed, rate_moe)
        gpu_weights_b = gpu_sens_2d_b + gpu_router_b + gpu_raw_b + gpu_lmh_b + gpu_moe_b
        cpu_embed_b = _ceil_mul_frac(p_emb, rate_emb)

        if inventory is not None:
            require(
                inventory["gpu_weights_bytes"] == gpu_weights_b,
                "ERR_INVENTORY_VRAM_DRIFT",
                f"inventory gpu_weights_bytes {inventory['gpu_weights_bytes']} != analytical {gpu_weights_b}",
            )
            require(
                inventory["cpu_embed_bytes"] == cpu_embed_b,
                "ERR_INVENTORY_CPU_DRIFT",
                f"inventory cpu_embed_bytes {inventory['cpu_embed_bytes']} != analytical {cpu_embed_b}",
            )

        mamba_state_b = n_M * (
            c.mamba_num_heads * c.mamba_head_dim * c.mamba_state_dim * 4
            + c.mamba_conv_channels * (c.mamba_d_conv - 1) * 4
        )
        runtime_overhead_b = CUDA_SCRATCH_DEFAULT_BYTES + DELTA_W_CTX_DBLBUF_BYTES

        kv_rate = KV_BYTES_PER_ELEM[kv_mode]
        if simulate_uncompressed_mha_kv:
            kv_elems_per_tok = n_A * c.num_attention_heads * (c.qk_nope_head_dim + c.qk_rope_head_dim + c.v_head_dim)
        else:
            kv_elems_per_tok = n_A * c.mla_kv_latent_elems
        kv_bytes_per_tok = _ceil_mul_frac(kv_elems_per_tok, kv_rate)
        kv_cache_b = kv_bytes_per_tok * ctx_tokens

        total_vram_b = gpu_weights_b + mamba_state_b + kv_cache_b + runtime_overhead_b
        host_ram_b = cpu_embed_b + HOST_RUNTIME_OVERHEAD_BYTES
        archive_b = gpu_weights_b + cpu_embed_b + ARCHIVE_HEADER_OVERHEAD_BYTES

        # Coarse closed-form baseline (if router+raw were quantized to E8_H64 instead of FP32_RAW)
        p_sens_coarse = p_sens_2d + p_moe_router_2d + p_raw_all
        coarse_gpu_weights_b = _ceil_mul_frac(p_sens_coarse, rate_sens) + gpu_lmh_b + gpu_moe_b
        coarse_vram_b = coarse_gpu_weights_b + mamba_state_b + kv_cache_b + runtime_overhead_b

        if enforce_fit:
            require(
                total_vram_b <= vram_cap_bytes,
                "ERR_VRAM_EXCEEDS_8GIB",
                (
                    f"VRAM {total_vram_b} B ({Fraction(total_vram_b, GIB)} GiB) exceeds cap "
                    f"{vram_cap_bytes} B ({Fraction(vram_cap_bytes, GIB)} GiB) "
                    f"at ctx={ctx_tokens}, kv_mode={kv_mode}, uncompressed={simulate_uncompressed_mha_kv}"
                ),
            )
            require(
                host_ram_b <= HOST_USABLE_RAM_BYTES,
                "ERR_RAM_EXCEEDS_HOST",
                f"Host RAM {host_ram_b} B exceeds {HOST_USABLE_RAM_BYTES} B",
            )

        stage1_min = 84
        stage1_hrs = Fraction(stage1_min, 60)
        stage1_usd = stage1_hrs * HF_JOB_PRICE_PER_HR["rtx-pro-6000"]
        stage2_min = 30 if include_stage2_cpu_verify else 0
        stage2_hrs = Fraction(stage2_min, 60)
        stage2_usd = stage2_hrs * HF_JOB_PRICE_PER_HR["cpu-basic"]
        total_usd = stage1_usd + stage2_usd

        table12_fc1_router = n_E * (H * c.moe_latent_size + H * c.n_routed_experts)
        true_router_latent = p_moe_latent_2d + p_moe_router_2d + p_moe_raw

        vram_gib_frac = Fraction(total_vram_b, GIB)
        headroom_7p7_b = RTX3080_USABLE_VRAM_BYTES - total_vram_b
        headroom_8p0_b = RTX3080_TOTAL_VRAM_BYTES - total_vram_b

        total_vram_realistic_b = total_vram_b + REALISTIC_EXTRA_VRAM_RESERVE_BYTES
        vram_realistic_gib_frac = Fraction(total_vram_realistic_b, GIB)
        headroom_7p7_realistic_b = RTX3080_USABLE_VRAM_BYTES - total_vram_realistic_b
        headroom_8p0_realistic_b = RTX3080_TOTAL_VRAM_BYTES - total_vram_realistic_b

        return {
            "ctx_tokens": ctx_tokens,
            "kv_mode": kv_mode,
            "router_codec": self.router_codec,
            "simulate_uncompressed_mha_kv": simulate_uncompressed_mha_kv,
            "gpu_weights_bytes": gpu_weights_b,
            "gpu_sens_2d_bytes": gpu_sens_2d_b,
            "gpu_router_bytes": gpu_router_b,
            "gpu_raw_norms_conv_bytes": gpu_raw_b,
            "gpu_lm_head_bytes": gpu_lmh_b,
            "gpu_moe_routed_bytes": gpu_moe_b,
            "cpu_embed_bytes": cpu_embed_b,
            "mamba2_state_bytes": mamba_state_b,
            "runtime_overhead_bytes": runtime_overhead_b,
            "cuda_context_reserve_bytes": CUDA_CONTEXT_RESERVE_BYTES,
            "prefill_activation_reserve_bytes": PREFILL_ACTIVATION_RESERVE_BYTES,
            "realistic_extra_reserve_bytes": REALISTIC_EXTRA_VRAM_RESERVE_BYTES,
            "mla_kv_elems_per_tok": kv_elems_per_tok,
            "mla_kv_bytes_per_tok": kv_bytes_per_tok,
            "mla_kv_cache_bytes": kv_cache_b,
            "total_vram_bytes": total_vram_b,
            "total_vram_gib_fraction": f"{vram_gib_frac.numerator}/{vram_gib_frac.denominator}",
            "total_vram_gib_decimal_str": _format_fraction_decimal(vram_gib_frac, 6),
            "total_vram_with_cuda_reserve_bytes": total_vram_realistic_b,
            "total_vram_with_cuda_reserve_gib_fraction": (
                f"{vram_realistic_gib_frac.numerator}/{vram_realistic_gib_frac.denominator}"
            ),
            "total_vram_with_cuda_reserve_gib_decimal_str": _format_fraction_decimal(vram_realistic_gib_frac, 6),
            "vram_cap_bytes": vram_cap_bytes,
            "vram_headroom_vs_7p7_bytes": headroom_7p7_b,
            "vram_headroom_vs_7p7_mib_decimal_str": _format_fraction_decimal(Fraction(headroom_7p7_b, MIB), 3),
            "vram_headroom_vs_8p0_bytes": headroom_8p0_b,
            "vram_headroom_vs_8p0_mib_decimal_str": _format_fraction_decimal(Fraction(headroom_8p0_b, MIB), 3),
            "vram_headroom_vs_7p7_with_cuda_reserve_bytes": headroom_7p7_realistic_b,
            "vram_headroom_vs_7p7_with_cuda_reserve_mib_decimal_str": _format_fraction_decimal(
                Fraction(headroom_7p7_realistic_b, MIB), 3
            ),
            "vram_headroom_vs_8p0_with_cuda_reserve_bytes": headroom_8p0_realistic_b,
            "vram_headroom_vs_8p0_with_cuda_reserve_mib_decimal_str": _format_fraction_decimal(
                Fraction(headroom_8p0_realistic_b, MIB), 3
            ),
            "fits_vram_cap": total_vram_b <= vram_cap_bytes,
            "fits_7p7_baseline": total_vram_b <= RTX3080_USABLE_VRAM_BYTES,
            "fits_7p7_with_cuda_reserve": total_vram_realistic_b <= RTX3080_USABLE_VRAM_BYTES,
            "fits_8p0_with_cuda_reserve": total_vram_realistic_b <= RTX3080_TOTAL_VRAM_BYTES,
            "recommended_64k_kv_mode": "nvfp4",
            "host_ram_bytes": host_ram_b,
            "host_usable_ram_cap_bytes": HOST_USABLE_RAM_BYTES,
            "fits_host_usable_ram_26gib": host_ram_b <= HOST_USABLE_RAM_BYTES,
            "archive_bytes": archive_b,
            "coarse_unprotected_vram_bytes": coarse_vram_b,
            "fp32_protection_delta_bytes": total_vram_b - coarse_vram_b,
            "table12_fc1_router_params": table12_fc1_router,
            "true_router_latent_params": true_router_latent,
            "hf_job_stage1_flavor": "rtx-pro-6000",
            "hf_job_stage1_timeout_min": stage1_min,
            "hf_job_stage1_hours_fraction": f"{stage1_hrs.numerator}/{stage1_hrs.denominator}",
            "hf_job_stage1_usd_fraction": f"{stage1_usd.numerator}/{stage1_usd.denominator}",
            "hf_job_stage1_usd_decimal_str": _format_fraction_decimal(stage1_usd, 4),
            "hf_job_stage2_flavor": "cpu-basic" if include_stage2_cpu_verify else None,
            "hf_job_stage2_timeout_min": stage2_min,
            "hf_job_total_usd_fraction": f"{total_usd.numerator}/{total_usd.denominator}",
            "hf_job_total_usd_decimal_str": _format_fraction_decimal(total_usd, 4),
        }


# ---------------------------------------------------------------------------
# Bidirectional CrossShardScaleResolver (Fail-Closed Transport Layer)
# ---------------------------------------------------------------------------

def find_companion_base(key: str, all_names: Mapping[str, Any] | set[str]) -> tuple[str | None, str]:
    if key.endswith("_scales"):
        cand = key[:-7] + "_blocks"
        if cand in all_names:
            return cand, "supported"
    for suf in ("_outer_scale_denominator", "_scale_inv", "_scale_2", "_scale", "_amax"):
        if key.endswith(suf):
            cand = key[: -len(suf)]
            if cand in all_names:
                return cand, "supported"
    m = _RX_WEIGHT_SCALE_COMPANION.match(key)
    if m is not None:
        cand = m.group(1)
        if cand in all_names:
            return cand, "unsupported_regex"
    return None, ""


def _validate_relative_shard_name(sf_name: Any) -> str:
    require(type(sf_name) is str and len(sf_name) > 0, "ERR_BAD_SHARD_NAME", f"invalid shard name {sf_name!r}")
    require(
        "\x00" not in sf_name
        and "/" not in sf_name
        and "\\" not in sf_name
        and ".." not in sf_name
        and not sf_name.startswith(".")
        and sf_name.endswith(".safetensors"),
        "ERR_BAD_SHARD_NAME",
        f"unsafe shard filename rejected: {sf_name!r}",
    )
    return sf_name


def read_safetensors_header(st_path: Path) -> tuple[dict[str, Any], int, int]:
    fd, file_size = _safe_open_regular_fd(st_path, max_bytes=MAX_SAFETENSORS_SHARD_BYTES)
    try:
        require(file_size >= 8, "ST_TRUNCATED", f"{st_path.name} truncated")
        (hdr_len,) = struct.unpack("<Q", os.pread(fd, 8, 0))
        require(0 < hdr_len <= 64 * MIB and hdr_len <= file_size - 8, "ST_BAD_HDR", "invalid header len")
        hdr_raw = os.pread(fd, hdr_len, 8)
        require(len(hdr_raw) == hdr_len, "ST_TRUNCATED", f"{st_path.name} short header read")
        hdr = load_json_strict_bytes(hdr_raw)
        require(isinstance(hdr, dict), "ST_BAD_HDR", "safetensors header must be dict")
        st_post = os.fstat(fd)
        require(st_post.st_size == file_size, "IO_SIZE_CHANGED", f"{st_path.name} size changed")
        return hdr, 8 + hdr_len, file_size
    finally:
        os.close(fd)


def read_safetensors_subset_raw(
    st_path: Path,
    keys: Sequence[str],
    *,
    max_tensor_bytes: int = MAX_SAFETENSORS_TENSOR_BYTES,
    max_tensor_elems: int = MAX_SAFETENSORS_TENSOR_ELEMS,
    max_total_bytes: int = MAX_SAFETENSORS_SUBSET_TOTAL_BYTES,
    expected_bytes_by_key: Mapping[str, int] | None = None,
) -> dict[str, tuple[dict[str, Any], bytes]]:
    require_exact_int(max_tensor_bytes, "ST_BAD_CAP", "max_tensor_bytes")
    require_exact_int(max_tensor_elems, "ST_BAD_CAP", "max_tensor_elems")
    require_exact_int(max_total_bytes, "ST_BAD_CAP", "max_total_bytes")
    require(max_tensor_bytes > 0 and max_tensor_elems > 0 and max_total_bytes > 0, "ST_BAD_CAP", "caps must be > 0")
    fd, file_size = _safe_open_regular_fd(st_path, max_bytes=MAX_SAFETENSORS_SHARD_BYTES)
    try:
        require(file_size >= 8, "ST_TRUNCATED", f"{st_path.name} truncated")
        (hdr_len,) = struct.unpack("<Q", os.pread(fd, 8, 0))
        require(0 < hdr_len <= 64 * MIB and hdr_len <= file_size - 8, "ST_BAD_HDR", "invalid header len")
        hdr_raw = os.pread(fd, hdr_len, 8)
        require(len(hdr_raw) == hdr_len, "ST_TRUNCATED", f"{st_path.name} short header read")
        hdr = load_json_strict_bytes(hdr_raw)
        require(isinstance(hdr, dict), "ST_BAD_HDR", "safetensors header must be dict")
        base = 8 + hdr_len
        data_region_bytes = file_size - base
        out: dict[str, tuple[dict[str, Any], bytes]] = {}
        total_read_bytes = 0
        for k in keys:
            require(type(k) is str and len(k) > 0 and k != "__metadata__", "ST_BAD_KEY", f"invalid key {k!r}")
            require(k in hdr and isinstance(hdr[k], dict), "ST_MISSING_COMPANION", f"missing companion {k!r}")
            m = hdr[k]
            dt = m.get("dtype")
            require(type(dt) is str and dt in SAFETENSORS_DTYPE_BYTES, "ST_BAD_DTYPE", f"{k}: unsupported dtype {dt!r}")
            itemsize = SAFETENSORS_DTYPE_BYTES[dt]
            raw_sh = m.get("shape")
            require(isinstance(raw_sh, list), "ST_BAD_SHAPE", f"{k}: shape must be list")
            sh = tuple(require_exact_int(d, "ST_BAD_SHAPE", f"{k}.shape") for d in raw_sh)
            elems = 1
            for d in sh:
                require(d > 0, "ST_BAD_SHAPE", f"{k}: non-positive dim {d}")
                require(elems <= max_tensor_elems // d, "ST_ELEMS_OOB", f"{k}: elems exceed cap {max_tensor_elems}")
                elems *= d
            require(
                elems <= max_tensor_bytes // itemsize,
                "ST_TENSOR_TOO_LARGE",
                f"{k}: declared byte size exceeds cap {max_tensor_bytes}",
            )
            expected_nbytes = elems * itemsize
            offs = m.get("data_offsets")
            require(isinstance(offs, list) and len(offs) == 2, "ST_BAD_OFF", f"{k}: bad data_offsets")
            s0 = require_exact_int(offs[0], "ST_BAD_OFF", "s0")
            s1 = require_exact_int(offs[1], "ST_BAD_OFF", "s1")
            require(0 <= s0 <= s1, "ST_BOUNDS", f"{k}: invalid offsets [{s0}, {s1})")
            span = s1 - s0
            require(
                span == expected_nbytes,
                "ST_SPAN_MISMATCH",
                f"{k}: offset span {span} != dtype({dt})*shape({sh}) = {expected_nbytes}",
            )
            require(span <= max_tensor_bytes, "ST_TENSOR_TOO_LARGE", f"{k}: span {span} > {max_tensor_bytes}")
            if expected_bytes_by_key is not None and k in expected_bytes_by_key:
                exp_k = require_exact_int(expected_bytes_by_key[k], "ST_BAD_CAP", f"expected_bytes[{k}]")
                require(exp_k > 0 and span == exp_k, "ST_SPAN_MISMATCH", f"{k}: span {span} != expected {exp_k}")
            require(
                s0 <= data_region_bytes and span <= data_region_bytes - s0,
                "ST_BOUNDS",
                f"{k}: OOB [{s0}, {s1}) vs data_region {data_region_bytes}",
            )
            require(
                span <= max_total_bytes and total_read_bytes <= max_total_bytes - span,
                "ST_SUBSET_TOO_LARGE",
                f"subset read total exceeds {max_total_bytes}",
            )
            buf = bytearray()
            pos, rem = base + s0, span
            while rem > 0:
                ch = os.pread(fd, min(rem, 4 * MIB), pos)
                require(len(ch) > 0, "ST_TRUNCATED", k)
                buf.extend(ch)
                pos += len(ch)
                rem -= len(ch)
            require(len(buf) == span, "ST_TRUNCATED", f"{k}: read {len(buf)} != {span}")
            total_read_bytes += span
            out[k] = (dict(m), bytes(buf))
        st_post = os.fstat(fd)
        require(st_post.st_size == file_size, "IO_SIZE_CHANGED", f"{st_path.name} size changed during read")
        return out
    finally:
        os.close(fd)


class CrossShardScaleResolver:
    """Bidirectional fail-closed cross-shard & same-shard companion scale resolver."""

    def __init__(
        self,
        weight_map: Mapping[str, str],
        *,
        shard_fetcher: Callable[[str], tuple[Path, Path | None]] | None = None,
    ) -> None:
        self.weight_map: dict[str, str] = {}
        for k, v in weight_map.items():
            require(type(k) is str and len(k) > 0, "ERR_BAD_KEY", f"invalid weight_map key {k!r}")
            self.weight_map[k] = _validate_relative_shard_name(v)
        self.shard_fetcher = shard_fetcher
        self.deferred_cross_shard_aux: dict[str, str] = {}
        self.same_shard_aux: dict[str, str] = {}
        self.aux_keys_by_shard: dict[str, list[str]] = {}
        self.consumed_cross_shard_aux: set[str] = set()
        self.consumed_same_shard_aux: set[str] = set()
        self.prefetched_raw: dict[str, tuple[dict[str, Any], bytes]] = {}
        self.aux_shard_fetch_count: dict[str, int] = {}
        self.resolved_cross_shard_count: int = 0

        for k, sf_k in sorted(self.weight_map.items()):
            if k.startswith(_STRIP_PREFIXES):
                continue
            base_k, kind = find_companion_base(k, self.weight_map)
            if base_k is None or base_k.startswith(_STRIP_PREFIXES):
                continue
            if kind == "unsupported_regex":
                raise Eka1AdapterError(
                    "UNCONSUMED_WEIGHT_SCALE",
                    f"unsupported companion scale suffix {k!r} for base {base_k!r}",
                )
            if kind == "supported":
                sf_base = self.weight_map.get(base_k)
                if sf_base is not None:
                    if sf_base != sf_k:
                        self.deferred_cross_shard_aux[k] = base_k
                        self.aux_keys_by_shard.setdefault(sf_k, []).append(k)
                    else:
                        self.same_shard_aux[k] = base_k

    def prefetch_from_local_shard(self, st_path: Path, keys_in_shard: Sequence[str]) -> list[str]:
        to_prefetch = [
            k for k in keys_in_shard
            if k in self.deferred_cross_shard_aux
            and k not in self.consumed_cross_shard_aux
            and k not in self.prefetched_raw
        ]
        if to_prefetch:
            loaded = read_safetensors_subset_raw(st_path, to_prefetch)
            for pk, (pm, praw) in loaded.items():
                self.prefetched_raw[pk] = (dict(pm), praw)
        return to_prefetch

    def fetch_companions(self, companion_keys: Sequence[str]) -> dict[str, tuple[dict[str, Any], bytes]]:
        out: dict[str, tuple[dict[str, Any], bytes]] = {}
        by_shard: dict[str, list[str]] = {}
        for ck in companion_keys:
            if ck in self.prefetched_raw:
                out[ck] = self.prefetched_raw.pop(ck)
                continue
            sf_name = self.weight_map.get(ck)
            require(sf_name is not None, "ST_MISSING_COMPANION", f"companion {ck!r} not in weight_map")
            by_shard.setdefault(sf_name, []).append(ck)

        for sf_name, req_keys in sorted(by_shard.items()):
            require(
                self.shard_fetcher is not None,
                "ST_SCALE_COMPANION_CROSS_SHARD",
                f"companion scale(s) {req_keys} live in shard {sf_name!r} without fetcher",
            )
            req_set = set(req_keys)
            batch_keys = list(req_keys)
            for sib in self.aux_keys_by_shard.get(sf_name, ()):
                if (
                    sib not in req_set
                    and sib not in self.consumed_cross_shard_aux
                    and sib not in self.prefetched_raw
                ):
                    batch_keys.append(sib)
            resolved_path, _ = self.shard_fetcher(sf_name)
            self.aux_shard_fetch_count[sf_name] = self.aux_shard_fetch_count.get(sf_name, 0) + 1
            loaded = read_safetensors_subset_raw(resolved_path, batch_keys)
            for lk, lv in loaded.items():
                if lk in req_set:
                    out[lk] = lv
                else:
                    self.prefetched_raw[lk] = lv
        return out

    def mark_consumed(self, key: str) -> None:
        """Mark a tracked cross-shard or same-shard companion scale as consumed (fail-closed on unknown keys)."""
        require(type(key) is str and len(key) > 0, "ERR_UNKNOWN_COMPANION_KEY", f"invalid key {key!r}")
        self.prefetched_raw.pop(key, None)
        if key in self.deferred_cross_shard_aux:
            if key not in self.consumed_cross_shard_aux:
                self.consumed_cross_shard_aux.add(key)
                self.resolved_cross_shard_count += 1
        elif key in self.same_shard_aux:
            self.consumed_same_shard_aux.add(key)
        else:
            raise Eka1AdapterError(
                "ERR_UNKNOWN_COMPANION_KEY",
                f"cannot mark unknown/untracked companion key {key!r} as consumed",
            )

    def verify_all_consumed(self) -> None:
        unconsumed_xs = sorted(k for k in self.deferred_cross_shard_aux if k not in self.consumed_cross_shard_aux)
        if unconsumed_xs:
            sample = unconsumed_xs[0]
            raise Eka1AdapterError(
                "UNCONSUMED_WEIGHT_SCALE",
                f"cross-shard scale {sample!r} never consumed by {self.deferred_cross_shard_aux[sample]!r}",
            )
        unconsumed_same = sorted(k for k in self.same_shard_aux if k not in self.consumed_same_shard_aux)
        if unconsumed_same:
            sample = unconsumed_same[0]
            raise Eka1AdapterError(
                "UNCONSUMED_WEIGHT_SCALE",
                f"same-shard scale {sample!r} never consumed by {self.same_shard_aux[sample]!r}",
            )
        unconsumed_prefetched = sorted(self.prefetched_raw.keys())
        if unconsumed_prefetched:
            sample = unconsumed_prefetched[0]
            raise Eka1AdapterError(
                "UNCONSUMED_WEIGHT_SCALE",
                f"prefetched companion scale {sample!r} never consumed",
            )


# ---------------------------------------------------------------------------
# Unified Pure-Python Codecs (Delegating to codecs_ref) & .slqw v5 Container I/O
# ---------------------------------------------------------------------------

def nvfp4_pack_16(vals16: Sequence[float]) -> tuple[bytes, int]:
    """Pack 16 finite floats via unified `codecs_ref.nvfp4_pack_py` (rejects NaN/Inf)."""
    require(len(vals16) == 16, "ERR_NVFP4_LEN", f"expected 16 elems, got {len(vals16)}")
    q_b, sc_b = nvfp4_pack_py(vals16, 16)
    return q_b, int(sc_b[0])


def nvfp4_unpack_16(packed8: bytes, sc_u8: int) -> list[float]:
    require(len(packed8) == 8 and type(sc_u8) is int and 0 <= sc_u8 <= 254, "ERR_NVFP4_BAD", "invalid NVFP4 block")
    return nvfp4_unpack_py(packed8, bytes([sc_u8]), 1, 16)


def nvfp4_pack_vector(vec: Sequence[float]) -> bytes:
    """Pack a multiple-of-16 finite vector into exact 9 B / 16 elems (4.5 bpw)."""
    require(len(vec) > 0 and (len(vec) % 16) == 0, "ERR_NVFP4_ALIGN", "len must be multiple of 16")
    q_b, sc_b = nvfp4_pack_py(vec, len(vec))
    out = bytearray()
    n_blk = len(vec) // 16
    for b in range(n_blk):
        out.append(sc_b[b])
        out.extend(q_b[b * 8 : (b + 1) * 8])
    return bytes(out)


def nvfp4_unpack_vector(buf: bytes) -> list[float]:
    require(len(buf) > 0 and (len(buf) % 9) == 0, "ERR_NVFP4_LEN", "packed bytes must be multiple of 9")
    n_blk = len(buf) // 9
    q_b = bytearray()
    sc_b = bytearray()
    for b in range(n_blk):
        off = b * 9
        sc_b.append(buf[off])
        q_b.extend(buf[off + 1 : off + 9])
    return nvfp4_unpack_py(bytes(q_b), bytes(sc_b), 1, n_blk * 16)


def pack_d4_shift256_h64_block(vals64: Sequence[float]) -> bytes:
    """Pack 64 finite floats via unified `codecs_ref.pack_d4_shift256_h64_py`."""
    require(len(D4_SHIFT256_LUT) == 256, "D4_LUT_LEN", "D4_SHIFT256_LUT must have 256 entries")
    return pack_d4_shift256_h64_py(vals64)


def unpack_d4_shift256_h64_block(buf17: bytes | memoryview) -> list[float]:
    return unpack_d4_shift256_h64_py(buf17)


def pack_e8_h64_block(vals64: Sequence[float]) -> bytes:
    """Pack 64 finite floats via unified `codecs_ref.pack_e8_h64_py`."""
    return pack_e8_h64_py(vals64, apply_h64=True)


def unpack_e8_h64_block(buf33: bytes | memoryview) -> list[float]:
    return unpack_e8_h64_py(buf33, apply_h64=True)


def pack_mxfp8_g32(vals: Sequence[float]) -> bytes:
    """Pack finite floats via unified `codecs_ref.pack_mxfp8_g32_py`."""
    return pack_mxfp8_g32_py(vals)


def unpack_mxfp8_g32(buf: bytes | memoryview) -> list[float]:
    """Unpack MXFP8_G32 via unified `codecs_ref.unpack_mxfp8_g32_py`."""
    return unpack_mxfp8_g32_py(buf)


def pack_tensor_by_codec(vals: Sequence[float], codec: str) -> bytes:
    if codec == "FP32_RAW":
        checked = [require_finite_float(v, "FP32_NAN_INPUT", "vals") for v in vals]
        return struct.pack(f"<{len(checked)}f", *checked)
    if codec == "MXFP8_G32":
        return pack_mxfp8_g32(vals)
    if codec == "E8_H64":
        require((len(vals) % 64) == 0, "ERR_H64_MISALIGNED", "E8_H64 requires multiple of 64")
        out = bytearray()
        for off in range(0, len(vals), 64):
            out.extend(pack_e8_h64_block(vals[off : off + 64]))
        return bytes(out)
    if codec == "D4_SHIFT256_H64":
        require((len(vals) % 64) == 0, "ERR_H64_MISALIGNED", "D4_SHIFT256_H64 requires multiple of 64")
        out = bytearray()
        for off in range(0, len(vals), 64):
            out.extend(pack_d4_shift256_h64_block(vals[off : off + 64]))
        return bytes(out)
    raise Eka1AdapterError("ERR_UNKNOWN_CODEC", f"unsupported codec {codec!r}")


def unpack_tensor_by_codec(buf: bytes | memoryview, codec: str, expected_elems: int) -> list[float]:
    if codec == "FP32_RAW":
        require(len(buf) == expected_elems * 4, "SLQW_BAD_BOUNDS", "FP32_RAW byte len mismatch")
        return list(struct.unpack(f"<{expected_elems}f", buf))
    if codec == "MXFP8_G32":
        out = unpack_mxfp8_g32(buf)
        require(len(out) == expected_elems, "SLQW_BAD_BOUNDS", "MXFP8_G32 elem len mismatch")
        return out
    if codec == "E8_H64":
        require((len(buf) % 33) == 0 and (len(buf) // 33) * 64 == expected_elems, "SLQW_BAD_BOUNDS", "E8_H64 len mismatch")
        out = []
        for off in range(0, len(buf), 33):
            out.extend(unpack_e8_h64_block(buf[off : off + 33]))
        return out
    if codec == "D4_SHIFT256_H64":
        require((len(buf) % 17) == 0 and (len(buf) // 17) * 64 == expected_elems, "SLQW_BAD_BOUNDS", "D4 len mismatch")
        out = []
        for off in range(0, len(buf), 17):
            out.extend(unpack_d4_shift256_h64_block(buf[off : off + 17]))
        return out
    raise Eka1AdapterError("ERR_UNKNOWN_CODEC", f"unsupported codec {codec!r}")


def compute_sqnr_db(ref: Sequence[float], rec: Sequence[float]) -> float:
    require(len(ref) == len(rec) and len(ref) > 0, "ERR_SQNR_SHAPE", "SQNR vector length mismatch")
    sig = 0.0
    err = 0.0
    for a, b in zip(ref, rec):
        fa = require_finite_float(a, "ERR_SQNR_NONFINITE", "ref")
        fb = require_finite_float(b, "ERR_SQNR_NONFINITE", "rec")
        sig += fa * fa
        d = fa - fb
        err += d * d
    require(sig > 0.0, "ERR_SQNR_ZERO_SIG", "zero signal energy")
    if err == 0.0:
        return 120.0
    return 10.0 * math.log10(sig / err)


def evaluate_stage2_sqnr_gate(
    sqnr_verify: Mapping[str, Any],
    *,
    codec_histogram: Mapping[str, int],
    require_full_histogram_counts: bool = True,
    expected_tensor_names: set[str] | frozenset[str] | None = None,
    min_sqnr_floor_db: float | None = None,
    mean_sqnr_floor_db: float | None = None,
) -> dict[str, Any]:
    """Fail-closed Stage-2 SQNR gate enforcing full per-tensor & per-codec histogram coverage."""
    require_exact_bool(require_full_histogram_counts, "STAGE2_BAD_SQNR_FLOOR", "require_full_histogram_counts")
    if min_sqnr_floor_db is not None:
        mf = require_finite_float(min_sqnr_floor_db, "STAGE2_BAD_SQNR_FLOOR", "min_sqnr_floor_db")
        require(mf > 0.0, "STAGE2_BAD_SQNR_FLOOR", f"min_sqnr_floor_db must be > 0, got {mf}")
    if mean_sqnr_floor_db is not None:
        af = require_finite_float(mean_sqnr_floor_db, "STAGE2_BAD_SQNR_FLOOR", "mean_sqnr_floor_db")
        require(af > 0.0, "STAGE2_BAD_SQNR_FLOOR", f"mean_sqnr_floor_db must be > 0, got {af}")

    require(isinstance(sqnr_verify, Mapping), "STAGE2_SQNR_REQUIRED", "missing sqnr_verify")
    require(sqnr_verify.get("status") == "VERIFIED", "STAGE2_SQNR_REQUIRED", "status != VERIFIED")
    require(
        isinstance(codec_histogram, Mapping) and len(codec_histogram) > 0,
        "STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE",
        "empty or malformed codec_histogram",
    )

    expected_counts_by_codec: dict[str, int] = {}
    skipped_exact_int_codecs: dict[str, int] = {}
    for ck, cv in codec_histogram.items():
        require(type(ck) is str and len(ck) > 0, "STAGE2_BAD_SQNR_FLOOR", f"invalid codec key {ck!r}")
        require(type(cv) is int and cv >= 0, "STAGE2_BAD_SQNR_FLOOR", f"invalid codec_histogram count for {ck!r}: {cv!r}")
        if cv == 0:
            continue
        if ck == "INT64_RAW":
            skipped_exact_int_codecs[ck] = cv
            continue
        require(ck in STAGE2_CODEC_MIN_SQNR_DB, "STAGE2_BAD_SQNR_FLOOR", f"unknown codec {ck!r} in codec_histogram")
        expected_counts_by_codec[ck] = cv
    require(len(expected_counts_by_codec) > 0, "STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE", "0 SQNR-verifiable codecs")
    expected_total = sum(expected_counts_by_codec.values())

    per_tensor = sqnr_verify.get("per_tensor")
    require(isinstance(per_tensor, list) and len(per_tensor) > 0, "STAGE2_SQNR_EMPTY", "empty per_tensor")
    num_checked = sqnr_verify.get("tensors_verified_count")
    require(
        type(num_checked) is int and num_checked > 0 and num_checked == len(per_tensor),
        "STAGE2_SQNR_COUNT_MISMATCH",
        f"tensors_verified_count={num_checked!r} != len(per_tensor)={len(per_tensor)}",
    )

    seen_names: set[str] = set()
    observed_counts_by_codec: dict[str, int] = {}
    codec_floors: list[float] = []
    failed: list[dict[str, Any]] = []
    sqnrs: list[float] = []
    for ent in per_tensor:
        require(isinstance(ent, Mapping), "STAGE2_BAD_TENSOR_ENTRY", "malformed per_tensor entry")
        tname = ent.get("name")
        require(type(tname) is str and len(tname) > 0, "STAGE2_BAD_TENSOR_ENTRY", f"invalid tensor name {tname!r}")
        require(tname not in seen_names, "STAGE2_DUPLICATE_TENSOR", f"duplicate tensor entry {tname!r}")
        seen_names.add(tname)

        cname = ent.get("codec")
        if cname == "INT64_RAW":
            raise Eka1AdapterError(
                "STAGE2_EXACT_INT_CODEC_IN_SQNR",
                f"{tname}: exact-integer INT64_RAW tensors belong in exact-equality checks, not float SQNR",
            )
        require(type(cname) is str and cname in STAGE2_CODEC_MIN_SQNR_DB, "STAGE2_BAD_SQNR_FLOOR", f"unknown codec {cname!r}")
        sv = require_finite_float(ent.get("sqnr_db"), "STAGE2_NONFINITE_METRIC", f"{tname}.sqnr_db")
        base_floor = STAGE2_CODEC_MIN_SQNR_DB[cname]
        eff_t_floor = max(base_floor, float(min_sqnr_floor_db)) if min_sqnr_floor_db is not None else base_floor
        codec_floors.append(eff_t_floor)
        observed_counts_by_codec[cname] = observed_counts_by_codec.get(cname, 0) + 1
        sqnrs.append(sv)
        if sv <= 0.0 or sv < eff_t_floor:
            failed.append({"name": tname, "codec": cname, "sqnr_db": round(sv, 4), "floor_db": eff_t_floor})

    missing_codecs = sorted(set(expected_counts_by_codec) - set(observed_counts_by_codec))
    if missing_codecs:
        raise Eka1AdapterError(
            "STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE",
            f"missing active codecs in Stage-2 SQNR: {missing_codecs}",
        )
    unexpected_codecs = sorted(set(observed_counts_by_codec) - set(expected_counts_by_codec))
    if unexpected_codecs:
        raise Eka1AdapterError(
            "STAGE2_SQNR_COUNT_MISMATCH",
            f"unexpected codecs absent from codec_histogram: {unexpected_codecs}",
        )
    if require_full_histogram_counts:
        if len(per_tensor) != expected_total or observed_counts_by_codec != expected_counts_by_codec:
            raise Eka1AdapterError(
                "STAGE2_SQNR_TENSOR_COVERAGE_INCOMPLETE",
                (
                    f"per-tensor coverage {len(per_tensor)}/{expected_total} does not match "
                    f"codec_histogram {dict(sorted(expected_counts_by_codec.items()))} vs "
                    f"observed {dict(sorted(observed_counts_by_codec.items()))}"
                ),
            )
    if expected_tensor_names is not None:
        exp_set = set(expected_tensor_names)
        if seen_names != exp_set:
            missing_names = sorted(exp_set - seen_names)[:3]
            extra_names = sorted(seen_names - exp_set)[:3]
            raise Eka1AdapterError(
                "STAGE2_SQNR_TENSOR_COVERAGE_INCOMPLETE",
                f"tensor name set mismatch (missing={missing_names}, extra={extra_names})",
            )

    computed_min = min(sqnrs)
    computed_mean = sum(sqnrs) / float(len(sqnrs))
    if "min_sqnr_db" in sqnr_verify:
        claimed_min = require_finite_float(sqnr_verify["min_sqnr_db"], "STAGE2_NONFINITE_METRIC", "min_sqnr_db")
        require(
            abs(claimed_min - computed_min) <= 1e-3,
            "STAGE2_NONFINITE_METRIC",
            f"claimed min_sqnr_db {claimed_min} != computed {computed_min:.4f}",
        )
        computed_min = min(claimed_min, computed_min)
    if "mean_sqnr_db" in sqnr_verify:
        claimed_mean = require_finite_float(sqnr_verify["mean_sqnr_db"], "STAGE2_NONFINITE_METRIC", "mean_sqnr_db")
        require(
            abs(claimed_mean - computed_mean) <= 1e-3,
            "STAGE2_NONFINITE_METRIC",
            f"claimed mean_sqnr_db {claimed_mean} != computed {computed_mean:.4f}",
        )
        computed_mean = min(claimed_mean, computed_mean)

    eff_min_floor = max(min(codec_floors), float(min_sqnr_floor_db)) if min_sqnr_floor_db is not None else min(codec_floors)
    eff_mean_floor = (
        max(sum(codec_floors) / float(len(codec_floors)), float(mean_sqnr_floor_db))
        if mean_sqnr_floor_db is not None
        else (sum(codec_floors) / float(len(codec_floors)))
    )
    if failed or computed_min <= 0.0 or computed_mean <= 0.0 or computed_min < eff_min_floor or computed_mean < eff_mean_floor:
        raise Eka1AdapterError(
            "STAGE2_SQNR_BELOW_THRESHOLD",
            f"{len(failed)} tensor(s) below codec SQNR floor (min={computed_min:.4f}, mean={computed_mean:.4f})",
        )
    return {
        "status": "PASS",
        "passed": True,
        "tensors_checked": len(per_tensor),
        "expected_tensors": expected_total,
        "full_histogram_verified": require_full_histogram_counts,
        "observed_counts_by_codec": dict(sorted(observed_counts_by_codec.items())),
        "skipped_exact_int_codecs": dict(sorted(skipped_exact_int_codecs.items())),
        "min_sqnr_db": round(computed_min, 4),
        "mean_sqnr_db": round(computed_mean, 4),
        "codecs_covered": sorted(observed_counts_by_codec.keys()),
    }


def write_slqw5_eka1(
    out_path: Path,
    adapter: Eka1MLALatentMoEAdapter,
    tensors_payload: Sequence[tuple[TensorPlanEntry, bytes]],
    *,
    repo_id: str = EKA1_REPO_ID,
    pinned_sha: str = EKA1_PINNED_SHA,
    slug: str = "silieka1_26b_v2",
    allow_extended_v5_enums: bool = True,
) -> dict[str, Any]:
    """Streaming fail-closed `.slqw v5` writer with 256-byte header, CRC-32, SHA-256, and IRIS fmix32."""
    c = adapter.cfg
    require(len(tensors_payload) > 0, "SLQW_EMPTY_PAYLOAD", "cannot write empty .slqw v5 archive")
    require(
        type(pinned_sha) is str and _RX_COMMIT_SHA40.match(pinned_sha) is not None,
        "ERR_UNPINNED_SHA",
        f"pinned_sha must be 40-char lowercase hex, got {pinned_sha!r}",
    )
    require(
        len(out_path.name) > 0 and out_path.name not in (".", "..") and "/" not in out_path.name,
        "IO_BAD_PATH",
        "bad output filename",
    )

    tensors_meta: list[dict[str, Any]] = []
    codec_hist: dict[str, int] = {}
    seen_names: set[str] = set()
    p_crc = 0
    p_sha_h = hashlib.sha256()
    payload_bytes = 0
    ordered_chunks: list[tuple[int, bytes | bytearray | memoryview]] = []
    obs_router_w_dtypes: set[str] = set()
    obs_router_b_dtypes: set[str] = set()

    for ent, raw in tensors_payload:
        require(ent.codec is not None and ent.placement != "STRIPPED", "SLQW_STRIPPED_WRITE", ent.name)
        require(type(ent.name) is str and len(ent.name) > 0, "SLQW_BAD_TENSOR_TABLE", "empty tensor name")
        require(ent.name not in seen_names, "SLQW_DUP_TENSOR", f"duplicate tensor name {ent.name!r}")
        seen_names.add(ent.name)
        is_router_bias = (
            ent.role in ("LATENT_MOE_ROUTER_BIAS", "router_bias")
            or ent.name.endswith(".mlp.router.e_score_correction_bias")
        )
        is_router_weight = (
            ent.role in ("LATENT_MOE_ROUTER_WEIGHT", "router_weight")
            or ent.name.endswith(".mlp.router.weight")
        )
        if is_router_bias:
            require(
                ent.codec == "FP32_RAW",
                "ERR_ROUTER_UNDERQUANTIZED",
                f"{ent.name}: router bias must stay FP32_RAW, got {ent.codec!r}",
            )
            require(
                type(ent.dtype) is str and ent.dtype in ("F32", "FP32"),
                "ERR_ROUTER_BIAS_DTYPE",
                f"{ent.name}: router bias must be F32/FP32, got {ent.dtype!r}",
            )
            obs_router_b_dtypes.add(ent.dtype)
        elif is_router_weight:
            require(
                ent.codec in ROUTER_PROTECTED_CODECS,
                "ERR_ROUTER_UNDERQUANTIZED",
                f"{ent.name}: router codec {ent.codec!r} below FP32/MXFP8 floor",
            )
            require(
                type(ent.dtype) is str and ent.dtype in ("BF16", "F32", "FP32"),
                "ERR_ROUTER_WEIGHT_DTYPE",
                f"{ent.name}: unexpected upstream router.weight dtype {ent.dtype!r} (expected BF16/F32)",
            )
            obs_router_w_dtypes.add(ent.dtype)
        else:
            require(
                type(ent.dtype) is str and ent.dtype in ALLOWED_WEIGHT_DTYPES,
                "ERR_WEIGHT_DTYPE",
                f"{ent.name}: disallowed upstream weight dtype {ent.dtype!r}",
            )
        require(isinstance(raw, (bytes, bytearray, memoryview)), "SLQW_BAD_TENSOR_SIZE", f"{ent.name}: raw not bytes")
        exp_packed = _ceil_mul_frac(ent.num_params, CODEC_RATES[ent.codec][0])
        require(
            len(raw) == ent.packed_bytes and ent.packed_bytes == exp_packed,
            "SLQW_BAD_TENSOR_SIZE",
            f"{ent.name}: raw len {len(raw)} != packed_bytes {ent.packed_bytes} / codec rate {exp_packed}",
        )
        pad_len = (-payload_bytes) & 63
        if pad_len:
            pad_z = b"\x00" * pad_len
            p_crc = zlib.crc32(pad_z, p_crc) & 0xFFFFFFFF
            p_sha_h.update(pad_z)
            payload_bytes += pad_len
        off = payload_bytes
        raw_len = len(raw)
        require(
            raw_len <= MAX_SLQW_ARCHIVE_BYTES and payload_bytes <= MAX_SLQW_ARCHIVE_BYTES - raw_len,
            "SLQW_BAD_BOUNDS",
            "payload exceeds MAX_SLQW_ARCHIVE_BYTES",
        )
        p_crc = zlib.crc32(raw, p_crc) & 0xFFFFFFFF
        p_sha_h.update(raw)
        payload_bytes += raw_len
        ordered_chunks.append((pad_len, raw))
        codec_hist[ent.codec] = codec_hist.get(ent.codec, 0) + 1
        tensors_meta.append({
            "name": ent.name,
            "role": ent.role,
            "category": ent.category,
            "codec": ent.codec,
            "codec_id": CODEC_ID_MAP[ent.codec],
            "placement": ent.placement,
            "upstream_dtype": ent.dtype,
            "shape": list(ent.shape),
            "offset": off,
            "nbytes": raw_len,
        })

    v5_ext = adapter.build_v5_routing_fields(allow_extended_v5_enums=allow_extended_v5_enums)
    arch_dict = {
        "num_layers": c.num_hidden_layers,
        "hidden_size": c.hidden_size,
        "vocab_size": c.vocab_size,
        "num_experts": c.n_routed_experts,
        "top_k": c.num_experts_per_tok,
        "moe_intermediate_size": c.moe_intermediate_size,
        "hc_count": 1,
        "hc_lowrank": 0,
        "ple_layer_idx": 0,
        "ple_num_heads": 0,
        "ple_head_dim": 0,
        "bos_token_id": c.bos_token_id,
        "eos_token_id": c.eos_token_id,
    }
    manifest_obj: dict[str, Any] = {
        "schema": "sili_vertical_universal.v5",
        "family_id": EKA1_FAMILY_ID,
        "family_name": "SiliEKA-1 26B v2",
        "slug": slug,
        "base_model": repo_id,
        "base_model_sha": pinned_sha,
        "license": "apache-2.0",
        "architecture": arch_dict,
        "v5_ext": v5_ext,
        "codec_histogram": dict(sorted(codec_hist.items())),
        "tensors": tensors_meta,
    }
    obs_rw = "|".join(sorted(obs_router_w_dtypes)) if obs_router_w_dtypes else "NOT_OBSERVED"
    obs_rb = "|".join(sorted(obs_router_b_dtypes)) if obs_router_b_dtypes else "NOT_OBSERVED"
    manifest_obj.update(
        adapter.build_v5_manifest_extensions(
            observed_router_weight_dtype=obs_rw,
            observed_router_bias_dtype=obs_rb,
        )
    )

    manifest_raw = canonical_json_bytes(manifest_obj)
    m_off = SLQW_HEADER_BYTES
    m_len = len(manifest_raw)
    require(0 < m_len <= 64 * MIB, "SLQW_BAD_BOUNDS", f"manifest len {m_len} OOB")
    p_off = ((m_off + m_len + 63) // 64) * 64
    pad = b"\x00" * (p_off - (m_off + m_len))
    require(
        payload_bytes <= MAX_SLQW_ARCHIVE_BYTES and p_off <= MAX_SLQW_ARCHIVE_BYTES - payload_bytes,
        "SLQW_BAD_BOUNDS",
        "total archive size exceeds MAX_SLQW_ARCHIVE_BYTES",
    )

    m_crc = zlib.crc32(manifest_raw) & 0xFFFFFFFF
    p_sha = p_sha_h.digest()
    iris_step = iris_fmix32_py(p_crc ^ m_crc)
    iris_full = iris_fmix32_py(iris_step ^ payload_bytes)

    common_u32 = (
        SLQW_MAGIC, SLQW_VERSION_V5, SLQW_HEADER_BYTES, 2, 0,
        arch_dict["num_layers"], arch_dict["hidden_size"], arch_dict["vocab_size"],
        arch_dict["num_experts"], arch_dict["top_k"], arch_dict["moe_intermediate_size"],
        arch_dict["hc_count"], arch_dict["hc_lowrank"], arch_dict["ple_layer_idx"],
        arch_dict["ple_num_heads"], arch_dict["ple_head_dim"],
        arch_dict["bos_token_id"], arch_dict["eos_token_id"],
        c.n_routed_experts, 0, len(tensors_meta),
    )
    hdr = _SLQW5_HDR_STRUCT.pack(
        *common_u32, m_off, m_len, p_off, payload_bytes,
        p_crc, iris_step, iris_full, m_crc, p_sha,
        v5_ext["family_id"], v5_ext["attn_mask"], v5_ext["ssm_kind"], v5_ext["ffn_act"],
        v5_ext["n_global_attn_layers"], v5_ext["n_ssm_layers"], v5_ext["swa_window"], v5_ext["global_head_dim"],
        b"\x00" * 60,
    )
    require(len(hdr) == SLQW_HEADER_BYTES, "SLQW_BAD_HEADER", f"header len {len(hdr)} != 256")

    parent_fd = _safe_open_dir_fd(out_path.parent)
    tmp_name = f".{out_path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = -1
    arch_sha_h = hashlib.sha256()

    def _write_all(buf: bytes | bytearray | memoryview) -> None:
        mv = memoryview(buf)
        sent = 0
        while sent < len(mv):
            n = os.write(fd, mv[sent:])
            require(n > 0, "IO_SHORT_WRITE", f"short write on {out_path.name}")
            sent += n
        arch_sha_h.update(mv)

    try:
        fd = os.open(tmp_name, flags, 0o600, dir_fd=parent_fd)
        _write_all(hdr)
        _write_all(manifest_raw)
        if pad:
            _write_all(pad)
        for pad_len_i, raw_i in ordered_chunks:
            if pad_len_i:
                _write_all(b"\x00" * pad_len_i)
            _write_all(raw_i)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_name, out_path.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        os.fsync(parent_fd)
    except Exception:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp_name, dir_fd=parent_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(parent_fd)

    return {
        "version": SLQW_VERSION_V5,
        "file_bytes": p_off + payload_bytes,
        "manifest_crc32": m_crc,
        "payload_crc32": p_crc,
        "payload_sha256": p_sha.hex(),
        "archive_sha256": arch_sha_h.hexdigest(),
        "codec_histogram": dict(sorted(codec_hist.items())),
    }


def _validate_slqw5_manifest(
    manifest: Any,
    *,
    header_v5_ext: Mapping[str, int],
    header_arch: Mapping[str, int],
    num_tensors: int,
    payload_bytes: int,
) -> None:
    """Fail-closed schema, v5_ext parity, MLA contract, and tensor-table bounds check."""
    require(isinstance(manifest, dict), "SLQW_BAD_MANIFEST", "manifest must be a JSON object")
    require(
        manifest.get("schema") == "sili_vertical_universal.v5",
        "SLQW_BAD_MANIFEST",
        f"unexpected schema {manifest.get('schema')!r}",
    )
    m_fam = manifest.get("family_id")
    require(
        type(m_fam) is int and m_fam == header_v5_ext["family_id"],
        "SLQW_BAD_MANIFEST",
        f"manifest family_id {m_fam!r} != header {header_v5_ext['family_id']}",
    )

    m_v5 = manifest.get("v5_ext")
    req_v5_keys = set(header_v5_ext.keys())
    require(
        isinstance(m_v5, dict) and set(m_v5.keys()) == req_v5_keys,
        "SLQW_BAD_MANIFEST",
        "manifest v5_ext missing or extra keys",
    )
    for k, h_val in header_v5_ext.items():
        mv = m_v5[k]
        require(type(mv) is int, "SLQW_BAD_MANIFEST", f"manifest v5_ext.{k} must be exact int, got {type(mv).__name__}")
        require(mv == h_val, "SLQW_V5_EXT_MISMATCH", f"manifest v5_ext.{k}={mv} != header {h_val}")

    m_arch = manifest.get("architecture")
    require(isinstance(m_arch, dict), "SLQW_BAD_MANIFEST", "manifest architecture must be a JSON object")
    for k, h_val in header_arch.items():
        av = m_arch.get(k)
        require(type(av) is int, "SLQW_BAD_MANIFEST", f"manifest architecture.{k} must be exact int")
        require(av == h_val, "SLQW_BAD_MANIFEST", f"manifest architecture.{k}={av} != header {h_val}")

    is_mla_archive = (
        header_v5_ext["family_id"] == EKA1_FAMILY_ID
        or (header_v5_ext["attn_mask"] & ATTN_MASK_MLA) != 0
    )
    if is_mla_archive:
        require(
            (header_v5_ext["attn_mask"] & ATTN_MASK_GLOBAL) != 0
            and (header_v5_ext["attn_mask"] & ATTN_MASK_K_EQ_V) != 0
            and (header_v5_ext["attn_mask"] & ATTN_MASK_MLA) != 0,
            "SLQW_BAD_MLA_CONTRACT",
            f"MLA archive attn_mask=0x{header_v5_ext['attn_mask']:02x} must set GLOBAL|K_EQ_V|MLA (0x25)",
        )
        require(
            header_v5_ext["n_global_attn_layers"] > 0,
            "SLQW_BAD_MLA_CONTRACT",
            f"MLA archive n_global_attn_layers must be > 0, got {header_v5_ext['n_global_attn_layers']}",
        )
        mla_ext = manifest.get("mla_ext")
        require(isinstance(mla_ext, dict), "SLQW_BAD_MLA_CONTRACT", "MLA archive missing mla_ext")
        kv_rank = require_exact_int(mla_ext.get("kv_lora_rank"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.kv_lora_rank")
        rope_dim = require_exact_int(mla_ext.get("qk_rope_head_dim"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.qk_rope_head_dim")
        comp_elems = require_exact_int(
            mla_ext.get("compressed_kv_elems_per_tok_per_layer"),
            "SLQW_BAD_MLA_CONTRACT",
            "mla_ext.compressed_kv_elems_per_tok_per_layer",
        )
        g_kvh = require_exact_int(mla_ext.get("global_kv_heads"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.global_kv_heads")
        g_hd = require_exact_int(mla_ext.get("global_head_dim"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.global_head_dim")
        g_keqv = require_exact_bool(mla_ext.get("global_k_eq_v"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.global_k_eq_v")
        require_exact_bool(mla_ext.get("rotary_interleaved"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.rotary_interleaved")
        require(
            kv_rank > 0 and rope_dim > 0 and g_kvh == 1 and g_keqv is True,
            "SLQW_BAD_MLA_CONTRACT",
            "invalid MLA compressed KV parameters",
        )
        expected_stride = kv_rank + rope_dim
        require(
            comp_elems == expected_stride and g_hd == expected_stride and header_v5_ext["global_head_dim"] == expected_stride,
            "SLQW_BAD_MLA_CONTRACT",
            (
                f"MLA KV stride mismatch: header global_head_dim={header_v5_ext['global_head_dim']}, "
                f"mla_ext.global_head_dim={g_hd}, compressed={comp_elems}, kv_lora+qk_rope={expected_stride}"
            ),
        )

    tensors = manifest.get("tensors")
    require(
        isinstance(tensors, list) and len(tensors) > 0 and len(tensors) == num_tensors,
        "SLQW_BAD_TENSOR_TABLE",
        f"manifest tensors count {len(tensors) if isinstance(tensors, list) else type(tensors).__name__} != header {num_tensors}",
    )

    req_t_keys = {"name", "codec", "codec_id", "placement", "shape", "offset", "nbytes"}
    seen_names: set[str] = set()
    spans: list[tuple[int, int, str]] = []
    actual_hist: dict[str, int] = {}

    for idx, t in enumerate(tensors):
        require(isinstance(t, dict), "SLQW_BAD_TENSOR_TABLE", f"tensor[{idx}] not a dict")
        require(req_t_keys <= set(t.keys()), "SLQW_BAD_TENSOR_TABLE", f"tensor[{idx}] missing required keys")
        tname = t["name"]
        require(type(tname) is str and len(tname) > 0, "SLQW_BAD_TENSOR_TABLE", f"tensor[{idx}] bad name")
        require(tname not in seen_names, "SLQW_DUP_TENSOR", f"duplicate tensor name {tname!r}")
        seen_names.add(tname)

        cname = t["codec"]
        require(type(cname) is str and cname in CODEC_RATES and cname in CODEC_ID_MAP, "SLQW_BAD_TENSOR_TABLE", f"{tname}: bad codec {cname!r}")
        cid = t["codec_id"]
        require(type(cid) is int and cid == CODEC_ID_MAP[cname], "SLQW_BAD_TENSOR_TABLE", f"{tname}: codec_id mismatch")

        plc = t["placement"]
        require(type(plc) is str and plc in ("GPU", "CPU"), "SLQW_BAD_TENSOR_TABLE", f"{tname}: bad placement {plc!r}")

        if "upstream_dtype" in t:
            udt = t["upstream_dtype"]
            require(
                type(udt) is str and (udt in SAFETENSORS_DTYPE_BYTES or udt == "FP32"),
                "ERR_WEIGHT_DTYPE",
                f"{tname}: bad upstream_dtype {udt!r}",
            )

        raw_sh = t["shape"]
        require(isinstance(raw_sh, list) and len(raw_sh) >= 1, "SLQW_BAD_TENSOR_TABLE", f"{tname}: bad shape")
        elems = 1
        for d in raw_sh:
            require(type(d) is int and d > 0, "SLQW_BAD_TENSOR_TABLE", f"{tname}: non-positive/non-int shape dim {d!r}")
            require(elems <= (1 << 40) // d, "SLQW_BAD_TENSOR_TABLE", f"{tname}: shape product overflow")
            elems *= d

        off = t["offset"]
        nb = t["nbytes"]
        require(type(off) is int and off >= 0 and (off % 64) == 0, "SLQW_BAD_TENSOR_BOUNDS", f"{tname}: unaligned/negative offset {off!r}")
        require(type(nb) is int and nb > 0, "SLQW_BAD_TENSOR_SIZE", f"{tname}: non-positive nbytes {nb!r}")
        exp_nb = _ceil_mul_frac(elems, CODEC_RATES[cname][0])
        require(nb == exp_nb, "SLQW_BAD_TENSOR_SIZE", f"{tname}: nbytes {nb} != expected {exp_nb} for {cname} shape {raw_sh}")
        require(
            off <= payload_bytes and nb <= payload_bytes - off,
            "SLQW_BAD_TENSOR_BOUNDS",
            f"{tname}: span [{off}, {off + nb}) exceeds payload_bytes {payload_bytes}",
        )
        spans.append((off, off + nb, tname))
        actual_hist[cname] = actual_hist.get(cname, 0) + 1

    spans.sort(key=lambda x: x[0])
    prev_end = 0
    prev_name = ""
    for st, en, tname in spans:
        require(
            st >= prev_end,
            "SLQW_TENSOR_OVERLAP",
            f"tensor {tname!r} offset {st} overlaps prior tensor {prev_name!r} ending at {prev_end}",
        )
        prev_end = en
        prev_name = tname

    m_hist = manifest.get("codec_histogram")
    require(isinstance(m_hist, dict), "SLQW_BAD_MANIFEST", "manifest codec_histogram must be dict")
    for ck, cv in m_hist.items():
        require(type(ck) is str and type(cv) is int and cv > 0, "SLQW_BAD_MANIFEST", f"bad codec_histogram entry {ck!r}: {cv!r}")
    require(m_hist == actual_hist, "SLQW_BAD_MANIFEST", f"codec_histogram {m_hist} != tensor table counts {actual_hist}")


def read_and_verify_slqw5(
    path: Path,
    *,
    return_payload: bool = True,
    max_payload_return_bytes: int = MAX_SLQW_PAYLOAD_RETURN_BYTES,
    chunk_bytes: int = 16 * MIB,
    strict_legacy_header_bounds: bool = False,
) -> dict[str, Any]:
    """Fail-closed streaming `.slqw v5` reader verifying header, ABI bounds, manifest, tensor spans, CRC-32, SHA-256, and IRIS."""
    require_exact_bool(return_payload, "SLQW_BAD_ARGS", "return_payload")
    require_exact_bool(strict_legacy_header_bounds, "SLQW_BAD_ARGS", "strict_legacy_header_bounds")
    require_exact_int(max_payload_return_bytes, "SLQW_BAD_ARGS", "max_payload_return_bytes")
    require_exact_int(chunk_bytes, "SLQW_BAD_ARGS", "chunk_bytes")
    require(max_payload_return_bytes >= 0 and chunk_bytes > 0, "SLQW_BAD_ARGS", "bad chunk/payload cap")

    fd, file_size = _safe_open_regular_fd(path, max_bytes=MAX_SLQW_ARCHIVE_BYTES)
    try:
        require(file_size >= SLQW_HEADER_BYTES, "SLQW_BAD_HEADER", f"truncated archive: {file_size} B")
        hdr_raw = os.pread(fd, SLQW_HEADER_BYTES, 0)
        require(len(hdr_raw) == SLQW_HEADER_BYTES, "SLQW_BAD_HEADER", "short header read")
        unpacked = _SLQW5_HDR_STRUCT.unpack_from(hdr_raw, 0)
        magic, version, hdr_bytes = unpacked[0], unpacked[1], unpacked[2]
        require(magic == SLQW_MAGIC, "SLQW_BAD_MAGIC", f"bad magic 0x{magic:08x}")
        require(version == SLQW_VERSION_V5, "SLQW_BAD_VERSION", f"bad version {version}")
        require(hdr_bytes == SLQW_HEADER_BYTES, "SLQW_BAD_HEADER", f"bad hdr_bytes {hdr_bytes}")
        fam_id = unpacked[30]
        attn_mask = unpacked[31]
        if strict_legacy_header_bounds:
            require(
                1 <= fam_id <= LEGACY_SV_FAMILY_MAX and (attn_mask & ~LEGACY_SV_ATTN_MASK_VALID) == 0,
                "SLQW_HEADER_ENUM_BUMP_REQUIRED",
                (
                    f"archive exceeds legacy v5 header bounds: family_id={fam_id} "
                    f"(legacy max={LEGACY_SV_FAMILY_MAX}), attn_mask=0x{attn_mask:02x} "
                    f"(legacy valid=0x{LEGACY_SV_ATTN_MASK_VALID:02x})"
                ),
            )
        require(1 <= fam_id <= SV_FAMILY_MAX, "SLQW_BAD_HEADER", f"bad family_id {fam_id}")
        require((attn_mask & ~SV_ATTN_MASK_VALID) == 0, "SLQW_BAD_HEADER", f"bad attn_mask 0x{attn_mask:x}")
        require(0 <= unpacked[32] <= 2 and 1 <= unpacked[33] <= 4, "SLQW_BAD_HEADER", "bad ssm/act")
        require(unpacked[38] == b"\x00" * 60, "SLQW_BAD_HEADER", "non-zero reserved bytes")

        num_layers = unpacked[5]
        n_global = unpacked[34]
        n_ssm = unpacked[35]
        g_hd = unpacked[37]
        require(
            n_global + n_ssm <= num_layers,
            "SLQW_BAD_HEADER",
            f"n_global ({n_global}) + n_ssm ({n_ssm}) exceeds num_layers ({num_layers})",
        )
        if fam_id == EKA1_FAMILY_ID or (attn_mask & ATTN_MASK_MLA) != 0:
            req_mla = ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA
            require(
                (attn_mask & req_mla) == req_mla,
                "SLQW_BAD_MLA_CONTRACT",
                f"MLA archive attn_mask=0x{attn_mask:02x} must set GLOBAL|K_EQ_V|MLA (0x25)",
            )
            require(g_hd > 0, "SLQW_BAD_MLA_CONTRACT", f"MLA archive global_head_dim must be > 0, got {g_hd}")
            require(
                n_global > 0,
                "SLQW_BAD_MLA_CONTRACT",
                f"MLA archive n_global_attn_layers must be > 0, got {n_global}",
            )
        if n_global > 0:
            require(g_hd > 0, "SLQW_BAD_HEADER", f"global_head_dim must be > 0 when n_global_attn_layers={n_global}")

        num_tensors = unpacked[20]
        m_off, m_len, p_off, p_len = unpacked[21], unpacked[22], unpacked[23], unpacked[24]
        p_crc_exp, iris_step_exp, iris_full_exp, m_crc_exp = unpacked[25], unpacked[26], unpacked[27], unpacked[28]
        p_sha_exp = unpacked[29]

        require(
            m_off == SLQW_HEADER_BYTES and 0 < m_len <= 64 * MIB and m_len <= file_size - m_off,
            "SLQW_BAD_BOUNDS",
            "manifest OOB",
        )
        m_end = m_off + m_len
        require(
            p_off >= m_end
            and (p_off % 64) == 0
            and (p_off - m_end) < 64
            and p_off <= file_size
            and p_len == file_size - p_off,
            "SLQW_BAD_BOUNDS",
            "payload OOB",
        )

        m_bytes = os.pread(fd, m_len, m_off)
        require(len(m_bytes) == m_len, "SLQW_BAD_BOUNDS", "short manifest read")
        pad_len = p_off - m_end
        pad_bytes = os.pread(fd, pad_len, m_end) if pad_len > 0 else b""
        require(len(pad_bytes) == pad_len and all(b == 0 for b in pad_bytes), "SLQW_BAD_HEADER", "non-zero alignment pad")
        m_crc = zlib.crc32(m_bytes) & 0xFFFFFFFF
        require(m_crc == m_crc_exp, "SLQW_BAD_CRC32", "manifest CRC-32 mismatch")

        if return_payload:
            require(
                p_len <= max_payload_return_bytes,
                "SLQW_PAYLOAD_TOO_LARGE_FOR_RAM",
                f"payload {p_len} B > max_payload_return_bytes {max_payload_return_bytes} B (pass return_payload=False)",
            )

        file_sha_h = hashlib.sha256()
        file_sha_h.update(hdr_raw)
        file_sha_h.update(m_bytes)
        if pad_bytes:
            file_sha_h.update(pad_bytes)

        p_crc = 0
        p_sha_h = hashlib.sha256()
        payload_acc = bytearray() if return_payload else None
        pos = p_off
        rem = p_len
        while rem > 0:
            blk = os.pread(fd, min(rem, chunk_bytes), pos)
            require(len(blk) > 0, "SLQW_BAD_BOUNDS", "short payload read")
            p_crc = zlib.crc32(blk, p_crc) & 0xFFFFFFFF
            p_sha_h.update(blk)
            file_sha_h.update(blk)
            if payload_acc is not None:
                payload_acc.extend(blk)
            pos += len(blk)
            rem -= len(blk)

        st_post = os.fstat(fd)
        require(st_post.st_size == file_size, "IO_SIZE_CHANGED", f"{path.name} size changed during verify")
        require(p_crc == p_crc_exp, "SLQW_BAD_CRC32", "payload CRC-32 mismatch")
        p_sha = p_sha_h.digest()
        require(p_sha == p_sha_exp, "SLQW_BAD_SHA256", "payload SHA-256 mismatch")

        iris_step = iris_fmix32_py(p_crc ^ m_crc)
        iris_full = iris_fmix32_py(iris_step ^ p_len)
        require(iris_step == iris_step_exp and iris_full == iris_full_exp, "SLQW_BAD_IRIS", "IRIS fmix32 mismatch")

        header_v5_ext = {
            "family_id": fam_id,
            "attn_mask": attn_mask,
            "ssm_kind": unpacked[32],
            "ffn_act": unpacked[33],
            "n_global_attn_layers": n_global,
            "n_ssm_layers": n_ssm,
            "swa_window": unpacked[36],
            "global_head_dim": g_hd,
        }
        header_arch = {
            "num_layers": num_layers,
            "hidden_size": unpacked[6],
            "vocab_size": unpacked[7],
            "num_experts": unpacked[8],
            "top_k": unpacked[9],
            "moe_intermediate_size": unpacked[10],
            "hc_count": unpacked[11],
            "hc_lowrank": unpacked[12],
            "ple_layer_idx": unpacked[13],
            "ple_num_heads": unpacked[14],
            "ple_head_dim": unpacked[15],
            "bos_token_id": unpacked[16],
            "eos_token_id": unpacked[17],
        }
        manifest = load_json_strict_bytes(m_bytes)
        _validate_slqw5_manifest(
            manifest,
            header_v5_ext=header_v5_ext,
            header_arch=header_arch,
            num_tensors=num_tensors,
            payload_bytes=p_len,
        )

        return {
            "version": version,
            "file_bytes": file_size,
            "payload_offset": p_off,
            "payload_bytes": p_len,
            "v5_ext": header_v5_ext,
            "manifest": manifest,
            "payload": bytes(payload_acc) if payload_acc is not None else None,
            "payload_sha256": p_sha.hex(),
            "archive_sha256": file_sha_h.hexdigest(),
        }
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Pure-Python Reference Math: A3-MLA (Absorbed vs Unabsorbed) + LatentMoE + Mamba-2
# ---------------------------------------------------------------------------

def _rmsnorm_vec(x: Sequence[float], weight: Sequence[float], eps: float = 1e-6) -> list[float]:
    n = len(x)
    require(len(weight) == n and n > 0, "ERR_NORM_DIM", "RMSNorm dim mismatch")
    ms = sum(v * v for v in x) / float(n)
    inv = 1.0 / math.sqrt(ms + eps)
    return [x[i] * inv * weight[i] for i in range(n)]


def _matvec(mat: Sequence[float], rows: int, cols: int, x: Sequence[float]) -> list[float]:
    require(len(mat) == rows * cols and len(x) == cols, "ERR_MATVEC_DIM", "matvec dim mismatch")
    out: list[float] = []
    for r in range(rows):
        base = r * cols
        acc = 0.0
        for c in range(cols):
            acc += mat[base + c] * x[c]
        out.append(acc)
    return out


def _silu(v: float) -> float:
    return v / (1.0 + math.exp(-v)) if v >= -60.0 else 0.0


def _sigmoid(v: float) -> float:
    if v >= 0.0:
        return 1.0 / (1.0 + math.exp(-v))
    e = math.exp(v)
    return e / (1.0 + e)


def yarn_mscale(scale: float, mscale: float) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def yarn_cos_sin_table(
    dim: int,
    seq_len: int,
    *,
    base: float = 10000.0,
    scaling_factor: float = 16.0,
    orig_max_pos: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    mscale: float = 1.0,
    mscale_all_dim: float = 1.0,
) -> tuple[list[list[float]], list[list[float]]]:
    """YaRN cos/sin table matching EKA-1 MLA rotary geometry."""
    require(dim > 0 and (dim % 2) == 0, "ERR_MLA_DIM_MISMATCH", "RoPE dim must be positive even")
    half = dim // 2
    two_pi = 2.0 * math.pi

    def _corr_dim(num_rot: float) -> float:
        return (dim * math.log(orig_max_pos / (num_rot * two_pi))) / (2.0 * math.log(base))

    low = max(math.floor(_corr_dim(beta_fast)), 0)
    high = min(math.ceil(_corr_dim(beta_slow)), dim - 1)
    denom = float(high - low) if high != low else 0.001

    inv_freq: list[float] = []
    for idx in range(half):
        f_extra = 1.0 / (base ** ((2.0 * idx) / float(dim)))
        f_inter = f_extra / scaling_factor
        ramp = min(max((float(idx) - float(low)) / denom, 0.0), 1.0)
        mask = 1.0 - ramp
        inv_freq.append(f_inter * (1.0 - mask) + f_extra * mask)

    emb_scale = yarn_mscale(scaling_factor, mscale) / yarn_mscale(scaling_factor, mscale_all_dim)
    cos_tab: list[list[float]] = []
    sin_tab: list[list[float]] = []
    for pos in range(seq_len):
        angles = [float(pos) * f for f in inv_freq]
        doubled = angles + angles
        cos_tab.append([math.cos(a) * emb_scale for a in doubled])
        sin_tab.append([math.sin(a) * emb_scale for a in doubled])
    return cos_tab, sin_tab


def apply_megatron_mla_rope(
    vec: Sequence[float],
    cos_p: Sequence[float],
    sin_p: Sequence[float],
    *,
    rotary_interleaved: bool = False,
) -> list[float]:
    """Apply MLA RoPE honoring `rotary_interleaved` (half-split vs in-place interleaved even/odd pairs)."""
    require_exact_bool(rotary_interleaved, "ERR_BAD_CONFIG", "rotary_interleaved")
    d = len(vec)
    require(d > 0 and (d % 2) == 0 and len(cos_p) == d and len(sin_p) == d, "ERR_MLA_DIM_MISMATCH", "bad RoPE vec")
    half = d // 2
    if rotary_interleaved:
        out = [0.0] * d
        for i in range(half):
            x_e = float(vec[2 * i])
            x_o = float(vec[2 * i + 1])
            c_i = float(cos_p[i])
            s_i = float(sin_p[i])
            out[2 * i] = x_e * c_i - x_o * s_i
            out[2 * i + 1] = x_o * c_i + x_e * s_i
        return out
    ordered = [float(v) for v in vec]
    rot_half = [-ordered[half + i] for i in range(half)] + [ordered[i] for i in range(half)]
    return [ordered[i] * cos_p[i] + rot_half[i] * sin_p[i] for i in range(d)]


def mla_forward_reference(
    hidden_seq: Sequence[Sequence[float]],
    weights: Mapping[str, Sequence[float]],
    cfg: Eka1ArchConfig,
    *,
    absorbed_kv_cache: bool = True,
    quantize_kv_nvfp4: bool = False,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Exact A3-MLA causal forward supporting BOTH unabsorbed and absorbed compressed latent KV."""
    seq_len = len(hidden_seq)
    H = cfg.hidden_size
    n_h = cfg.num_attention_heads
    r_q = cfg.q_lora_rank
    r_kv = cfg.kv_lora_rank
    d_nope = cfg.qk_nope_head_dim
    d_rope = cfg.qk_rope_head_dim
    d_v = cfg.v_head_dim
    d_q = d_nope + d_rope

    cos_tab, sin_tab = yarn_cos_sin_table(
        d_rope, seq_len,
        base=float(Fraction(cfg.rope_theta_num, cfg.rope_theta_den)),
        scaling_factor=float(cfg.yarn_factor),
        orig_max_pos=cfg.yarn_orig_max_pos,
        beta_fast=float(cfg.yarn_beta_fast),
        beta_slow=float(cfg.yarn_beta_slow),
        mscale=float(Fraction(cfg.yarn_mscale_num, cfg.yarn_mscale_den)),
        mscale_all_dim=float(Fraction(cfg.yarn_mscale_all_dim_num, cfg.yarn_mscale_all_dim_den)),
    )
    ms_all = yarn_mscale(float(cfg.yarn_factor), float(Fraction(cfg.yarn_mscale_all_dim_num, cfg.yarn_mscale_all_dim_den)))
    softmax_scale = (float(d_q) ** -0.5) * ms_all * ms_all

    w_in_ln = weights["input_layernorm.weight"]
    w_qd = weights["self_attention.linear_q_down_proj.weight"]
    w_qln = weights["self_attention.q_layernorm.weight"]
    w_qu = weights["self_attention.linear_q_up_proj.weight"]
    w_kvd = weights["self_attention.linear_kv_down_proj.weight"]
    w_kvln = weights["self_attention.kv_layernorm.weight"]
    w_kvu = weights["self_attention.linear_kv_up_proj.weight"]
    w_o = weights["self_attention.linear_proj.weight"]

    w_uk: list[list[float]] = []
    w_uv: list[list[float]] = []
    stride_head = (d_nope + d_v) * r_kv
    for h_i in range(n_h):
        off = h_i * stride_head
        w_uk.append(list(w_kvu[off : off + d_nope * r_kv]))
        w_uv.append(list(w_kvu[off + d_nope * r_kv : off + stride_head]))

    c_kv_cache: list[list[float]] = []
    k_pe_cache: list[list[float]] = []
    k_unabs_cache: list[list[list[float]]] = []
    v_unabs_cache: list[list[list[float]]] = []
    kv_sqnrs: list[float] = []

    rms_eps = float(Fraction(cfg.rms_norm_eps_num, cfg.rms_norm_eps_den))
    outputs: list[list[float]] = []
    for t in range(seq_len):
        x_norm = _rmsnorm_vec(hidden_seq[t], w_in_ln, eps=rms_eps)
        q_lat = _rmsnorm_vec(_matvec(w_qd, r_q, H, x_norm), w_qln, eps=rms_eps)
        q_full = _matvec(w_qu, n_h * d_q, r_q, q_lat)

        kv_down = _matvec(w_kvd, r_kv + d_rope, H, x_norm)
        c_kv = _rmsnorm_vec(kv_down[:r_kv], w_kvln, eps=rms_eps)
        k_pe_rot = apply_megatron_mla_rope(
            kv_down[r_kv:], cos_tab[t], sin_tab[t], rotary_interleaved=cfg.rotary_interleaved,
        )

        if quantize_kv_nvfp4:
            lat_cat = c_kv + k_pe_rot
            packed_kv = nvfp4_pack_vector(lat_cat)
            rec_kv = nvfp4_unpack_vector(packed_kv)
            kv_sqnrs.append(compute_sqnr_db(lat_cat, rec_kv))
            c_kv_stored = rec_kv[:r_kv]
            k_pe_stored = rec_kv[r_kv:]
        else:
            c_kv_stored = c_kv
            k_pe_stored = k_pe_rot

        c_kv_cache.append(c_kv_stored)
        k_pe_cache.append(k_pe_stored)

        if not absorbed_kv_cache:
            k_t_heads: list[list[float]] = []
            v_t_heads: list[list[float]] = []
            for h_i in range(n_h):
                k_nope_h = _matvec(w_uk[h_i], d_nope, r_kv, c_kv_stored)
                v_h = _matvec(w_uv[h_i], d_v, r_kv, c_kv_stored)
                k_t_heads.append(k_nope_h + k_pe_stored)
                v_t_heads.append(v_h)
            k_unabs_cache.append(k_t_heads)
            v_unabs_cache.append(v_t_heads)

        concat_heads: list[float] = []
        for h_i in range(n_h):
            q_h = q_full[h_i * d_q : (h_i + 1) * d_q]
            q_nope_h = q_h[:d_nope]
            q_pe_h = apply_megatron_mla_rope(
                q_h[d_nope:], cos_tab[t], sin_tab[t], rotary_interleaved=cfg.rotary_interleaved,
            )

            if absorbed_kv_cache:
                q_abs = [0.0] * r_kv
                wuk_h = w_uk[h_i]
                for row in range(d_nope):
                    qv = q_nope_h[row]
                    rb = row * r_kv
                    for col in range(r_kv):
                        q_abs[col] += qv * wuk_h[rb + col]
                logits = [
                    (
                        sum(q_abs[j] * c_kv_cache[s][j] for j in range(r_kv))
                        + sum(q_pe_h[j] * k_pe_cache[s][j] for j in range(d_rope))
                    ) * softmax_scale
                    for s in range(t + 1)
                ]
                m_l = max(logits)
                exps = [math.exp(v - m_l) for v in logits]
                s_e = sum(exps)
                probs = [v / s_e for v in exps]
                c_out = [0.0] * r_kv
                for s in range(t + 1):
                    ps = probs[s]
                    cs = c_kv_cache[s]
                    for j in range(r_kv):
                        c_out[j] += ps * cs[j]
                head_out = _matvec(w_uv[h_i], d_v, r_kv, c_out)
            else:
                q_cat = q_nope_h + q_pe_h
                logits = [
                    sum(q_cat[j] * k_unabs_cache[s][h_i][j] for j in range(d_q)) * softmax_scale
                    for s in range(t + 1)
                ]
                m_l = max(logits)
                exps = [math.exp(v - m_l) for v in logits]
                s_e = sum(exps)
                probs = [v / s_e for v in exps]
                head_out = [0.0] * d_v
                for s in range(t + 1):
                    ps = probs[s]
                    vs = v_unabs_cache[s][h_i]
                    for j in range(d_v):
                        head_out[j] += ps * vs[j]
            concat_heads.extend(head_out)

        outputs.append(_matvec(w_o, H, n_h * d_v, concat_heads))

    stats = {
        "seq_len": seq_len,
        "absorbed_kv_cache": absorbed_kv_cache,
        "quantize_kv_nvfp4": quantize_kv_nvfp4,
        "rotary_interleaved": cfg.rotary_interleaved,
        "cached_elems_per_tok": r_kv + d_rope,
        "nvfp4_kv_min_sqnr_db": round(min(kv_sqnrs), 4) if kv_sqnrs else None,
    }
    return outputs, stats


def latent_moe_forward_reference(
    hidden_seq: Sequence[Sequence[float]],
    weights: Mapping[str, Sequence[float]],
    cfg: Eka1ArchConfig,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Exact EKA-1 LatentMoE forward (FP32 sigmoid router + bias + latent proj/norm + shared)."""
    H = cfg.hidden_size
    d_lat = cfg.moe_latent_size
    d_int = cfg.moe_intermediate_size
    d_sh = cfg.shared_intermediate_size
    E_n = cfg.n_routed_experts
    top_k = cfg.num_experts_per_tok
    routed_scale = float(Fraction(cfg.routed_scaling_factor_num, cfg.routed_scaling_factor_den))

    w_pre_ln = weights["pre_mlp_layernorm.weight"]
    w_router = weights["mlp.router.weight"]
    b_router = weights["mlp.router.e_score_correction_bias"]
    w_fc1_lat = weights["mlp.fc1_latent_proj.weight"]
    w_fc1_ln = weights["mlp.fc1_latent_norm.weight"]
    w_fc2_ln = weights["mlp.fc2_latent_norm.weight"]
    w_fc2_lat = weights["mlp.fc2_latent_proj.weight"]
    w_sh_gate = weights["mlp.shared_experts.linear_fc1.gate_proj.weight"]
    w_sh_up = weights["mlp.shared_experts.linear_fc1.up_proj.weight"]
    w_sh_down = weights["mlp.shared_experts.linear_fc2.weight"]

    outputs: list[list[float]] = []
    routed_indices_log: list[list[int]] = []

    rms_eps = float(Fraction(cfg.rms_norm_eps_num, cfg.rms_norm_eps_den))
    for x_raw in hidden_seq:
        x = _rmsnorm_vec(x_raw, w_pre_ln, eps=rms_eps)
        logits = _matvec(w_router, E_n, H, x)
        scores = [_sigmoid(v) for v in logits]
        choice = [scores[i] + float(b_router[i]) for i in range(E_n)]
        ranked = sorted(range(E_n), key=lambda i: (-choice[i], i))[:top_k]
        routed_indices_log.append(ranked)
        w_topk = [scores[i] for i in ranked]
        if top_k > 1 and cfg.norm_topk_prob:
            denom = sum(w_topk) + 1e-20
            w_topk = [v / denom for v in w_topk]
        w_topk = [v * routed_scale for v in w_topk]

        lat_in = _rmsnorm_vec(_matvec(w_fc1_lat, d_lat, H, x), w_fc1_ln, eps=rms_eps)

        lat_acc = [0.0] * d_lat
        for e_idx, e_w in zip(ranked, w_topk):
            wg = weights[f"mlp.experts.{e_idx}.linear_fc1.gate_proj.weight"]
            wu = weights[f"mlp.experts.{e_idx}.linear_fc1.up_proj.weight"]
            wd = weights[f"mlp.experts.{e_idx}.linear_fc2.weight"]
            g_out = _matvec(wg, d_int, d_lat, lat_in)
            u_out = _matvec(wu, d_int, d_lat, lat_in)
            act = [_silu(g_out[i]) * u_out[i] * e_w for i in range(d_int)]
            e_out = _matvec(wd, d_lat, d_int, act)
            for j in range(d_lat):
                lat_acc[j] += e_out[j]

        y_routed = _matvec(w_fc2_lat, H, d_lat, _rmsnorm_vec(lat_acc, w_fc2_ln, eps=rms_eps))

        sg = _matvec(w_sh_gate, d_sh, H, x)
        su = _matvec(w_sh_up, d_sh, H, x)
        s_act = [_silu(sg[i]) * su[i] for i in range(d_sh)]
        y_shared = _matvec(w_sh_down, H, d_sh, s_act)
        outputs.append([y_routed[j] + y_shared[j] for j in range(H)])

    return outputs, {"selected_experts": routed_indices_log}


def mamba2_concat_split_weights(weights: Mapping[str, Sequence[float]], cfg: Eka1ArchConfig) -> dict[str, Any]:
    """Assemble EKA-1 split Mamba-2 weights into A2-compatible `[z; x; B; C; dt]` & `[x; B; C]` buffers + segment tables."""
    H = cfg.hidden_size
    d_in = cfg.mamba_d_inner
    d_bc = cfg.mamba_d_ssm_bc
    n_h = cfg.mamba_num_heads
    k_c = cfg.mamba_d_conv

    in_specs = (
        ("z", "mixer.in_proj.weight.z", d_in),
        ("x", "mixer.in_proj.weight.x", d_in),
        ("B", "mixer.in_proj.weight.B", d_bc),
        ("C", "mixer.in_proj.weight.C", d_bc),
        ("dt", "mixer.in_proj.weight.dt", n_h),
    )
    packed_in_proj: list[float] = []
    in_proj_segments: dict[str, dict[str, int]] = {}
    row_cursor = 0
    for seg_name, w_key, exp_rows in in_specs:
        require(w_key in weights, "ERR_MAMBA2_MISSING_TENSOR", f"missing {w_key!r}")
        part = [require_finite_float(v, "ERR_MAMBA2_NONFINITE", w_key) for v in weights[w_key]]
        require(
            len(part) == exp_rows * H,
            "ERR_MAMBA2_DIM",
            f"{w_key}: len {len(part)} != {exp_rows * H}",
        )
        in_proj_segments[seg_name] = {
            "row_start": row_cursor,
            "row_end": row_cursor + exp_rows,
            "elem_offset": row_cursor * H,
            "elem_count": exp_rows * H,
        }
        packed_in_proj.extend(part)
        row_cursor += exp_rows

    require(
        len(packed_in_proj) == cfg.mamba_in_proj_dim * H,
        "ERR_MAMBA2_DIM",
        f"packed in_proj len {len(packed_in_proj)} != {cfg.mamba_in_proj_dim * H}",
    )

    conv_specs = (
        ("x", "mixer.conv1d.weight.x", "mixer.conv1d.bias.x", d_in),
        ("B", "mixer.conv1d.weight.B", "mixer.conv1d.bias.B", d_bc),
        ("C", "mixer.conv1d.weight.C", "mixer.conv1d.bias.C", d_bc),
    )
    conv_w: list[float] = []
    conv_b: list[float] = []
    conv1d_segments: dict[str, dict[str, int]] = {}
    ch_cursor = 0
    for seg_name, wk, bk, exp_ch in conv_specs:
        require(wk in weights and bk in weights, "ERR_MAMBA2_MISSING_TENSOR", f"missing {wk!r}/{bk!r}")
        wp = [require_finite_float(v, "ERR_MAMBA2_NONFINITE", wk) for v in weights[wk]]
        bp = [require_finite_float(v, "ERR_MAMBA2_NONFINITE", bk) for v in weights[bk]]
        require(len(wp) == exp_ch * k_c and len(bp) == exp_ch, "ERR_MAMBA2_DIM", f"conv1d {seg_name} shape mismatch")
        conv1d_segments[seg_name] = {
            "channel_start": ch_cursor,
            "channel_end": ch_cursor + exp_ch,
            "weight_elem_offset": ch_cursor * k_c,
            "weight_elem_count": exp_ch * k_c,
        }
        conv_w.extend(wp)
        conv_b.extend(bp)
        ch_cursor += exp_ch

    require(
        len(conv_w) == cfg.mamba_conv_channels * k_c and len(conv_b) == cfg.mamba_conv_channels,
        "ERR_MAMBA2_DIM",
        "packed conv1d shape mismatch",
    )
    return {
        "in_proj": packed_in_proj,
        "conv1d_weight": conv_w,
        "conv1d_bias": conv_b,
        "in_proj_segments": in_proj_segments,
        "conv1d_segments": conv1d_segments,
        "in_proj_shape": [cfg.mamba_in_proj_dim, H],
        "conv1d_weight_shape": [cfg.mamba_conv_channels, k_c],
        "conv1d_bias_shape": [cfg.mamba_conv_channels],
        "in_proj_elems": len(packed_in_proj),
        "conv1d_elems": len(conv_w),
    }


# ---------------------------------------------------------------------------
# HF Jobs Dry-Run Manifest Generator (0 Live Jobs Submitted)
# ---------------------------------------------------------------------------

def build_dry_run_hf_jobs_manifest(
    adapter: Eka1MLALatentMoEAdapter,
    inventory: Mapping[str, Any],
    *,
    namespace: str = "M-Labs",
    slug: str = "silieka1_26b_v2",
    repo_id: str = EKA1_REPO_ID,
    pinned_sha: str = EKA1_PINNED_SHA,
    include_stage2_cpu_verify: bool = False,
    script_ref: str = "src/sili_vertical/v5_hf_packer.py",
) -> dict[str, Any]:
    """Generate `.slqw v5`-compatible `--dry-run` HF Jobs manifest (`0` live submissions)."""
    require(_RX_HF_NAMESPACE.match(namespace) is not None, "ERR_BAD_NAMESPACE", f"unsupported namespace {namespace!r}")
    require(_RX_COMMIT_SHA40.match(pinned_sha) is not None, "ERR_UNPINNED_SHA", f"bad sha {pinned_sha!r}")

    required_adapters = (
        "A2_Mamba2_SplitInProj",
        "A3_MLA_320Elem_YaRN_AbsorbedKV",
        "LatentMoE_2688_1344_FP32Router",
        "H64_ZeroPad_D4_E8",
        "AsyncDeltaWCtx_11MiB",
    )
    validate_no_banned_operators(required_adapters)

    budget_nvfp4 = adapter.compute_exact_vram_budget(
        ctx_tokens=65536, kv_mode="nvfp4", inventory=inventory,
        include_stage2_cpu_verify=include_stage2_cpu_verify,
    )
    budget_bf16 = adapter.compute_exact_vram_budget(
        ctx_tokens=65536, kv_mode="bf16", inventory=inventory,
        include_stage2_cpu_verify=include_stage2_cpu_verify,
    )

    repo_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", slug.replace("_", "-")).strip("-")
    staging_repo = f"{namespace}/{repo_slug}-staging"
    target_repo = f"{namespace}/{repo_slug}"

    stage1_cmd = [
        "hf", "jobs", "uv", "run", "--detach", "--dry-run",
        "--flavor", "rtx-pro-6000", "--timeout", "84m",
        "--namespace", namespace, "--name", f"sili-v5-{slug}-s1",
        "--secrets", "HF_TOKEN", "--",
        script_ref, "--live-pack", "--confirm-paid-run",
        "--slug", slug, "--revision", pinned_sha,
        "--out-dir", f"/outputs/{slug}", "--namespace", namespace,
        "--staging-repo" if include_stage2_cpu_verify else "--target-repo",
        staging_repo if include_stage2_cpu_verify else target_repo,
    ]
    job_entry: dict[str, Any] = {
        "slug": slug,
        "repo_id": repo_id,
        "pinned_sha": pinned_sha,
        "license": "apache-2.0",
        "gated": False,
        "delivery_repo": target_repo,
        "delivery_mode": "stage1_plus_stage2_promote" if include_stage2_cpu_verify else "stage1_direct_private_target",
        "stage1_cmd": stage1_cmd,
    }
    if include_stage2_cpu_verify:
        job_entry["stage2_cmd"] = [
            "hf", "jobs", "uv", "run", "--detach", "--dry-run",
            "--flavor", "cpu-basic", "--timeout", "30m",
            "--namespace", namespace, "--name", f"sili-v5-{slug}-s2",
            "--secrets", "HF_TOKEN", "--",
            script_ref, "--live-stage2-verify", "--confirm-paid-run",
            "--slug", slug, "--revision", pinned_sha,
            "--out-dir", f"/outputs/{slug}", "--namespace", namespace,
            "--staging-repo", staging_repo, "--device", "cpu",
            "--staging-revision", "${STAGE1_COMMIT_SHA40}",
            "--target-repo", target_repo, "--cleanup-staging-repo",
        ]

    return {
        "schema": "sili_vertical.eka1_hf_jobs_dry_run_manifest.v1",
        "live_jobs_submitted": 0,
        "dry_run_only": True,
        "command_argv_mode": "repo_relative_script_ref",
        "header_contract": dict(HEADER_ABI_CONTRACT),
        "upstream": {
            "repo_id": repo_id,
            "pinned_sha": pinned_sha,
            "license": "apache-2.0",
            "weight_files": ["model.safetensors"],
            "sharded": False,
            "total_tensors": inventory["total_tensors"],
            "covered_tensors": inventory["covered_tensors"],
            "backbone_tensors": inventory["backbone_tensors"],
            "stripped_mtp_tensors": inventory["stripped_mtp_tensors"],
            "total_params": inventory["total_params"],
            "backbone_params": inventory["backbone_params"],
            "router_weight_upstream_dtypes": inventory.get("router_weight_upstream_dtypes", {"BF16": 23}),
            "router_bias_upstream_dtypes": inventory.get("router_bias_upstream_dtypes", {"F32": 23}),
            "router_weight_packed_codec": adapter.router_codec,
            "weights_downloaded_locally": False,
        },
        "v5_routing": adapter.build_v5_routing_fields(),
        "mla_kv_contract": {
            "global_kv_heads": 1,
            "global_head_dim": adapter.cfg.mla_kv_latent_elems,
            "global_k_eq_v": True,
            "q_head_dim": adapter.cfg.q_head_dim,
            "rotary_interleaved": adapter.cfg.rotary_interleaved,
            "absorbed_kv_elems_per_tok": adapter.cfg.n_mla_layers * 1 * adapter.cfg.mla_kv_latent_elems,
        },
        "required_adapters": list(required_adapters),
        "exact_vram_64k_nvfp4_kv": budget_nvfp4,
        "exact_vram_64k_bf16_kv": budget_bf16,
        "cost_summary": {
            "flavor": "rtx-pro-6000" + ("+cpu-basic" if include_stage2_cpu_verify else ""),
            "stage1_timeout_min": 84,
            "stage1_hours_fraction": budget_nvfp4["hf_job_stage1_hours_fraction"],
            "stage1_usd_fraction": budget_nvfp4["hf_job_stage1_usd_fraction"],
            "stage1_usd_decimal_str": budget_nvfp4["hf_job_stage1_usd_decimal_str"],
            "total_usd_fraction": budget_nvfp4["hf_job_total_usd_fraction"],
            "total_usd_decimal_str": budget_nvfp4["hf_job_total_usd_decimal_str"],
            "timeout_inclusive_pricing": True,
            "unpriced_buffer_usd": "0",
        },
        "jobs": [job_entry],
    }
