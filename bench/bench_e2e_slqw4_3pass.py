#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-End 3-Pass Cold / Warm / Thermally-Soaked Laptop-8GB Benchmark for Real `.slqw v4` Archives.

Executes the canonical 3-Pass Laptop-8GB protocol directly on a `.slqw v4` model archive
(such as 14.67 GiB Qwen4-35B-A3B `siliqwen4_b2.slqw` + optional K=1 LoRA sidecar):
  - Pass 1 (COLD_FILE_BACKED): Evicts file-backed cold experts, PLE shards, and embeddings
    from the Linux page cache via `madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)`.
  - Pass 2 (WARM_PAGE_CACHE_COOL_GPU): Immediate re-run on warm OS page cache & cool GPU.
  - Pass 3 (THERMALLY_SOAKED_GPU): Bounded GPU compute soak (<= 15s, strict < 85 C abort cap)
    followed by identical greedy decode (`temp=0`, fixed prompt, `max_new_tokens=32`).

Honest NVML Laptop Disclaimer:
  Energy and power readings on laptops are not guaranteed to be consistent due to
  uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic
  power limits).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import stat as _stat
import subprocess
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_BENCH_DIR = _REPO_ROOT / "bench"
for _p in (_SRC_DIR, _BENCH_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench_cold_warm_laptop import classify_bottleneck_regime  # noqa: E402
from sili_vertical.center2_runtime import NvmlTelemetryMonitor  # noqa: E402
from sili_vertical.codecs_ref import (  # noqa: E402
    GIB,
    SiliVerticalError,
    canonical_json_bytes,
    require,
)
from sili_vertical.native_bridge import NativeEngine  # noqa: E402
from sili_vertical.slqw4_native_runtime import (  # noqa: E402
    Slqw4NativeRuntime,
    _read_regular_nofollow_bytes,
)

ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

DEFAULT_PROMPT = (
    "<|im_start|>user\n"
    "Explain why the D4 lattice is an effective 4-dimensional vector quantizer for neural network weights "
    "in three concise bullet points.<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def _stream_sha256_regular_nofollow(
    path: Path, chunk_bytes: int = 4 * 1024 * 1024
) -> tuple[str, int]:
    """Single-open fail-closed streaming SHA-256 of a regular file (O_DIRECTORY|O_NOFOLLOW walk + fstat S_ISREG)."""
    p_str = str(path)
    require(len(p_str) > 0, "BAD_PATH", "empty archive path rejected")
    flags_dir = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    flags_leaf = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    is_abs = p_str.startswith("/")
    parts = [seg for seg in p_str.split("/") if seg and seg != "."]
    require(len(parts) > 0, "BAD_PATH", f"invalid archive path: {path.name}")
    dirfd = os.open("/" if is_abs else ".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for seg in parts[:-1]:
            nxt = os.open(seg, flags_dir, dir_fd=dirfd)
            os.close(dirfd)
            dirfd = nxt
        leaf_fd = os.open(parts[-1], flags_leaf, dir_fd=dirfd)
        try:
            st0 = os.fstat(leaf_fd)
            require(_stat.S_ISREG(st0.st_mode), "NOT_REGULAR", f"{path.name} is not a regular file")
            hasher = hashlib.sha256()
            total = 0
            while True:
                buf = os.read(leaf_fd, chunk_bytes)
                if not buf:
                    break
                hasher.update(buf)
                total += len(buf)
            st1 = os.fstat(leaf_fd)
            require(_stat.S_ISREG(st1.st_mode), "NOT_REGULAR", f"{path.name} changed type during hash")
            require(
                st1.st_size == total,
                "ARCHIVE_SIZE_CHANGED",
                f"{path.name} size changed during streaming hash ({total} != {st1.st_size})",
            )
            return hasher.hexdigest(), total
        finally:
            os.close(leaf_fd)
    except OSError as exc:
        raise SiliVerticalError("SAFE_OPEN_ERR", f"fail-closed open rejected {path.name}: {exc}") from exc
    finally:
        if dirfd >= 0:
            os.close(dirfd)


def verify_archive_sha256_prefix(
    archive_path: Path, expected_sha256_prefix: str
) -> tuple[str, str | None, int]:
    """Stream-hash the actual `.slqw` archive fail-closed and cross-check SHA256SUMS if present."""
    require(
        isinstance(expected_sha256_prefix, str) and len(expected_sha256_prefix.strip()) > 0,
        "BAD_SHA_PREFIX",
        "expected_sha256_prefix must be a non-empty hex string",
    )
    pfx = expected_sha256_prefix.strip().lower()
    require(
        1 <= len(pfx) <= 64 and all(c in "0123456789abcdef" for c in pfx),
        "BAD_SHA_PREFIX",
        f"expected_sha256_prefix must be 1..64 hex chars, got {expected_sha256_prefix!r}",
    )

    computed_sha, total_bytes = _stream_sha256_regular_nofollow(archive_path)
    require(
        computed_sha.startswith(pfx),
        "ARCHIVE_SHA_MISMATCH",
        f"computed archive sha256 {computed_sha[:16]} != expected prefix {pfx}",
    )

    recorded_sha: str | None = None
    sums_p = archive_path.parent / "SHA256SUMS"
    if os.path.lexists(sums_p):
        raw_sums = _read_regular_nofollow_bytes(sums_p, max_bytes=16 * 1024 * 1024)
        for line in raw_sums.decode("utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and parts[1].lstrip("*") == archive_path.name:
                recorded_sha = parts[0].strip().lower()
                break
        if recorded_sha is not None:
            require(
                recorded_sha == computed_sha,
                "ARCHIVE_SHA_MISMATCH",
                f"SHA256SUMS entry {recorded_sha[:16]} disagrees with computed archive sha256 {computed_sha[:16]}",
            )
    return computed_sha, recorded_sha, total_bytes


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
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return int(lines[0]) if lines else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _load_tokenizer(tokenizer_path: Path | None) -> Any:
    if tokenizer_path is None or not tokenizer_path.is_file():
        return None
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(tokenizer_path))


def _encode_prompt(tok: Any, prompt_text: str) -> list[int]:
    if tok is None:
        return [1, 7, 13, 29, 41]
    enc = tok.encode(prompt_text, add_special_tokens=False)
    ids = [int(x) for x in enc.ids]
    require(len(ids) > 0, "EMPTY_PROMPT_ENC", "tokenizer produced 0 prompt tokens")
    return ids


def _decode_tokens(tok: Any, token_ids: Sequence[int]) -> str:
    if tok is None:
        return " ".join(str(x) for x in token_ids)
    return str(tok.decode([int(x) for x in token_ids], skip_special_tokens=False))


def _render_markdown(rep: dict[str, Any]) -> str:
    p1 = rep["three_pass"]["pass_1_cold"]
    p2 = rep["three_pass"]["pass_2_warm"]
    p3 = rep["three_pass"]["pass_3_soaked"]
    cls = rep["three_pass"]["classification"]
    lines = [
        "# `sili-vertical` Live End-to-End 3-Pass Laptop-8GB Telemetry",
        "",
        f"> **Hardware / Energy Disclaimer:** {rep['energy_disclaimer']}",
        "",
        f"- **Archive:** `{rep['archive']['filename']}` (`{rep['archive']['file_gib']} GiB`, `K=1 LoRA={rep['archive']['lora_attached']}`, `KV={rep['runtime']['kv_cache_mode']}`)",
        f"- **Load Time:** `{rep['runtime']['load_seconds']} s` | **Hot VRAM Experts:** `{rep['runtime']['vram_experts']}/{rep['runtime']['num_experts']}` | **Hot Hit Rate:** `{p2['hot_hit_rate']*100:.2f}%`",
        f"- **Warm Decode Speedup vs 0.15 tok/s Pure-Python Baseline:** **`{rep['speedups']['warm_vs_py_baseline_0p15x']}x`** (`{p2['decode_tok_s']} tok/s`)",
        f"- **Warm vs Cold Speedup:** `{rep['speedups']['warm_vs_cold_decode_x']}x` decode / `{rep['speedups']['cold_vs_warm_ttft_ratio']}x` cold TTFT penalty",
        f"- **Bottleneck Classification:** `{cls['primary_regime']}`",
        "",
        "| Pass | `majflt` | `minflt` | `VmRSS (MiB)` | `Peak VRAM (GiB)` | `SM MHz` | `Mem MHz` | `Power (W)` | `Temp (C)` | `Throttle` | `TTFT (ms)` | `Decode tok/s` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for label, p in (
        ("Pass 1 (Cold `FADV_DONTNEED`)", p1),
        ("Pass 2 (Warm Cache, Cool GPU)", p2),
        ("Pass 3 (Thermally Soaked `<85C`)", p3),
    ):
        lines.append(
            f"| {label} | {p['majflt_delta']} | {p['minflt_delta']} | {p['vm_rss_mib']:.1f} | "
            f"{p['peak_vram_gib']:.4f} | {p['gpu_sm_mhz']:.1f} | {p['gpu_mem_mhz']:.1f} | "
            f"{p['nvml_avg_power_w']:.2f} | {p['gpu_temp_c']} (max {p['gpu_temp_max_c']}) | "
            f"`{p['throttle_mask']}` | {p['ttft_ms']:.2f} | **{p['decode_tok_s']:.3f}** |"
        )
    lines.extend([
        "",
        f"- **3-Pass Token Parity:** `pass1==pass2==pass3: {rep['determinism']['all_3_passes_exact_tokens']}` (`{p2['n_decoded']}` new tokens)",
        f"- **Post-Teardown VRAM:** `torch.cuda.memory_allocated()=={rep['teardown']['torch_memory_allocated_bytes']} B`, `nvidia-smi={rep['teardown']['post_run_nvidia_smi_mib']} MiB`",
        f"- **Generated Text (Pass 2):** `{p2['generated_text']}`",
        "",
    ])
    return "\n".join(lines)


def run_e2e_3pass_benchmark(
    archive_path: Path,
    *,
    lora_path: Path | None = None,
    tokenizer_path: Path | None = None,
    device: str = "cuda:0",
    prompt_text: str = DEFAULT_PROMPT,
    max_new_tokens: int = 32,
    soak_seconds: float = 8.0,
    kv_cache_mode: str = "packed_q5",
    baseline_py_tok_s: float = 0.15,
    expected_sha256_prefix: str | None = None,
    verify_payload_crc: bool = False,
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> dict[str, Any]:
    import torch

    require(0.0 <= soak_seconds <= 15.0, "SOAK_CAP", f"soak_seconds must be in [0, 15], got {soak_seconds}")

    # Stream-hash actual archive file fail-closed BEFORE opening/loading weights when pinned
    computed_sha: str | None = None
    recorded_sha: str | None = None
    if expected_sha256_prefix is not None:
        computed_sha, recorded_sha, file_bytes = verify_archive_sha256_prefix(
            archive_path, expected_sha256_prefix
        )
    else:
        require(archive_path.is_file(), "ARCHIVE_NOT_FOUND", f"archive not found: {archive_path.name}")
        file_bytes = int(archive_path.stat().st_size)

    # Read archive header payload sha256 without duplicating weights
    engine = NativeEngine()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available() and engine.cuda_available()
    if device.startswith("cuda"):
        require(use_cuda, "CUDA_REQUIRED", "CUDA device requested but unavailable")

    tok = _load_tokenizer(tokenizer_path)
    prompt_ids = _encode_prompt(tok, prompt_text)

    nvml: NvmlTelemetryMonitor | None = None
    if use_cuda:
        mon = NvmlTelemetryMonitor(0)
        if mon.open():
            nvml = mon

    soak_info: dict[str, Any] = {
        "performed": False,
        "soak_seconds_actual": 0.0,
        "bursts": 0,
        "max_temp_c": 0,
        "aborted_for_thermal_cap": False,
        "thermal_abort_limit_c": 85,
    }

    try:
        with Slqw4NativeRuntime(
            archive_path,
            lora_path=lora_path,
            device=device,
            kv_cache_mode=kv_cache_mode,
            lm_head_tile_rows=8192,
            verify_payload_crc=verify_payload_crc,
            drop_load_page_cache=True,
            engine=engine,
        ) as rt:
            payload_sha = bytes(rt.mm.header.payload_sha256).hex() if rt.mm is not None else ""

            runtime_meta = {
                "device": device,
                "kv_cache_mode": kv_cache_mode,
                "lm_head_tile_rows": rt.lm_head_tile_rows,
                "verify_payload_crc": bool(verify_payload_crc),
                "load_seconds": rt.load_seconds,
                "num_layers": rt.cfg.num_layers,
                "num_experts": rt.cfg.num_experts,
                "vram_experts": rt.vram_experts,
                "cpu_experts": rt.cpu_experts,
                "lora_targets_loaded": len(rt.lora_adapters),
            }

            # Pass 1: Cold File-Backed via POSIX_FADV_DONTNEED + MADV_DONTNEED
            pass1 = rt.generate_greedy(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                drop_page_cache_before=True,
                nvml_monitor=nvml,
                stop_on_eos=False,
            )
            pass1["generated_text"] = _decode_tokens(tok, pass1["new_tokens"])

            # Pass 2: Warm Page-Cache, Cool GPU
            pass2 = rt.generate_greedy(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                drop_page_cache_before=False,
                nvml_monitor=nvml,
                stop_on_eos=False,
            )
            pass2["generated_text"] = _decode_tokens(tok, pass2["new_tokens"])

            # Bounded Thermal Soak (<= 15s, strict < 85 C NVML cap; fail-closed without NVML)
            if use_cuda and soak_seconds > 0.0:
                require(nvml is not None, "SOAK_NO_NVML", "refusing GPU thermal soak without live NVML telemetry")
                t_s0 = time.perf_counter()
                bursts = 0
                max_t = 0
                aborted = False
                while (time.perf_counter() - t_s0) < soak_seconds:
                    s_now = nvml.sample_once()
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
                s_end = nvml.sample_once()
                if s_end is not None:
                    max_t = max(max_t, s_end.temp_c)
                soak_info = {
                    "performed": True,
                    "soak_seconds_actual": round(time.perf_counter() - t_s0, 3),
                    "bursts": bursts,
                    "max_temp_c": max_t,
                    "aborted_for_thermal_cap": aborted,
                    "thermal_abort_limit_c": 85,
                }

            # Pass 3: Thermally-Soaked GPU
            pass3 = rt.generate_greedy(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                drop_page_cache_before=False,
                nvml_monitor=nvml,
                stop_on_eos=False,
            )
            pass3["generated_text"] = _decode_tokens(tok, pass3["new_tokens"])
            lora_attached = len(rt.lora_adapters) > 0
    finally:
        if nvml is not None:
            nvml.close()

    # Verify clean VRAM teardown
    gc.collect()
    if use_cuda:
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()
        torch_alloc_after = int(torch.cuda.memory_allocated(0))
        torch_res_after = int(torch.cuda.memory_reserved(0))
        smi_after = _query_nvidia_smi_used_mib()
    else:
        torch_alloc_after = 0
        torch_res_after = 0
        smi_after = None

    require(torch_alloc_after == 0, "VRAM_TEARDOWN_LEAK", f"torch.cuda.memory_allocated(0)={torch_alloc_after} != 0")

    cls = classify_bottleneck_regime(
        pass1,
        pass2,
        pass3,
        python_vs_native_speedup=float(pass2["decode_tok_s"]) / max(baseline_py_tok_s, 1e-6),
        active_backend="cuda" if use_cuda else "c11_cpu",
    )

    all_exact_tokens = (pass1["generated_ids"] == pass2["generated_ids"]) and (
        pass2["generated_ids"] == pass3["generated_ids"]
    )
    all_exact_shas = (pass1["step_logits_sha256"] == pass2["step_logits_sha256"]) and (
        pass2["step_logits_sha256"] == pass3["step_logits_sha256"]
    )

    report: dict[str, Any] = {
        "schema": "sili_vertical.e2e_slqw4_three_pass.v1",
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "archive": {
            "filename": archive_path.name,
            "file_bytes": file_bytes,
            "file_gib": round(file_bytes / float(GIB), 4),
            "header_payload_sha256": payload_sha,
            "computed_file_sha256": computed_sha,
            "recorded_file_sha256": recorded_sha,
            "lora_attached": lora_attached,
        },
        "runtime": runtime_meta,
        "prompt": {
            "text": prompt_text,
            "prompt_len": len(prompt_ids),
            "max_new_tokens": max_new_tokens,
        },
        "three_pass": {
            "pass_1_cold": pass1,
            "pass_2_warm": pass2,
            "pass_3_soaked": pass3,
            "soak": soak_info,
            "classification": cls,
        },
        "speedups": {
            "baseline_pure_python_tok_s": baseline_py_tok_s,
            "cold_vs_py_baseline_0p15x": round(float(pass1["decode_tok_s"]) / baseline_py_tok_s, 2),
            "warm_vs_py_baseline_0p15x": round(float(pass2["decode_tok_s"]) / baseline_py_tok_s, 2),
            "soaked_vs_py_baseline_0p15x": round(float(pass3["decode_tok_s"]) / baseline_py_tok_s, 2),
            "warm_vs_cold_decode_x": round(float(pass2["decode_tok_s"]) / max(float(pass1["decode_tok_s"]), 1e-6), 3),
            "cold_vs_warm_ttft_ratio": round(float(pass1["ttft_ms"]) / max(float(pass2["ttft_ms"]), 1e-6), 3),
        },
        "determinism": {
            "all_3_passes_exact_tokens": all_exact_tokens,
            "all_3_passes_exact_logit_sha256": all_exact_shas,
        },
        "teardown": {
            "torch_memory_allocated_bytes": torch_alloc_after,
            "torch_memory_reserved_bytes": torch_res_after,
            "post_run_nvidia_smi_mib": smi_after,
        },
    }
    report["report_sha256"] = hashlib.sha256(canonical_json_bytes(report)).hexdigest()

    md = _render_markdown(report)
    if out_json is not None:
        out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.write_text(md, encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live 3-Pass Cold/Warm/Soaked End-to-End .slqw v4 Benchmark")
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--soak-seconds", type=float, default=8.0)
    ap.add_argument("--kv-cache-mode", choices=("packed_q5", "fp32"), default="packed_q5")
    ap.add_argument("--expected-sha256-prefix", type=str, default=None)
    ap.add_argument("--verify-payload-crc", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args(argv)
    rep = run_e2e_3pass_benchmark(
        args.archive,
        lora_path=args.lora,
        tokenizer_path=args.tokenizer,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        soak_seconds=args.soak_seconds,
        kv_cache_mode=args.kv_cache_mode,
        expected_sha256_prefix=args.expected_sha256_prefix,
        verify_payload_crc=args.verify_payload_crc,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(_render_markdown(rep))
    print(f"REPORT_SHA256={rep['report_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
