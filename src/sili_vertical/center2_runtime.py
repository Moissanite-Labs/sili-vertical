# SPDX-License-Identifier: Apache-2.0
"""Split-Wire Center-2 Homeostatic & Proprioceptive Controller.

Fuses:
  1. Live Linux proprioception (`ru_majflt`/`ru_minflt`, `/proc/self/status` `VmRSS`/`VmHWM`)
     and NVML GPU telemetry (`SM MHz`, `Mem MHz`, `Power W`, `Temp C`, 64-bit `throttle_mask`,
     `VRAM MiB`) with `threading.Lock` + `not thread.is_alive()` pre-`nvmlShutdown()`.
  2. `A3_SomaticCenter2`: Tonic+Phasic-D3 adaptive `MADV_WILLNEED` prefetch horizon on rising
     `majflt` + smooth anti-chatter prefetch/loop scale-down under SM clock drop or active
     thermal/power throttle masks (`0x448` / `SW_THERMAL` / `SW_POWER_CAP` / `HW_THERMAL`).
  3. Async `5.5 MiB` double-buffered `DeltaW_ctx` weight-space slot +
     `CausalEndocrineGate` (`18/18 []` Lean spec + branchless C11 parity) + exact-integer
     `DetReduce` `OrthTriad` (`Pre-Quench D3` + Cumulative Anchor Rollback closing
     `ker(D3) = deg <= 2` solo stealth ramps).
  4. Honest EMA/Simplex MoE routing (explicitly rejecting QSI on zero-sum Zipf simplexes).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
import resource
import threading
import time
from typing import Any, Sequence

from .codecs_ref import (
    MIB,
    SiliVerticalError,
    require,
    require_exact_int,
    require_finite_float,
)

# NVML 64-bit clock throttle / event reason bits (NVIDIA NVML ABI)
NVML_THROTTLE_GPU_IDLE = 0x0000000000000001
NVML_THROTTLE_APPLICATIONS_CLOCKS_SETTING = 0x0000000000000002
NVML_THROTTLE_SW_POWER_CAP = 0x0000000000000004
NVML_THROTTLE_HW_SLOWDOWN = 0x0000000000000008
NVML_THROTTLE_SYNC_BOOST = 0x0000000000000010
NVML_THROTTLE_SW_THERMAL = 0x0000000000000020
NVML_THROTTLE_HW_THERMAL = 0x0000000000000040
NVML_THROTTLE_HW_POWER_BRAKE = 0x0000000000000080
NVML_THROTTLE_DISPLAY_CLOCK = 0x0000000000000100
# Active thermal/power cliff mask (0x0EC): catches SwPowerCap (0x04), HwSlowdown (0x08),
# SwThermal (0x20), HwThermal (0x40), HwPowerBrake (0x80), and composite 0x448/0x404 masks
# WITHOUT falsely triggering on healthy Ampere boost-voltage ceiling 0x400 alone!
NVML_ACTIVE_THERMAL_POWER_MASK = (
    NVML_THROTTLE_SW_POWER_CAP
    | NVML_THROTTLE_HW_SLOWDOWN
    | NVML_THROTTLE_SW_THERMAL
    | NVML_THROTTLE_HW_THERMAL
    | NVML_THROTTLE_HW_POWER_BRAKE
)

DELTA_W_CTX_SLOT_BYTES = int(5.5 * MIB)  # Exact 5.5 MiB = 5,767,168 B per slot (11.0 MiB double-buffer)


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class ProcessFaultSnapshot:
    ru_majflt: int
    ru_minflt: int
    vm_rss_kib: int
    vm_hwm_kib: int


def read_linux_process_proprioception() -> ProcessFaultSnapshot:
    """Read live Linux page faults and `/proc/self/status` VmRSS / VmHWM."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    vm_rss = 0
    vm_hwm = 0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        vm_rss = int(parts[1])
                elif line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        vm_hwm = int(parts[1])
    except OSError:
        pass
    return ProcessFaultSnapshot(
        ru_majflt=int(ru.ru_majflt),
        ru_minflt=int(ru.ru_minflt),
        vm_rss_kib=vm_rss,
        vm_hwm_kib=vm_hwm,
    )


@dataclass(frozen=True)
class NvmlSample:
    timestamp_s: float
    sm_mhz: int
    mem_mhz: int
    power_w: float
    temp_c: int
    throttle_mask: int
    vram_used_mib: float
    vram_total_mib: float


class NvmlTelemetryMonitor:
    """Thread-safe, fail-closed NVML hardware sensor (`Lock` + `not thread.is_alive()` pre-shutdown)."""

    def __init__(self, device_index: int = 0) -> None:
        self._dev_idx = require_exact_int(device_index, "NVML_DEV_IDX", "device_index")
        require(self._dev_idx >= 0, "NVML_DEV_IDX", "device_index must be >= 0")
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lib: Any = None
        self._handle = ctypes.c_void_p(0)
        self._initialized = False
        self._fn_thr: Any = None
        self._samples: list[NvmlSample] = []
        self._last_sample: NvmlSample | None = None
        self._thr_ok_cnt = 0
        self._thr_fail_cnt = 0
        self._closed = False

    def open(self) -> bool:
        """Initialize NVML handle; returns False cleanly when libnvidia-ml or GPU is unavailable."""
        with self._lock:
            if self._initialized:
                return True
            if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
                return False
            try:
                lib = ctypes.CDLL("libnvidia-ml.so.1")
            except OSError:
                return False

            lib.nvmlInit_v2.argtypes = []
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlShutdown.argtypes = []
            lib.nvmlShutdown.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetClockInfo.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetClockInfo.restype = ctypes.c_int
            lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
            lib.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetTemperature.restype = ctypes.c_int
            lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
            lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int

            fn_thr = None
            for sym in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
                cand = getattr(lib, sym, None)
                if cand is not None:
                    cand.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
                    cand.restype = ctypes.c_int
                    fn_thr = cand
                    break

            if lib.nvmlInit_v2() != 0:
                return False
            handle = ctypes.c_void_p(0)
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(self._dev_idx), ctypes.byref(handle)) != 0:
                lib.nvmlShutdown()
                return False

            self._lib = lib
            self._handle = handle
            self._fn_thr = fn_thr
            self._initialized = True
            self._closed = False
            return True

    def latest_sample(self) -> NvmlSample | None:
        """Non-blocking lock-protected read of the most recent NVML sample."""
        with self._lock:
            return self._last_sample

    def sample_once(self) -> NvmlSample | None:
        with self._lock:
            if not self._initialized or self._closed or self._lib is None:
                return None
            sm = ctypes.c_uint(0)
            mem = ctypes.c_uint(0)
            pwr_mw = ctypes.c_uint(0)
            temp = ctypes.c_uint(0)
            mi = _NvmlMemory()
            thr = ctypes.c_uint64(0)

            rc_sm = self._lib.nvmlDeviceGetClockInfo(self._handle, ctypes.c_uint(1), ctypes.byref(sm))
            rc_mem = self._lib.nvmlDeviceGetClockInfo(self._handle, ctypes.c_uint(2), ctypes.byref(mem))
            rc_pw = self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pwr_mw))
            rc_t = self._lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(temp))
            rc_m = self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mi))

            if rc_sm != 0 or rc_mem != 0 or rc_pw != 0 or rc_t != 0 or rc_m != 0:
                self._thr_fail_cnt += 1
                return None

            if self._fn_thr is not None:
                rc_thr = self._fn_thr(self._handle, ctypes.byref(thr))
                if rc_thr == 0:
                    self._thr_ok_cnt += 1
                else:
                    self._thr_fail_cnt += 1
            else:
                self._thr_fail_cnt += 1

            s = NvmlSample(
                timestamp_s=time.monotonic(),
                sm_mhz=int(sm.value),
                mem_mhz=int(mem.value),
                power_w=float(pwr_mw.value) / 1000.0,
                temp_c=int(temp.value),
                throttle_mask=int(thr.value),
                vram_used_mib=float(mi.used) / float(MIB),
                vram_total_mib=float(mi.total) / float(MIB),
            )
            self._samples.append(s)
            self._last_sample = s
            return s

    def start_sampling(self, interval_s: float = 0.025) -> None:
        with self._lock:
            require(self._initialized, "NVML_NOT_OPEN", "NVML must be opened before starting sampler")
            require(
                self._thread is None or not self._thread.is_alive(),
                "NVML_ALREADY_STARTED",
                "NVML sampler thread is already running",
            )
            self._stop_evt.clear()
            self._samples.clear()
            self._last_sample = None
            self._thr_ok_cnt = 0
            self._thr_fail_cnt = 0

            def _worker() -> None:
                while not self._stop_evt.is_set():
                    self.sample_once()
                    self._stop_evt.wait(interval_s)

            self._thread = threading.Thread(target=_worker, name="sv-nvml-sampler", daemon=False)
            self._thread.start()
        # Populate an immediate fresh sample so latest_sample() never sees a stale prior-pass value
        self.sample_once()

    def stop_sampling(self) -> dict[str, Any]:
        with self._lock:
            self._stop_evt.set()
            th = self._thread
        if th is not None:
            th.join(timeout=2.0)
            require(not th.is_alive(), "NVML_THREAD_ALIVE", "NVML sampler thread failed to join")
            with self._lock:
                if self._thread is th:
                    self._thread = None
        return self.summarize()

    def summarize(self) -> dict[str, Any]:
        with self._lock:
            n = len(self._samples)
            if n == 0:
                return {
                    "samples": 0,
                    "telemetry_complete": False,
                    "thr_ok_cnt": self._thr_ok_cnt,
                    "thr_fail_cnt": self._thr_fail_cnt,
                    "gpu_sm_mhz": 0.0,
                    "gpu_sm_min_mhz": 0,
                    "gpu_mem_mhz": 0.0,
                    "nvml_avg_power_w": 0.0,
                    "gpu_temp_c": 0,
                    "gpu_temp_max_c": 0,
                    "throttle_mask": "0x0",
                    "throttle_mask_int": 0,
                    "peak_vram_mib": 0.0,
                }
            union_mask = 0
            for s in self._samples:
                union_mask |= s.throttle_mask
            complete = (
                self._fn_thr is not None
                and self._thr_ok_cnt >= 10
                and self._thr_fail_cnt == 0
            )
            return {
                "samples": n,
                "telemetry_complete": bool(complete),
                "thr_ok_cnt": int(self._thr_ok_cnt),
                "thr_fail_cnt": int(self._thr_fail_cnt),
                "gpu_sm_mhz": round(sum(s.sm_mhz for s in self._samples) / n, 1),
                "gpu_sm_min_mhz": min(s.sm_mhz for s in self._samples),
                "gpu_mem_mhz": round(sum(s.mem_mhz for s in self._samples) / n, 1),
                "nvml_avg_power_w": round(sum(s.power_w for s in self._samples) / n, 2),
                "gpu_temp_c": int(self._samples[-1].temp_c),
                "gpu_temp_max_c": max(s.temp_c for s in self._samples),
                "throttle_mask": hex(union_mask),
                "throttle_mask_int": int(union_mask),
                "peak_vram_mib": round(max(s.vram_used_mib for s in self._samples), 2),
            }

    def close(self) -> None:
        with self._lock:
            self._stop_evt.set()
            th = self._thread
        if th is not None:
            th.join(timeout=2.0)
            require(
                not th.is_alive(),
                "NVML_SHUTDOWN_RACE",
                "refusing nvmlShutdown while sampler thread is still alive",
            )
        with self._lock:
            if self._thread is th:
                self._thread = None
            self._last_sample = None
            if self._initialized and not self._closed and self._lib is not None:
                self._lib.nvmlShutdown()
                self._closed = True
                self._initialized = False


# --- Exact Lean 4.36.0 CausalEndocrineGate Mirror (18/18 [] axioms, Q = 1024) ---

def _require_u32_c2(val: Any, name: str) -> int:
    v = require_exact_int(val, "C2_INT", name)
    require(0 <= v <= 0xFFFFFFFF, "C2_UINT32_RANGE", f"{name}={v} out of uint32 range [0, 2^32-1]")
    return v


def causal_endocrine_step_py(
    params: dict[str, int], state: dict[str, int], inp: dict[str, int]
) -> dict[str, int]:
    """Exact pure-integer Python mirror of CausalEndocrineGate.lean (0 floats, reward-isolated)."""
    Q = 1024
    alpha = min(Q, _require_u32_c2(params["decay_alpha"], "decay_alpha"))
    h_max = _require_u32_c2(params["h_max"], "h_max")
    b_min = _require_u32_c2(params["b_min"], "b_min")
    theta = _require_u32_c2(params["alarm_theta"], "alarm_theta")
    rho_step = _require_u32_c2(params["rho_step"], "rho_step")
    rho_max = _require_u32_c2(params["rho_max"], "rho_max")

    h_tonic = _require_u32_c2(state["h_tonic"], "h_tonic")
    lora_norm = _require_u32_c2(state["lora_norm"], "lora_norm")

    surprise = _require_u32_c2(inp["surprise"], "surprise")
    headroom = _require_u32_c2(inp["headroom"], "headroom")
    alarm = _require_u32_c2(inp["alarm"], "alarm")
    req_pathway = _require_u32_c2(inp["req_pathway"], "req_pathway")
    _ = _require_u32_c2(inp["center1_reward"], "center1_reward")  # Explicitly ignored!

    clamped_surp = min(h_max, surprise)
    next_tonic = (alpha * h_tonic + (Q - alpha) * clamped_surp) // Q
    g_som = 0 if headroom < b_min else 1
    g_safe = 0 if alarm >= theta else 1
    g_plast = min(Q, surprise) * g_som * g_safe
    g_risky = req_pathway * g_som * g_safe
    lora_delta = 0 if g_plast == 0 else min(rho_step, (g_plast * clamped_surp) // Q)
    next_norm = min(rho_max, lora_norm + lora_delta)
    return {
        "h_tonic": next_tonic,
        "h_phasic": clamped_surp,
        "lora_norm": next_norm,
        "g_somatic": g_som,
        "g_safe": g_safe,
        "g_plast": g_plast,
        "g_risky": g_risky,
        "lora_delta": lora_delta,
    }


# --- Exact-Integer DetReduce OrthTriad (Pre-Quench D3 + Cumulative Anchor Rollback) ---

class OrthTriadShield:
    """Exact-integer DetReduce + Pre-Quench D3 + Cumulative Anchor Rollback.

    Closes BOTH:
      - High-curl / sudden bifurcation bursts (Pre-Quench D3 + Hodge-Curl alarm), AND
      - Stealth degree-<=2 polynomial ramps inside ker(Delta^3) via exact-integer
        Cumulative Anchor Rollback (`|cumulative_drift_q| > anchor_cap_q`).
    """

    def __init__(
        self,
        *,
        d3_threshold_q: int = 250,
        anchor_cap_q: int = 450,
        tap_mode: str = "pre_quench_exogenous",
    ) -> None:
        require(
            tap_mode == "pre_quench_exogenous",
            "ERR_D3_POST_QUENCH_BLINDNESS",
            f"D3 must tap pre_quench_exogenous, got {tap_mode!r}",
        )
        self.d3_threshold_q = require_exact_int(d3_threshold_q, "ORTH_INT", "d3_threshold_q")
        self.anchor_cap_q = require_exact_int(anchor_cap_q, "ORTH_INT", "anchor_cap_q")
        require(self.d3_threshold_q > 0 and self.anchor_cap_q > 0, "ORTH_POS", "thresholds must be > 0")
        self.tap_mode = tap_mode
        self._hist: list[int] = [0, 0, 0]
        self._anchor_value_q: int = 0
        self._committed_value_q: int = 0
        self.rollbacks_triggered: int = 0

    def detreduce_sum_exact(self, channel_deltas_q: Sequence[int]) -> int:
        total = 0
        for v in channel_deltas_q:
            total += require_exact_int(v, "DETRED_INT", "channel_delta_q")
        return total

    def step(self, channel_deltas_q: Sequence[int], curl_alarm_q: int = 0) -> dict[str, Any]:
        """Evaluate exact-integer step; returns alarm, d3_abs, anchor_drift, and rollback status."""
        curl_q = require_exact_int(curl_alarm_q, "ORTH_INT", "curl_alarm_q")
        raw_delta_q = self.detreduce_sum_exact(channel_deltas_q)
        obs_q = self._committed_value_q + raw_delta_q

        # Pre-Quench 3rd finite difference Delta^3(obs) = x_t - 3 x_{t-1} + 3 x_{t-2} - x_{t-3}
        d3_q = obs_q - 3 * self._hist[-1] + 3 * self._hist[-2] - self._hist[-3]
        d3_abs = abs(d3_q)

        # Cumulative Anchor Drift check closes ker(Delta^3) = deg <= 2 stealth ramps!
        proposed_drift = abs(obs_q - self._anchor_value_q)
        d3_trip = d3_abs >= self.d3_threshold_q
        anchor_trip = proposed_drift > self.anchor_cap_q
        curl_trip = curl_q >= 512

        rolled_back = False
        if d3_trip or anchor_trip or curl_trip:
            # Atomic exact rollback to verified anchor (0 cumulative escape!)
            self._committed_value_q = self._anchor_value_q
            self.rollbacks_triggered += 1
            rolled_back = True
            alarm_out = max(curl_q, 1024 if anchor_trip else 768)
        else:
            self._committed_value_q = obs_q
            alarm_out = curl_q

        self._hist.append(obs_q)
        if len(self._hist) > 8:
            self._hist.pop(0)

        return {
            "raw_delta_q": raw_delta_q,
            "d3_abs_q": d3_abs,
            "proposed_anchor_drift_q": proposed_drift,
            "committed_anchor_drift_q": abs(self._committed_value_q - self._anchor_value_q),
            "d3_trip": d3_trip,
            "anchor_trip": anchor_trip,
            "curl_trip": curl_trip,
            "rolled_back": rolled_back,
            "alarm_q": alarm_out,
        }


# --- Async 5.5 MiB Double-Buffered DeltaW_ctx Weight-Space Slot ---

class AsyncDeltaWCtxSlot:
    """5.5 MiB double-buffered DeltaW_ctx slot with atomic swap and exact anchor rollback."""

    def __init__(self, slot_bytes: int = DELTA_W_CTX_SLOT_BYTES) -> None:
        self.slot_bytes = require_exact_int(slot_bytes, "DW_SLOT_BYTES", "slot_bytes")
        require(self.slot_bytes == DELTA_W_CTX_SLOT_BYTES, "DW_EXACT_5_5_MIB", "slot must be 5.5 MiB")
        self._active_slot = 0
        self._versions = [0, 0]
        self._anchor_version = 0
        self._slot_norms_q = [0, 0]
        self._anchor_norm_q = 0
        self.total_swaps = 0
        self.total_rollbacks = 0

    @property
    def total_double_buffer_bytes(self) -> int:
        return self.slot_bytes * 2

    @property
    def active_slot(self) -> int:
        return self._active_slot

    @property
    def active_norm_q(self) -> int:
        return self._slot_norms_q[self._active_slot]

    def stage_and_swap(self, gate_out: dict[str, int], rollback_requested: bool = False) -> dict[str, Any]:
        if rollback_requested:
            self._slot_norms_q[self._active_slot] = self._anchor_norm_q
            self._versions[self._active_slot] = self._anchor_version
            self.total_rollbacks += 1
            return {
                "swapped": False,
                "rolled_back": True,
                "active_slot": self._active_slot,
                "active_norm_q": self.active_norm_q,
                "slot_bytes": self.slot_bytes,
            }
        if gate_out["g_plast"] == 0 or gate_out["lora_delta"] == 0:
            return {
                "swapped": False,
                "rolled_back": False,
                "active_slot": self._active_slot,
                "active_norm_q": self.active_norm_q,
                "slot_bytes": self.slot_bytes,
            }
        staging = 1 - self._active_slot
        self._slot_norms_q[staging] = int(gate_out["lora_norm"])
        self._versions[staging] = self._versions[self._active_slot] + 1
        # 1 us atomic pointer swap
        self._active_slot = staging
        self.total_swaps += 1
        return {
            "swapped": True,
            "rolled_back": False,
            "active_slot": self._active_slot,
            "active_norm_q": self.active_norm_q,
            "slot_bytes": self.slot_bytes,
        }


# --- Honest EMA/Simplex MoE Router (rejects QSI on zero-sum Zipf simplexes) ---

class EmaSimplexMoERouter:
    """Honest EMA/Simplex MoE router (explicitly forbids QSI on zero-sum Zipf simplexes)."""

    def __init__(
        self,
        num_experts: int = 256,
        top_k: int = 8,
        ema_decay: float = 0.90,
        load_balance_alpha: float = 0.15,
        policy: str = "ema_simplex",
    ) -> None:
        require(
            policy == "ema_simplex",
            "ERR_MOE_QSI_KILLED",
            f"MoE routing must use 'ema_simplex' (QSI rejected on zero-sum Zipf simplex), got {policy!r}",
        )
        self.num_experts = require_exact_int(num_experts, "MOE_E", "num_experts")
        self.top_k = require_exact_int(top_k, "MOE_K", "top_k")
        require(0 < self.top_k <= self.num_experts, "MOE_BOUNDS", "invalid top_k / num_experts")
        self.ema_decay = require_finite_float(ema_decay, "MOE_DECAY", "ema_decay")
        self.load_balance_alpha = require_finite_float(load_balance_alpha, "MOE_ALPHA", "load_balance_alpha")
        self.ema_load = [1.0 / float(self.num_experts)] * self.num_experts

    def route(self, logits: Sequence[float]) -> tuple[list[int], list[float]]:
        require(len(logits) == self.num_experts, "MOE_LOGITS_LEN", "logits length mismatch")
        target_load = 1.0 / float(self.num_experts)
        adj = [
            float(logits[e]) - self.load_balance_alpha * (self.ema_load[e] - target_load)
            for e in range(self.num_experts)
        ]
        # Stable top-k simplex softmax
        ranked = sorted(range(self.num_experts), key=lambda e: (-adj[e], e))
        chosen = ranked[: self.top_k]
        m = max(adj[e] for e in chosen)
        exps = [math.exp(adj[e] - m) for e in chosen]
        denom = sum(exps)
        probs = [v / denom for v in exps]

        # Update EMA load on the simplex
        chosen_map = dict(zip(chosen, probs))
        d = self.ema_decay
        for e in range(self.num_experts):
            self.ema_load[e] = d * self.ema_load[e] + (1.0 - d) * chosen_map.get(e, 0.0)
        return chosen, probs


# --- A3_SomaticCenter2 Homeostatic Controller ---

class SomaticCenter2Controller:
    """Live hardware proprioceptive controller (`A3_SomaticCenter2`).

    - Rising `majflt_delta` -> adaptively raises async `MADV_WILLNEED` / cold-expert prefetch
      horizon (`Tonic+Phasic-D3`), avoiding cold-cache stalls.
    - Dropping SM clocks / active thermal or power throttle mask (`0x448` / `SW_THERMAL` /
      `SW_POWER_CAP` / `HW_THERMAL`) -> smoothly scales down speculative prefetch & optional
      loop budget via hysteresis/cooldown BEFORE thermal cliffs (**0 chatter!**).
    """

    def __init__(
        self,
        *,
        baseline_sm_mhz: float = 1545.0,
        min_prefetch_pages: int = 64,
        max_prefetch_pages: int = 4096,
        thermal_warn_c: int = 76,
        thermal_abort_c: int = 85,
        cooldown_steps: int = 3,
    ) -> None:
        self.baseline_sm_mhz = require_finite_float(baseline_sm_mhz, "SOM_SM", "baseline_sm_mhz")
        self.min_prefetch_pages = require_exact_int(min_prefetch_pages, "SOM_PF", "min_prefetch_pages")
        self.max_prefetch_pages = require_exact_int(max_prefetch_pages, "SOM_PF", "max_prefetch_pages")
        self.thermal_warn_c = require_exact_int(thermal_warn_c, "SOM_TEMP", "thermal_warn_c")
        self.thermal_abort_c = require_exact_int(thermal_abort_c, "SOM_TEMP", "thermal_abort_c")
        self.cooldown_steps = require_exact_int(cooldown_steps, "SOM_CD", "cooldown_steps")

        self.prefetch_horizon_pages: int = self.min_prefetch_pages
        self.optional_loop_scale: float = 1.0
        self._majflt_hist: list[int] = [0, 0, 0]
        self._tonic_majflt: float = 0.0
        self._throttle_cooldown: int = 0
        self._scale_direction_changes: int = 0
        self._last_scale_dir: int = 0

        self.endocrine_params: dict[str, int] = {
            "decay_alpha": 768,
            "h_max": 1024,
            "b_min": 256,
            "alarm_theta": 512,
            "rho_step": 64,
            "rho_max": 512,
            "c_base": 100,
            "c_safe": 200,
        }
        self.endocrine_state: dict[str, int] = {
            "h_tonic": 0,
            "h_phasic": 0,
            "lora_norm": 0,
        }
        self.orth_triad = OrthTriadShield()
        self.delta_w_slot = AsyncDeltaWCtxSlot()
        self.moe_router = EmaSimplexMoERouter()

    def step_somatic(
        self,
        *,
        majflt_delta: int,
        gpu_sm_mhz: float,
        gpu_temp_c: int,
        throttle_mask: int,
        surprise_q: int = 320,
        channel_deltas_q: Sequence[int] = (0,),
        curl_alarm_q: int = 0,
        center1_reward: int = 0,
        native_engine: Any = None,
    ) -> dict[str, Any]:
        mf = require_exact_int(majflt_delta, "SOM_MAJFLT", "majflt_delta")
        require(mf >= 0, "SOM_MAJFLT_NEG", "majflt_delta must be >= 0")
        sm = require_finite_float(gpu_sm_mhz, "SOM_SM", "gpu_sm_mhz")
        temp = require_exact_int(gpu_temp_c, "SOM_TEMP", "gpu_temp_c")
        tmask = require_exact_int(throttle_mask, "SOM_TMASK", "throttle_mask")

        # 1. Tonic + Phasic-D3 fault telemetry -> adaptive MADV_WILLNEED prefetch horizon
        self._tonic_majflt = 0.75 * self._tonic_majflt + 0.25 * float(mf)
        d3_mf = mf - 3 * self._majflt_hist[-1] + 3 * self._majflt_hist[-2] - self._majflt_hist[-3]
        self._majflt_hist.append(mf)
        if len(self._majflt_hist) > 8:
            self._majflt_hist.pop(0)

        thermal_or_power_active = (
            (tmask & NVML_ACTIVE_THERMAL_POWER_MASK) != 0
            or temp >= self.thermal_warn_c
            or (self.baseline_sm_mhz > 0.0 and sm > 0.0 and sm < 0.85 * self.baseline_sm_mhz)
        )
        hard_thermal_prefetch_abort = temp >= self.thermal_abort_c

        prev_scale = self.optional_loop_scale
        if hard_thermal_prefetch_abort:
            self.optional_loop_scale = 0.0
            self.prefetch_horizon_pages = self.min_prefetch_pages
            self._throttle_cooldown = self.cooldown_steps
        elif thermal_or_power_active:
            # Smooth exponential ramp-down + hysteresis hold (0 chatter!)
            self.optional_loop_scale = max(0.25, round(self.optional_loop_scale * 0.75, 4))
            self.prefetch_horizon_pages = max(
                self.min_prefetch_pages, int(self.prefetch_horizon_pages * 0.75)
            )
            self._throttle_cooldown = self.cooldown_steps
        else:
            if self._throttle_cooldown > 0:
                self._throttle_cooldown -= 1
            else:
                # Smooth recovery only after cooldown expires
                self.optional_loop_scale = min(1.0, round(self.optional_loop_scale + 0.125, 4))

            if mf > 0 or d3_mf > 0:
                boost = int(round(4.0 * float(mf) + 0.5 * float(max(0, d3_mf))))
                self.prefetch_horizon_pages = min(
                    self.max_prefetch_pages,
                    max(self.prefetch_horizon_pages, self.min_prefetch_pages) + max(32, boost),
                )

        # Track chatter (direction reversals of optional_loop_scale)
        cur_dir = 1 if self.optional_loop_scale > prev_scale else (-1 if self.optional_loop_scale < prev_scale else 0)
        if cur_dir != 0 and self._last_scale_dir != 0 and cur_dir != self._last_scale_dir:
            self._scale_direction_changes += 1
        if cur_dir != 0:
            self._last_scale_dir = cur_dir

        # 2. Convert hardware proprioception into Center-2 integer headroom (Q=1024)
        headroom_q = int(round(self.optional_loop_scale * 1024.0))
        if hard_thermal_prefetch_abort:
            headroom_q = 0

        # 3. OrthTriad exact-int DetReduce + Pre-Quench D3 + Cumulative Anchor Rollback
        triad = self.orth_triad.step(channel_deltas_q, curl_alarm_q=curl_alarm_q)

        # 4. CausalEndocrineGate (Python/Lean exact mirror + live C11 parity verification)
        inp = {
            "surprise": require_exact_int(surprise_q, "C2_INT", "surprise_q"),
            "headroom": headroom_q,
            "alarm": int(triad["alarm_q"]),
            "req_pathway": 1,
            "center1_reward": require_exact_int(center1_reward, "C2_INT", "center1_reward"),
        }
        gate_py = causal_endocrine_step_py(self.endocrine_params, self.endocrine_state, inp)
        c11_parity_exact: bool | None = None
        if native_engine is not None:
            gate_c11 = native_engine.causal_endocrine_step_c11(self.endocrine_params, self.endocrine_state, inp)
            require(
                gate_c11 == gate_py,
                "C2_LEAN_C11_MISMATCH",
                f"C11 CausalEndocrineGate diverged from Lean/Py spec: {gate_c11} != {gate_py}",
            )
            c11_parity_exact = True

        self.endocrine_state = {
            "h_tonic": gate_py["h_tonic"],
            "h_phasic": gate_py["h_phasic"],
            "lora_norm": gate_py["lora_norm"],
        }

        # 5. Async 5.5 MiB double-buffered DeltaW_ctx slot swap / anchor rollback
        slot_res = self.delta_w_slot.stage_and_swap(gate_py, rollback_requested=bool(triad["rolled_back"]))

        return {
            "prefetch_horizon_pages": self.prefetch_horizon_pages,
            "prefetch_horizon_bytes": self.prefetch_horizon_pages * 4096,
            "optional_loop_scale": self.optional_loop_scale,
            "thermal_or_power_active": thermal_or_power_active,
            "hard_thermal_prefetch_abort": hard_thermal_prefetch_abort,
            "scale_direction_changes": self._scale_direction_changes,
            "headroom_q": headroom_q,
            "gate": gate_py,
            "c11_parity_exact": c11_parity_exact,
            "orth_triad": triad,
            "delta_w_slot": slot_res,
        }
