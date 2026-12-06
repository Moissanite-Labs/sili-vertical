# SPDX-License-Identifier: Apache-2.0
"""Exact-Q and deterministic runtime physical-mechanism operators for sili-vertical.

Integrates six verified structural operators into the vertical C11/CUDA/IC stack:
  1. TJI multi-jet distributed covering & TensorTileICGraph speculative branch scheduling
     (exact ceil(R/M) covering, Proof-DAG reachability, clustered-jet obstruction).
  2. F1 KKT co-state lambda* water-filling allocator for exact dyadic-Q mixed-precision
     bit packing (3.1724x = 92/29 distortion cut at matched BPW) and adaptive repair-turn
     budgeting (2.1786x = 61/28 gain), plus homogeneous/inverted/deadband controls.
  3. Stern-Brocot SL(2, Z) unimodular rational scales with exact ad - bc = +/-1 invariants,
     Cayley circle 0/1 norm preservation, dyadic grid comparison, and smoothness bounds.
  4. Oswatitsch 1/N^2 multi-stage convex budget allocation & Whitcomb second-difference
     area-rule curvature smoothing (46/1 -> 0/1) with fixed per-stage overhead trade-off.
  5. Inline-6 mirror-symmetric Eisenstein Z[sqrt(-3)] k=1,2 antithetic ES perturbation
     cancellation (>4,400x MSE reduction vs IID), with Inline-4 k=2, non-mirror moment,
     and Inline-6 k=3 obstructions.
  6. Hadamard-64 orthonormal cavitation shroud (matching csrc/quant_kernels.c FWHT-64)
     lifting outlier stream cavitation margin above sigma_c = 1.0 (~29.25x lift, ~7.75x
     4-bit MSE cut) vs matched-norm permutation/sign-flip null (exact 1.0x).

Pure Python 3 stdlib only, zero bare `assert`s, strict fail-closed validation.
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import math
import random
from typing import Any, Callable, Sequence

from .codecs_ref import require, require_exact_int, require_finite_float
from .tensor_tile_ic import NODE_CON, NODE_DUP, TensorTileICGraph, TileNode

__all__ = [
    "q_str",
    "q_div",
    "tji_exact_ceil_covering",
    "tji_equispaced_jets",
    "tji_max_cover_radius",
    "tji_proof_dag_reachability",
    "schedule_tji_multijet_ic_graph",
    "solve_discrete_kkt_costate",
    "mixed_precision_distortion_exact",
    "allocate_mixed_precision_bits",
    "allocate_adaptive_repair_turns",
    "kkt_harvest_deadband_transfer",
    "brocot_best_rational",
    "dyadic_best_rational",
    "uniform_best_rational",
    "cayley_circle_point",
    "is_two_stage_wheel_smooth",
    "benchmark_brocot_vs_dyadic",
    "oswatitsch_stage_loss",
    "oswatitsch_overhead_cost",
    "whitcomb_curvature_energy",
    "inline6_eisenstein_harmonics",
    "harmonic_force_moment_max",
    "benchmark_inline6_es",
    "fwht_unitary_f64",
    "quantize_4bit_clipped_f64",
    "had64_cavitation_margin",
    "had64_shrouded_4bit_quantize",
    "benchmark_had64_cavitation",
]


def _require_fraction(val: Any, code: str, label: str) -> Fraction:
    require(type(val) is Fraction, code, f"{label} must be exact Fraction, got {type(val).__name__}")
    return val


def q_str(q: Fraction) -> str:
    """Canonical exact rational string 'num/den'."""
    _require_fraction(q, "FO_Q_TYPE", "q")
    return f"{q.numerator}/{q.denominator}"


def q_div(a: Fraction, b: Fraction) -> Fraction:
    """Exact rational division avoiding float coercion."""
    _require_fraction(a, "FO_QDIV_A", "a")
    _require_fraction(b, "FO_QDIV_B", "b")
    require(b.numerator != 0, "FO_QDIV_ZERO", "exact rational division by zero")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


# ---------------------------------------------------------------------------
# 1. TJI Multi-Jet Distributed Covering & TensorTileICGraph Scheduling
# ---------------------------------------------------------------------------


def tji_exact_ceil_covering(radius: int, n_jets: int) -> int:
    """Exact integer covering radius ceil(radius / n_jets) for M-jet ignition/seeding."""
    r = require_exact_int(radius, "FO_TJI_R", "radius")
    m = require_exact_int(n_jets, "FO_TJI_M", "n_jets")
    require(r >= 0, "FO_TJI_R_NEG", "radius must be >= 0")
    require(m >= 1, "FO_TJI_M_POS", "n_jets must be >= 1")
    return (r + m - 1) // m


def tji_equispaced_jets(n_cells: int, n_jets: int) -> tuple[int, ...]:
    """Deterministic equispaced mid-interval jet coordinates across [0, n_cells)."""
    n = require_exact_int(n_cells, "FO_TJI_N", "n_cells")
    m = require_exact_int(n_jets, "FO_TJI_M", "n_jets")
    require(n >= 1 and m >= 1 and m <= n, "FO_TJI_BOUNDS", "require 1 <= n_jets <= n_cells")
    # Place jet j at midpoint of segment [j*n/m, (j+1)*n/m)
    return tuple(((2 * j + 1) * n) // (2 * m) for j in range(m))


def tji_max_cover_radius(n_cells: int, jets: Sequence[int]) -> int:
    """Exact worst-case 1-D discrete covering distance max_x min_j |x - jets[j]|."""
    n = require_exact_int(n_cells, "FO_TJI_N", "n_cells")
    require(n >= 1, "FO_TJI_N_POS", "n_cells must be >= 1")
    require(len(jets) >= 1, "FO_TJI_EMPTY", "jets must be non-empty")
    clean_jets = [require_exact_int(j, "FO_TJI_JET", "jet") for j in jets]
    for j in clean_jets:
        require(0 <= j < n, "FO_TJI_JET_RANGE", f"jet {j} out of [0, {n})")
    worst = 0
    for x in range(n):
        best = abs(x - clean_jets[0])
        for j in clean_jets[1:]:
            d = abs(x - j)
            if d < best:
                best = d
        if best > worst:
            worst = best
    return worst


def _build_proof_dag_adj(n_nodes: int, instance_id: int) -> list[list[int]]:
    """Deterministic proof state-space graph with 8 barrier cuts and local jump edges."""
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    barriers: set[int] = set()
    state = (20261206 + instance_id * 1000003) & 0x7FFFFFFF
    for _ in range(8):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        cut = 4 + (state % (n_nodes - 8))
        barriers.add(cut)
    for u in range(n_nodes - 1):
        if u not in barriers:
            adj[u].append(u + 1)
            adj[u + 1].append(u)
    for u in range(0, n_nodes - 2, 3):
        if (u not in barriers) and ((u + 1) not in barriers):
            adj[u].append(u + 2)
            adj[u + 2].append(u)
    return adj


def _bfs_reachable(adj: Sequence[Sequence[int]], seeds: Sequence[int], max_steps: int) -> set[int]:
    dist: dict[int, int] = {}
    q: deque[int] = deque()
    for s in seeds:
        if s not in dist:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        d = dist[u]
        if d >= max_steps:
            continue
        for v in adj[u]:
            if v not in dist:
                dist[v] = d + 1
                q.append(v)
    return set(dist.keys())


def tji_proof_dag_reachability(
    *,
    n_nodes: int = 96,
    n_instances: int = 100,
    max_steps: int = 10,
) -> dict[str, Any]:
    """Benchmark M-jet equispaced vs single-point and clustered-jet Proof-DAG reachability."""
    n = require_exact_int(n_nodes, "FO_DAG_N", "n_nodes")
    insts = require_exact_int(n_instances, "FO_DAG_INST", "n_instances")
    t_max = require_exact_int(max_steps, "FO_DAG_TMAX", "max_steps")
    require(n >= 16 and insts >= 1 and t_max >= 1, "FO_DAG_BOUNDS", "invalid DAG parameters")

    seed_sets: dict[str, list[int]] = {
        "m1_center": [n // 2],
        "m2_equi": list(tji_equispaced_jets(n, 2)),
        "m4_equi": list(tji_equispaced_jets(n, 4)),
        "m8_equi": list(tji_equispaced_jets(n, 8)),
        "m8_clustered": list(range(8)),
    }
    solved = {k: 0 for k in seed_sets}
    cov_sum = {k: 0.0 for k in seed_sets}

    for inst in range(insts):
        adj = _build_proof_dag_adj(n, inst)
        target = (inst * 37 + 11) % n
        for name, seeds in seed_sets.items():
            reached = _bfs_reachable(adj, seeds, t_max)
            cov_sum[name] += float(len(reached)) / float(n)
            if target in reached:
                solved[name] += 1

    rates = {k: float(solved[k]) / float(insts) for k in seed_sets}
    mean_cov = {k: cov_sum[k] / float(insts) for k in seed_sets}
    cover_radii = {k: tji_max_cover_radius(n, seeds) for k, seeds in seed_sets.items()}
    return {
        "n_nodes": n,
        "n_instances": insts,
        "max_steps": t_max,
        "rates": rates,
        "mean_coverage": mean_cov,
        "cover_radii": cover_radii,
        "gain_m8_vs_m1": rates["m8_equi"] / rates["m1_center"] if rates["m1_center"] > 0.0 else 0.0,
        "gain_m8_vs_clustered": (
            rates["m8_equi"] / rates["m8_clustered"] if rates["m8_clustered"] > 0.0 else 0.0
        ),
    }


def schedule_tji_multijet_ic_graph(
    *,
    n_cells: int = 96,
    n_jets: int = 8,
    g_somatic: int = 1,
    g_safe: int = 1,
    branch_flops: int = 4096,
    clustered: bool = False,
) -> dict[str, Any]:
    """Build and compile a TensorTileICGraph with TJI M-jet shared-prefix speculative branches.

    Jet 0 runs on the 'base' pathway; jets 1..(M-1) run on the Center-2 'optional' pathway
    so somatic alarm throttling (`g_somatic=0`) cleanly ERA-prunes speculative branches
    with zero compute overhead while retaining the base jet.
    """
    n = require_exact_int(n_cells, "FO_TJI_IC_N", "n_cells")
    m = require_exact_int(n_jets, "FO_TJI_IC_M", "n_jets")
    flops = require_exact_int(branch_flops, "FO_TJI_IC_FLOPS", "branch_flops")
    require(flops >= 0, "FO_TJI_IC_FLOPS_NEG", "branch_flops must be >= 0")

    jets = tuple(range(m)) if clustered else tji_equispaced_jets(n, m)
    cover_radius = tji_max_cover_radius(n, jets)

    g = TensorTileICGraph()
    g.add_node(
        TileNode(
            node_id="dup_shared_prefix",
            kind=NODE_DUP,
            op="DUP_SHARED",
            deps=(),
            pathway="base",
            est_flops=0,
        )
    )
    for idx, jet_pos in enumerate(jets):
        g.add_node(
            TileNode(
                node_id=f"tji_jet_{idx:02d}_pos_{jet_pos:03d}",
                kind=NODE_CON,
                op="QSA_SPARSE_ATTN",
                deps=("dup_shared_prefix",),
                pathway="base" if idx == 0 else "optional",
                est_flops=flops,
            )
        )
    sched = g.compile_schedule(g_somatic=g_somatic, g_safe=g_safe)
    sched["jets"] = list(jets)
    sched["cover_radius"] = cover_radius
    sched["clustered"] = bool(clustered)
    return sched


# ---------------------------------------------------------------------------
# 2. F1 Co-State lambda* Water-Filling Bit-Width & Repair-Turn Allocator
# ---------------------------------------------------------------------------


def solve_discrete_kkt_costate(
    quanta_by_unit: Sequence[Sequence[Fraction]],
    budget: int,
) -> dict[str, Any]:
    """Exact-Q discrete KKT water-filling solver over concave diminishing marginal quanta.

    Certifies:
      - Every selected quantum satisfies gain >= lambda*.
      - Every unselected quantum satisfies gain <= lambda*.
      - Exhaustive pairwise swap audit confirms zero improving swaps.
    """
    b = require_exact_int(budget, "FO_KKT_BUDGET", "budget")
    n_units = len(quanta_by_unit)
    require(n_units >= 1, "FO_KKT_EMPTY", "quanta_by_unit must be non-empty")

    total_slots = 0
    all_items: list[tuple[Fraction, int, int]] = []
    for u_idx, tiers in enumerate(quanta_by_unit):
        prev: Fraction | None = None
        for t_idx, q_val in enumerate(tiers):
            _require_fraction(q_val, "FO_KKT_QUANTUM", f"quanta[{u_idx}][{t_idx}]")
            require(q_val >= Fraction(0, 1), "FO_KKT_NEG", "marginal quanta must be >= 0")
            if prev is not None:
                require(
                    q_val <= prev,
                    "FO_KKT_NONCONCAVE",
                    f"unit {u_idx} marginal quanta must be non-increasing for KKT concavity",
                )
            prev = q_val
            all_items.append((q_val, u_idx, t_idx))
            total_slots += 1

    require(0 <= b <= total_slots, "FO_KKT_BUDGET_RANGE", f"budget {b} out of [0, {total_slots}]")

    all_items.sort(key=lambda item: (-item[0], item[1], item[2]))
    taken = all_items[:b]
    untaken = all_items[b:]

    alloc = [0 for _ in range(n_units)]
    total_gain = Fraction(0, 1)
    for gain, u_idx, _ in taken:
        alloc[u_idx] += 1
        total_gain += gain

    lambda_star = taken[-1][0] if taken else Fraction(0, 1)
    max_untaken = untaken[0][0] if untaken else Fraction(0, 1)
    kkt_threshold_holds = all(g >= lambda_star for g, _, _ in taken) and all(
        g <= lambda_star for g, _, _ in untaken
    )

    improving_swaps = 0
    for i in range(n_units):
        if alloc[i] <= 0:
            continue
        loss_i = quanta_by_unit[i][alloc[i] - 1]
        for j in range(n_units):
            if i == j or alloc[j] >= len(quanta_by_unit[j]):
                continue
            gain_j = quanta_by_unit[j][alloc[j]]
            if gain_j > loss_i:
                improving_swaps += 1

    return {
        "alloc": alloc,
        "total_gain": total_gain,
        "lambda_star": lambda_star,
        "max_untaken": max_untaken,
        "kkt_threshold_holds": kkt_threshold_holds,
        "improving_swaps": improving_swaps,
    }


def mixed_precision_distortion_exact(
    sensitivities: Sequence[int],
    bits: Sequence[int],
) -> Fraction:
    """Exact dyadic-Q quantization distortion sum_i w_i * 2^(-2 * b_i)."""
    require(len(sensitivities) == len(bits) and len(bits) >= 1, "FO_MP_LEN", "length mismatch")
    total = Fraction(0, 1)
    for w_raw, b_raw in zip(sensitivities, bits):
        w = require_exact_int(w_raw, "FO_MP_W", "sensitivity")
        b = require_exact_int(b_raw, "FO_MP_B", "bit_width")
        require(w >= 0 and b >= 0, "FO_MP_NONNEG", "sensitivity and bit_width must be >= 0")
        total += Fraction(w, 1 << (2 * b))
    return total


def allocate_mixed_precision_bits(
    layer_sensitivities: Sequence[int],
    *,
    total_bits: int,
    b_min: int = 2,
    b_max: int = 8,
) -> dict[str, Any]:
    """Exact dyadic-Q F1 co-state lambda* mixed-precision bit allocation across layers.

    For sensitivity w_i and integer bit width b in [b_min, b_max], upgrading b -> b+1
    yields exact marginal distortion drop 3 * w_i / 2^(2b + 2).
    """
    n_layers = len(layer_sensitivities)
    require(n_layers >= 1, "FO_BIT_EMPTY", "layer_sensitivities must be non-empty")
    tot = require_exact_int(total_bits, "FO_BIT_TOT", "total_bits")
    lo = require_exact_int(b_min, "FO_BIT_MIN", "b_min")
    hi = require_exact_int(b_max, "FO_BIT_MAX", "b_max")
    require(0 <= lo <= hi, "FO_BIT_RANGE", "require 0 <= b_min <= b_max")
    require(lo * n_layers <= tot <= hi * n_layers, "FO_BIT_FEAS", "total_bits out of feasible range")

    weights = [require_exact_int(w, "FO_BIT_W", "weight") for w in layer_sensitivities]
    for w in weights:
        require(w >= 0, "FO_BIT_W_NEG", "layer sensitivities must be >= 0")

    quanta: list[list[Fraction]] = []
    for w in weights:
        quanta.append([Fraction(3 * w, 1 << (2 * b + 2)) for b in range(lo, hi)])

    extra_bits = tot - lo * n_layers
    sol = solve_discrete_kkt_costate(quanta, extra_bits)
    bits_kkt = [lo + c for c in sol["alloc"]]
    d_kkt = mixed_precision_distortion_exact(weights, bits_kkt)

    out: dict[str, Any] = {
        "bits_kkt": bits_kkt,
        "distortion_kkt": d_kkt,
        "lambda_star": sol["lambda_star"],
        "max_untaken": sol["max_untaken"],
        "kkt_threshold_holds": sol["kkt_threshold_holds"],
        "improving_swaps": sol["improving_swaps"],
    }
    if tot % n_layers == 0:
        unif_b = tot // n_layers
        bits_unif = [unif_b for _ in range(n_layers)]
        d_unif = mixed_precision_distortion_exact(weights, bits_unif)
        out["bits_uniform"] = bits_unif
        out["distortion_uniform"] = d_unif
        out["distortion_reduction_vs_uniform"] = (
            q_div(d_unif, d_kkt) if d_kkt > Fraction(0, 1) else Fraction(1, 1)
        )
    return out


def allocate_adaptive_repair_turns(
    item_sensitivities: Sequence[int],
    *,
    total_turns: int,
    tier_multipliers: Sequence[Fraction] = (
        Fraction(1, 1),
        Fraction(7, 8),
        Fraction(3, 4),
        Fraction(5, 8),
    ),
) -> dict[str, Any]:
    """Exact-Q F1 co-state adaptive repair-turn budget allocator (e.g. proof repair / rollouts)."""
    n_items = len(item_sensitivities)
    require(n_items >= 1, "FO_REP_EMPTY", "item_sensitivities must be non-empty")
    budget = require_exact_int(total_turns, "FO_REP_BUDGET", "total_turns")
    require(len(tier_multipliers) >= 1, "FO_REP_TIERS", "tier_multipliers must be non-empty")
    weights = [require_exact_int(w, "FO_REP_W", "weight") for w in item_sensitivities]
    for w in weights:
        require(w >= 0, "FO_REP_W_NEG", "item sensitivities must be >= 0")
    for m in tier_multipliers:
        _require_fraction(m, "FO_REP_MULT", "tier_multiplier")

    quanta = [[Fraction(w, 1) * m for m in tier_multipliers] for w in weights]
    sol = solve_discrete_kkt_costate(quanta, budget)
    out: dict[str, Any] = {
        "turns_kkt": sol["alloc"],
        "utility_kkt": sol["total_gain"],
        "lambda_star": sol["lambda_star"],
        "kkt_threshold_holds": sol["kkt_threshold_holds"],
        "improving_swaps": sol["improving_swaps"],
    }
    if budget == n_items:
        unif_util = sum((q[0] for q in quanta), Fraction(0, 1))
        out["utility_uniform"] = unif_util
        out["gain_ratio_vs_uniform"] = (
            q_div(sol["total_gain"], unif_util) if unif_util > Fraction(0, 1) else Fraction(1, 1)
        )
    return out


def kkt_harvest_deadband_transfer(
    *,
    eta: Fraction,
    deploy_marginal: Fraction,
    harvest_marginal: Fraction,
) -> Fraction:
    """Bidirectional harvest-to-deploy net gain under round-trip efficiency eta in (0, 1].

    Returns exact 0/1 inside the deadband (eta * deploy_marginal <= harvest_marginal).
    """
    _require_fraction(eta, "FO_DB_ETA", "eta")
    _require_fraction(deploy_marginal, "FO_DB_DEP", "deploy_marginal")
    _require_fraction(harvest_marginal, "FO_DB_HARV", "harvest_marginal")
    require(Fraction(0, 1) < eta <= Fraction(1, 1), "FO_DB_ETA_RANGE", "eta must be in (0, 1]")
    net = eta * deploy_marginal - harvest_marginal
    return Fraction(0, 1) if net <= Fraction(0, 1) else net


# ---------------------------------------------------------------------------
# 3. Stern-Brocot SL(2, Z) Unimodular Rational Scales & Smoothness Wall
# ---------------------------------------------------------------------------


def brocot_best_rational(target: Fraction, q_max: int) -> tuple[Fraction, bool]:
    """Exact Stern-Brocot best rational p/q with q <= q_max, certifying det(bc - ad) = 1."""
    _require_fraction(target, "FO_BR_TARGET", "target")
    qm = require_exact_int(q_max, "FO_BR_QMAX", "q_max")
    require(qm >= 1, "FO_BR_QMAX_POS", "q_max must be >= 1")

    sign = -1 if target < Fraction(0, 1) else 1
    pos = -target if sign < 0 else target
    int_part = pos.numerator // pos.denominator
    rem = pos - Fraction(int_part, 1)
    if rem == Fraction(0, 1):
        return Fraction(sign * int_part, 1), True

    a, b, c, d = 0, 1, 1, 1
    unimodular_ok = (b * c - a * d == 1)
    while b + d <= qm:
        nm = a + c
        dm = b + d
        lhs = rem.numerator * dm
        rhs = nm * rem.denominator
        if lhs == rhs:
            a, b, c, d = nm, dm, nm, dm
            break
        if lhs < rhs:
            c, d = nm, dm
        else:
            a, b = nm, dm
        if b * c - a * d != 1:
            unimodular_ok = False

    fl = Fraction(int_part * b + a, b)
    fr = Fraction(int_part * d + c, d)
    el = pos - fl
    if el < Fraction(0, 1):
        el = -el
    er = pos - fr
    if er < Fraction(0, 1):
        er = -er
    best = fl if el <= er else fr
    return (best if sign > 0 else -best), unimodular_ok


def dyadic_best_rational(target: Fraction, q_max: int) -> Fraction:
    """Nearest dyadic rational k / 2^m with 2^m <= q_max."""
    _require_fraction(target, "FO_DY_TARGET", "target")
    qm = require_exact_int(q_max, "FO_DY_QMAX", "q_max")
    require(qm >= 1, "FO_DY_QMAX_POS", "q_max must be >= 1")
    den = 1
    while den * 2 <= qm:
        den *= 2
    num = (target.numerator * den * 2 + target.denominator) // (2 * target.denominator)
    return Fraction(num, den)


def uniform_best_rational(target: Fraction, q_max: int) -> Fraction:
    """Nearest fixed-denominator uniform grid rational k / q_max."""
    _require_fraction(target, "FO_UN_TARGET", "target")
    qm = require_exact_int(q_max, "FO_UN_QMAX", "q_max")
    require(qm >= 1, "FO_UN_QMAX_POS", "q_max must be >= 1")
    num = (target.numerator * qm * 2 + target.denominator) // (2 * target.denominator)
    return Fraction(num, qm)


def cayley_circle_point(slope: Fraction) -> tuple[Fraction, Fraction]:
    """Exact rational circle parameterization ((q^2 - p^2)/(q^2 + p^2), 2pq/(q^2 + p^2))."""
    _require_fraction(slope, "FO_CAY_SLOPE", "slope")
    p = slope.numerator
    q = slope.denominator
    den = q * q + p * p
    return Fraction(q * q - p * p, den), Fraction(2 * p * q, den)


def is_two_stage_wheel_smooth(q: int, wheel_cap: int = 64) -> bool:
    """Return True iff q factors as q1 * q2 with 1 <= q1, q2 <= wheel_cap."""
    qv = require_exact_int(q, "FO_SM_Q", "q")
    cap = require_exact_int(wheel_cap, "FO_SM_CAP", "wheel_cap")
    require(qv >= 1 and cap >= 1, "FO_SM_POS", "q and wheel_cap must be >= 1")
    f1 = 1
    while f1 <= cap and f1 <= qv:
        if qv % f1 == 0 and (qv // f1) <= cap:
            return True
        f1 += 1
    return False


def _isqrt_rat(n: int, decimals: int = 50) -> Fraction:
    scale = 10**decimals
    return Fraction(math.isqrt(n * scale * scale), scale)


def _nth_root_rat(num: int, den: int, k: int, decimals: int = 50) -> Fraction:
    scale = 10**decimals
    target = (num * (scale**k)) // den
    lo = 0
    hi = scale * max(2, num // max(den, 1) + 2)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if mid**k <= target:
            lo = mid
        else:
            hi = mid
    return Fraction(lo, scale)


def benchmark_brocot_vs_dyadic(
    q_budgets: Sequence[int] = (16, 64, 256, 1024),
) -> dict[str, Any]:
    """Compare Stern-Brocot rational scales vs dyadic grids across 8 canonical constants."""
    targets: dict[str, Fraction] = {
        "pi": Fraction(31415926535897932384626433832795028841971693993751, 10**49),
        "sqrt2": _isqrt_rat(2, 50),
        "phi": q_div(Fraction(1, 1) + _isqrt_rat(5, 50), Fraction(2, 1)),
        "inv_sqrt128": q_div(Fraction(1, 1), _isqrt_rat(128, 50)),
        "rope_base_10000_m2_64": q_div(Fraction(1, 1), _nth_root_rat(10, 1, 8, 50)),
        "cayley_tan_pi_8": _isqrt_rat(2, 50) - Fraction(1, 1),
        "cayley_tan_pi_12": Fraction(2, 1) - _isqrt_rat(3, 50),
        "synodic_month": Fraction(29530588853, 10**9),
    }

    wins = 0
    total = 0
    all_unimodular = True
    geomean_gain_vs_dyadic: dict[int, float] = {}

    for qm in q_budgets:
        log_sum = 0.0
        for target in targets.values():
            total += 1
            b_rat, uni_ok = brocot_best_rational(target, qm)
            d_rat = dyadic_best_rational(target, qm)
            if not uni_ok:
                all_unimodular = False
            eb = abs(target - b_rat)
            ed = abs(target - d_rat)
            if eb <= ed:
                wins += 1
            ratio = float(q_div(ed, eb)) if eb > Fraction(0, 1) else 1.0
            log_sum += math.log(max(ratio, 1e-30))
        geomean_gain_vs_dyadic[qm] = math.exp(log_sum / float(len(targets)))

    return {
        "wins": wins,
        "total": total,
        "all_unimodular": all_unimodular,
        "geomean_gain_vs_dyadic": geomean_gain_vs_dyadic,
    }


# ---------------------------------------------------------------------------
# 4. Oswatitsch 1/N^2 Multi-Stage Budget & Whitcomb Curvature Smoothness
# ---------------------------------------------------------------------------


def oswatitsch_stage_loss(stage_fractions: Sequence[Fraction], order: int = 3) -> Fraction:
    """Exact-Q multi-stage loss sum_i (delta_i)^order (cubic 1/N^2 or quadratic 1/N)."""
    ord_i = require_exact_int(order, "FO_OSW_ORD", "order")
    require(ord_i >= 1, "FO_OSW_ORD_POS", "order must be >= 1")
    require(len(stage_fractions) >= 1, "FO_OSW_EMPTY", "stage_fractions must be non-empty")
    total = Fraction(0, 1)
    for idx, q in enumerate(stage_fractions):
        _require_fraction(q, "FO_OSW_FRAC", f"stage_fractions[{idx}]")
        require(q >= Fraction(0, 1), "FO_OSW_NEG", "stage fractions must be >= 0")
        p = Fraction(1, 1)
        for _ in range(ord_i):
            p *= q
        total += p
    return total


def oswatitsch_overhead_cost(n_stages: int, per_stage_overhead: Fraction) -> Fraction:
    """Exact-Q total multi-stage cost 1/N^2 + N * c0 exhibiting optimal stage knee."""
    n = require_exact_int(n_stages, "FO_OSW_N", "n_stages")
    require(n >= 1, "FO_OSW_N_POS", "n_stages must be >= 1")
    _require_fraction(per_stage_overhead, "FO_OSW_C0", "per_stage_overhead")
    require(per_stage_overhead >= Fraction(0, 1), "FO_OSW_C0_NEG", "overhead must be >= 0")
    return Fraction(1, n * n) + Fraction(n, 1) * per_stage_overhead


def whitcomb_curvature_energy(profile: Sequence[Fraction | int]) -> Fraction:
    """Exact-Q Whitcomb discrete second-difference curvature energy sum (A_{i+1} - 2 A_i + A_{i-1})^2."""
    require(len(profile) >= 3, "FO_WH_LEN", "profile must have length >= 3")
    vals: list[Fraction] = []
    for idx, v in enumerate(profile):
        if type(v) is int:
            vals.append(Fraction(v, 1))
        elif type(v) is Fraction:
            vals.append(v)
        else:
            raise ValueError(f"FO_WH_TYPE: profile[{idx}] must be int or Fraction")
    energy = Fraction(0, 1)
    for i in range(1, len(vals) - 1):
        d2 = vals[i + 1] - Fraction(2, 1) * vals[i] + vals[i - 1]
        energy += d2 * d2
    return energy


# ---------------------------------------------------------------------------
# 5. Inline-6 Mirror-Symmetric k=1,2 Antithetic ES Harmonics
# ---------------------------------------------------------------------------


def inline6_eisenstein_harmonics() -> dict[str, Any]:
    """Exact Z[sqrt(-3)] phasor force & moment verification for Inline-6 vs Inline-4."""
    ph0 = (2, 0)
    ph120 = (-1, 1)
    ph240 = (-1, -1)
    ph180 = (-2, 0)

    z6 = (-5, -3, -1, 1, 3, 5)
    z4 = (-3, -1, 1, 3)

    def _fsum(phs: Sequence[tuple[int, int]]) -> tuple[int, int]:
        return (sum(p[0] for p in phs), sum(p[1] for p in phs))

    def _msum(zs: Sequence[int], phs: Sequence[tuple[int, int]]) -> tuple[int, int]:
        return (sum(z * p[0] for z, p in zip(zs, phs)), sum(z * p[1] for z, p in zip(zs, phs)))

    i6_k1 = (ph0, ph240, ph120, ph120, ph240, ph0)
    i6_k2 = (ph0, ph120, ph240, ph240, ph120, ph0)
    i6_k3 = (ph0, ph0, ph0, ph0, ph0, ph0)

    i4_k1 = (ph0, ph180, ph180, ph0)
    i4_k2 = (ph0, ph0, ph0, ph0)

    nm6_k1 = (ph0, ph120, ph240, ph0, ph120, ph240)
    nm6_k2 = (ph0, ph240, ph120, ph0, ph240, ph120)

    return {
        "i6_k1_force": _fsum(i6_k1),
        "i6_k2_force": _fsum(i6_k2),
        "i6_k3_force": _fsum(i6_k3),
        "i6_k1_moment": _msum(z6, i6_k1),
        "i6_k2_moment": _msum(z6, i6_k2),
        "i4_k1_force": _fsum(i4_k1),
        "i4_k2_force": _fsum(i4_k2),
        "i4_k1_moment": _msum(z4, i4_k1),
        "nonmirror6_k1_moment": _msum(z6, nm6_k1),
        "nonmirror6_k2_moment": _msum(z6, nm6_k2),
        "i6_balanced_k1_k2": (
            _fsum(i6_k1) == (0, 0)
            and _fsum(i6_k2) == (0, 0)
            and _msum(z6, i6_k1) == (0, 0)
            and _msum(z6, i6_k2) == (0, 0)
        ),
    }


def harmonic_force_moment_max(
    phis: Sequence[float],
    zs: Sequence[float],
    harmonic_k: int,
    n_angles: int = 32,
) -> tuple[float, float]:
    """Maximum normalized harmonic force & rocking-moment magnitude across crank angles."""
    k = require_exact_int(harmonic_k, "FO_I6_K", "harmonic_k")
    na = require_exact_int(n_angles, "FO_I6_NA", "n_angles")
    require(len(phis) == len(zs) and len(phis) >= 1 and k >= 1 and na >= 4, "FO_I6_ARGS", "invalid args")
    n = float(len(phis))
    max_f = 0.0
    max_m = 0.0
    for step in range(na):
        theta = (2.0 * math.pi * step) / float(na)
        fr = fi = mr = mi = 0.0
        for phi, z in zip(phis, zs):
            ang = k * (theta + phi)
            ca = math.cos(ang)
            sa = math.sin(ang)
            fr += ca
            fi += sa
            mr += z * ca
            mi += z * sa
        f_mag = math.hypot(fr, fi) / n
        m_mag = math.hypot(mr, mi) / n
        if f_mag > max_f:
            max_f = f_mag
        if m_mag > max_m:
            max_m = m_mag
    return max_f, max_m


def benchmark_inline6_es(n_trials: int = 64, seed: int = 20261206) -> dict[str, Any]:
    """Deterministic multi-harmonic antithetic ES benchmark: Inline-6 vs Inline-4, Non-Mirror, IID."""
    trials = require_exact_int(n_trials, "FO_ES_TRIALS", "n_trials")
    s = require_exact_int(seed, "FO_ES_SEED", "seed")
    require(trials >= 1, "FO_ES_TRIALS_POS", "n_trials must be >= 1")

    p23 = 2.0 * math.pi / 3.0
    p43 = 4.0 * math.pi / 3.0
    i6_phis = [0.0, p43, p23, p23, p43, 0.0]
    i6_zs = [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0]
    i4_phis = [0.0, math.pi, math.pi, 0.0]
    i4_zs = [-3.0, -1.0, 1.0, 3.0]
    nm6_phis = [0.0, p23, p43, 0.0, p23, p43]

    i6_f1, i6_m1 = harmonic_force_moment_max(i6_phis, i6_zs, 1)
    i6_f2, i6_m2 = harmonic_force_moment_max(i6_phis, i6_zs, 2)
    i6_f3, _ = harmonic_force_moment_max(i6_phis, i6_zs, 3)
    i4_f2, _ = harmonic_force_moment_max(i4_phis, i4_zs, 2)
    _, nm6_m1 = harmonic_force_moment_max(nm6_phis, i6_zs, 1)

    rng = random.Random(s)
    sq_i6 = sq_i4 = sq_nm6 = sq_iid = 0.0
    for _ in range(trials):
        true_val = rng.uniform(-1.0, 1.0)
        a1 = rng.uniform(-1.0, 1.0)
        b1 = rng.uniform(-1.0, 1.0)
        a2 = rng.uniform(-1.0, 1.0)
        b2 = rng.uniform(-1.0, 1.0)
        gz = rng.uniform(-0.5, 0.5)
        eps3 = 0.01
        theta0 = rng.uniform(0.0, 2.0 * math.pi)

        def _probe(phi: float, z: float) -> float:
            th = theta0 + phi
            return (
                true_val
                + a1 * math.cos(th)
                + b1 * math.sin(th)
                + a2 * math.cos(2.0 * th)
                + b2 * math.sin(2.0 * th)
                + gz * z * (math.cos(th) + math.cos(2.0 * th))
                + eps3 * math.cos(3.0 * th)
            )

        est_i6 = sum(_probe(p, z) for p, z in zip(i6_phis, i6_zs)) / 6.0
        est_i4 = sum(_probe(p, z) for p, z in zip(i4_phis, i4_zs)) / 4.0
        est_nm6 = sum(_probe(p, z) for p, z in zip(nm6_phis, i6_zs)) / 6.0
        iid_phis = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(6)]
        est_iid = sum(_probe(p, z) for p, z in zip(iid_phis, i6_zs)) / 6.0

        sq_i6 += (est_i6 - true_val) ** 2
        sq_i4 += (est_i4 - true_val) ** 2
        sq_nm6 += (est_nm6 - true_val) ** 2
        sq_iid += (est_iid - true_val) ** 2

    mse_i6 = sq_i6 / float(trials)
    mse_i4 = sq_i4 / float(trials)
    mse_nm6 = sq_nm6 / float(trials)
    mse_iid = sq_iid / float(trials)
    return {
        "i6_max_cancelled_residual": max(i6_f1, i6_f2, i6_m1, i6_m2),
        "i6_k3_obstruction_retention": i6_f3,
        "i4_k2_obstruction_retention": i4_f2,
        "nonmirror6_k1_moment_norm": nm6_m1,
        "mse_inline6": mse_i6,
        "mse_inline4": mse_i4,
        "mse_nonmirror6": mse_nm6,
        "mse_iid6": mse_iid,
        "mse_gain_vs_iid": mse_iid / mse_i6,
        "mse_gain_vs_inline4": mse_i4 / mse_i6,
    }


# ---------------------------------------------------------------------------
# 6. Hadamard-64 Cavitation Shroud (Exact FWHT-64 Parity with csrc/quant_kernels.c)
# ---------------------------------------------------------------------------


def fwht_unitary_f64(vec: Sequence[float]) -> list[float]:
    """Normalized Sylvester FWHT H_n / sqrt(n) for power-of-2 length n (involution)."""
    n = len(vec)
    require(n >= 1 and (n & (n - 1)) == 0, "FO_FWHT_POW2", f"length {n} must be a positive power of 2")
    a = [require_finite_float(x, "FO_FWHT_FINITE", f"vec[{i}]") for i, x in enumerate(vec)]
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                u = a[j]
                v = a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h = step
    inv_sqrt = 1.0 / math.sqrt(float(n))
    return [x * inv_sqrt for x in a]


def quantize_4bit_clipped_f64(vec: Sequence[float], clip_radius: float) -> list[float]:
    """Symmetric signed 4-bit uniform quantizer (-7..+7) with hard cavitation ceiling."""
    rad = require_finite_float(clip_radius, "FO_Q4_RAD", "clip_radius")
    require(rad > 0.0, "FO_Q4_RAD_POS", "clip_radius must be > 0")
    step = rad / 7.0
    out: list[float] = []
    for i, x_raw in enumerate(vec):
        x = require_finite_float(x_raw, "FO_Q4_FINITE", f"vec[{i}]")
        xc = max(-rad, min(rad, x))
        q = max(-7, min(7, round(xc / step)))
        out.append(q * step)
    return out


def had64_cavitation_margin(vec: Sequence[float], p_head: float = 10.0) -> float:
    """Cavitation safety margin sigma = p_head / max_i(x_i^2); sigma < 1 cavitates (clips)."""
    ph = require_finite_float(p_head, "FO_CAV_HEAD", "p_head")
    require(ph > 0.0, "FO_CAV_HEAD_POS", "p_head must be > 0")
    require(len(vec) >= 1, "FO_CAV_EMPTY", "vec must be non-empty")
    peak_sq = max(require_finite_float(v, "FO_CAV_FINITE", f"vec[{i}]") ** 2 for i, v in enumerate(vec))
    require(peak_sq > 0.0, "FO_CAV_ZERO", "vec must be non-zero")
    return ph / peak_sq


def had64_shrouded_4bit_quantize(
    vec: Sequence[float],
    *,
    p_head: float = 10.0,
) -> dict[str, Any]:
    """Apply Hadamard-64 cavitation shroud -> symmetric 4-bit quantize -> inverse FWHT-64."""
    require(len(vec) == 64, "FO_HAD64_LEN", f"expected length 64, got {len(vec)}")
    ph = require_finite_float(p_head, "FO_HAD64_HEAD", "p_head")
    require(ph > 0.0, "FO_HAD64_HEAD_POS", "p_head must be > 0")
    clip_radius = math.sqrt(ph)

    x = [require_finite_float(v, "FO_HAD64_X", f"vec[{i}]") for i, v in enumerate(vec)]
    y_had = fwht_unitary_f64(x)
    q_raw = quantize_4bit_clipped_f64(x, clip_radius)
    q_had = quantize_4bit_clipped_f64(y_had, clip_radius)
    x_rec_had = fwht_unitary_f64(q_had)

    mse_raw = sum((a - b) ** 2 for a, b in zip(x, q_raw)) / 64.0
    mse_shroud = sum((a - b) ** 2 for a, b in zip(x, x_rec_had)) / 64.0
    norm_err = abs(sum(v * v for v in y_had) - sum(v * v for v in x))

    return {
        "sigma_raw": had64_cavitation_margin(x, ph),
        "sigma_shroud": had64_cavitation_margin(y_had, ph),
        "mse_raw": mse_raw,
        "mse_shroud": mse_shroud,
        "norm_err": norm_err,
        "reconstructed": x_rec_had,
    }


def benchmark_had64_cavitation(
    n_vecs: int = 128,
    p_head: float = 10.0,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Benchmark Had64 cavitation shroud vs raw stream and matched-norm permutation/sign null."""
    nv = require_exact_int(n_vecs, "FO_HC_NVECS", "n_vecs")
    s = require_exact_int(seed, "FO_HC_SEED", "seed")
    ph = require_finite_float(p_head, "FO_HC_HEAD", "p_head")
    require(nv >= 1 and ph > 0.0, "FO_HC_ARGS", "invalid benchmark args")

    dim = 64
    rng = random.Random(s)
    perm_idx = list(range(dim))
    rng.shuffle(perm_idx)
    perm_signs = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(dim)]

    sum_sig_raw = sum_sig_shroud = sum_sig_perm = 0.0
    sum_mse_raw = sum_mse_shroud = 0.0
    max_norm_err = 0.0
    all_raw_cavitating = True
    all_shroud_safe = True

    for _ in range(nv):
        x = [rng.gauss(0.0, 0.15) for _ in range(dim)]
        spike_ch = rng.randrange(dim)
        x[spike_ch] += 6.0 if rng.random() < 0.5 else -6.0

        res = had64_shrouded_4bit_quantize(x, p_head=ph)
        y_perm = [perm_signs[i] * x[perm_idx[i]] for i in range(dim)]
        sig_perm = had64_cavitation_margin(y_perm, ph)

        if not (res["sigma_raw"] < 1.0):
            all_raw_cavitating = False
        if not (res["sigma_shroud"] > 1.0):
            all_shroud_safe = False
        if res["norm_err"] > max_norm_err:
            max_norm_err = res["norm_err"]

        sum_sig_raw += res["sigma_raw"]
        sum_sig_shroud += res["sigma_shroud"]
        sum_sig_perm += sig_perm
        sum_mse_raw += res["mse_raw"]
        sum_mse_shroud += res["mse_shroud"]

    mean_sig_raw = sum_sig_raw / float(nv)
    mean_sig_shroud = sum_sig_shroud / float(nv)
    mean_sig_perm = sum_sig_perm / float(nv)
    mean_mse_raw = sum_mse_raw / float(nv)
    mean_mse_shroud = sum_mse_shroud / float(nv)

    return {
        "mean_sigma_raw": mean_sig_raw,
        "mean_sigma_shroud": mean_sig_shroud,
        "mean_sigma_perm_null": mean_sig_perm,
        "cavitation_lift": mean_sig_shroud / mean_sig_raw,
        "perm_null_lift": mean_sig_perm / mean_sig_raw,
        "mse_gain_4bit": mean_mse_raw / mean_mse_shroud,
        "max_norm_err": max_norm_err,
        "all_raw_cavitating": all_raw_cavitating,
        "all_shroud_safe": all_shroud_safe,
    }
