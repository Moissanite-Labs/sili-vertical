# SPDX-License-Identifier: Apache-2.0
"""Clean-Room Apache-2.0 Tensor-Tile Interaction Combinator (IC) Graph Runtime.

ZERO Bend2 code (clean-room implementation derived solely from Lafont Interaction
Combinators and the Anti-Conway coarse-grained Tensor-Tile IC blueprint).

Compiles Center-1 parallel tile branches (QSA sparse attention, EMA-routed MoE
expert GEMVs, PLE GL(128)+E8 tiles, 8192-row tiled lm_head) + Center-2 causal
endocrine/somatic tokens (`ERA` zero-cost pathway pruning, `DUP` zero-copy shared
prefix/adapter sharing) into deterministic dependency-ordered C11/CUDA launches.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .codecs_ref import require, require_exact_int

NODE_CON = "CON"  # Coarse-grained tensor-tile kernel node
NODE_DUP = "DUP"  # Zero-copy shared tensor/prefix fan-out combinator
NODE_ERA = "ERA"  # Zero-cost pathway annihilator (Theorem 9: closed_pathway_zero_compute)

VALID_OPS = frozenset(
    {
        "QSA_SPARSE_ATTN",
        "E8_ATTN_PROJ",
        "MOE_EXPERT_D4",
        "PLE_GL128_E8",
        "TILED_LM_HEAD",
        "CENTER2_GATE",
        "DUP_SHARED",
        "ERA_PRUNE",
    }
)


@dataclass(frozen=True)
class TileNode:
    node_id: str
    kind: str
    op: str
    deps: tuple[str, ...] = ()
    pathway: str = "base"  # "base" (always open) | "optional" (g_somatic) | "risky" (g_somatic & g_safe)
    est_flops: int = 0
    kernel_fn: Callable[[dict[str, Any]], Any] | None = field(default=None, repr=False, compare=False)


class TensorTileICGraph:
    """Deterministic Tensor-Tile Interaction Combinator DAG with O(1) ERA pathway pruning."""

    def __init__(self) -> None:
        self._nodes: dict[str, TileNode] = {}
        self._insertion_order: list[str] = []

    def add_node(self, node: TileNode) -> None:
        require(node.node_id not in self._nodes, "IC_DUP_NODE", f"duplicate node_id={node.node_id!r}")
        require(node.kind in (NODE_CON, NODE_DUP, NODE_ERA), "IC_BAD_KIND", f"invalid kind={node.kind!r}")
        require(node.op in VALID_OPS, "IC_BAD_OP", f"invalid op={node.op!r}")
        require(
            node.pathway in ("base", "optional", "risky"),
            "IC_BAD_PATHWAY",
            f"invalid pathway={node.pathway!r}",
        )
        require_exact_int(node.est_flops, "IC_FLOPS", "est_flops")
        require(node.est_flops >= 0, "IC_FLOPS_NEG", "est_flops must be >= 0")
        self._nodes[node.node_id] = node
        self._insertion_order.append(node.node_id)

    def compile_schedule(self, *, g_somatic: int, g_safe: int) -> dict[str, Any]:
        """Apply Center-2 ERA pruning & emit deterministic topological launch schedule."""
        gs = require_exact_int(g_somatic, "IC_GSOM", "g_somatic")
        gf = require_exact_int(g_safe, "IC_GSAFE", "g_safe")
        require(gs in (0, 1) and gf in (0, 1), "IC_GATE_BOOL", "gates must be 0 or 1")

        # Validate all dependencies exist
        for nid in self._insertion_order:
            for dep in self._nodes[nid].deps:
                require(dep in self._nodes, "IC_MISSING_DEP", f"{nid!r} depends on missing {dep!r}")

        # 1. Mark ERA-pruned roots from Center-2 gates and propagate ERA annihilation downstream
        pruned: set[str] = set()
        for nid in self._insertion_order:
            nd = self._nodes[nid]
            if nd.kind == NODE_ERA:
                pruned.add(nid)
            elif nd.pathway == "optional" and gs == 0:
                pruned.add(nid)
            elif nd.pathway == "risky" and (gs == 0 or gf == 0):
                pruned.add(nid)

        # Fixed-point transitive ERA propagation: any node depending on an ERA-pruned node is annihilated
        changed = True
        while changed:
            changed = False
            for nid in self._insertion_order:
                if nid in pruned:
                    continue
                if any(dep in pruned for dep in self._nodes[nid].deps):
                    pruned.add(nid)
                    changed = True

        # 2. Deterministic Kahn topological sort over surviving active nodes (lexicographical tie-break)
        active_ids = [nid for nid in self._insertion_order if nid not in pruned]
        indeg: dict[str, int] = {nid: 0 for nid in active_ids}
        children: dict[str, list[str]] = {nid: [] for nid in active_ids}
        for nid in active_ids:
            for dep in self._nodes[nid].deps:
                indeg[nid] += 1
                children[dep].append(nid)

        ready = sorted([nid for nid in active_ids if indeg[nid] == 0])
        launch_order: list[str] = []
        while ready:
            cur = ready.pop(0)
            launch_order.append(cur)
            for ch in children[cur]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    ready.append(ch)
            ready.sort()

        require(
            len(launch_order) == len(active_ids),
            "IC_CYCLE_DETECTED",
            "Tensor-Tile IC graph contains a dependency cycle",
        )

        # 3. Accounting: Theorem 9 (closed_pathway_zero_compute)
        active_launches = [
            nid for nid in launch_order if self._nodes[nid].kind == NODE_CON
        ]
        dup_shares = [
            nid for nid in launch_order if self._nodes[nid].kind == NODE_DUP
        ]
        pruned_sorted = sorted(pruned)
        active_flops = sum(self._nodes[nid].est_flops for nid in launch_order)
        pruned_flops = sum(self._nodes[nid].est_flops for nid in pruned_sorted)

        return {
            "launch_order": launch_order,
            "active_kernel_launches": active_launches,
            "dup_shared_nodes": dup_shares,
            "era_pruned_nodes": pruned_sorted,
            "active_flops": active_flops,
            "era_pruned_flops_saved": pruned_flops,
            "g_somatic": gs,
            "g_safe": gf,
        }

    def execute(self, *, g_somatic: int, g_safe: int, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Compile and execute deterministic tile schedule; ERA-pruned kernels NEVER run."""
        sched = self.compile_schedule(g_somatic=g_somatic, g_safe=g_safe)
        ctx: dict[str, Any] = {} if context is None else dict(context)
        executed: list[str] = []
        results: dict[str, Any] = {}
        for nid in sched["launch_order"]:
            nd = self._nodes[nid]
            if nd.kernel_fn is not None:
                res = nd.kernel_fn(ctx)
                results[nid] = res
                ctx[nid] = res
                executed.append(nid)
        sched["executed_kernels"] = executed
        sched["results"] = results
        return sched
