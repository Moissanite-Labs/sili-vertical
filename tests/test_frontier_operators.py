#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit & negative-control test suite for sili_vertical.frontier_operators.

Pure stdlib unittest, zero bare asserts, 3x -I (-I -B, -I -O -B, -I -B -W error) compatible.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import unittest

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from sili_vertical import frontier_operators as fo  # noqa: E402
from sili_vertical.codecs_ref import SiliVerticalError  # noqa: E402


class TestTJIMultiJetAndICGraph(unittest.TestCase):
    def test_exact_covering_and_clustered_obstruction(self) -> None:
        self.assertEqual(fo.tji_exact_ceil_covering(48, 1), 48)
        self.assertEqual(fo.tji_exact_ceil_covering(48, 4), 12)
        self.assertEqual(fo.tji_exact_ceil_covering(48, 8), 6)

        r_center = fo.tji_max_cover_radius(96, [48])
        r_m8 = fo.tji_max_cover_radius(96, fo.tji_equispaced_jets(96, 8))
        r_clustered = fo.tji_max_cover_radius(96, list(range(8)))
        self.assertEqual(r_center, 48)
        self.assertEqual(r_m8, 6)
        self.assertEqual(Fraction(r_center, r_m8), Fraction(8, 1))
        self.assertEqual(r_clustered, 88)
        self.assertGreater(r_clustered, 12)

    def test_proof_dag_reachability_and_ic_graph_pruning(self) -> None:
        dag = fo.tji_proof_dag_reachability(n_nodes=96, n_instances=100, max_steps=10)
        self.assertAlmostEqual(dag["rates"]["m8_equi"], 0.93, places=12)
        self.assertAlmostEqual(dag["rates"]["m1_center"], 0.16, places=12)
        self.assertAlmostEqual(dag["rates"]["m8_clustered"], 0.16, places=12)
        self.assertAlmostEqual(dag["gain_m8_vs_m1"], 5.8125, places=12)
        self.assertAlmostEqual(dag["gain_m8_vs_clustered"], 5.8125, places=12)

        sched_open = fo.schedule_tji_multijet_ic_graph(n_cells=96, n_jets=8, g_somatic=1, g_safe=1)
        self.assertEqual(sched_open["cover_radius"], 6)
        self.assertEqual(len(sched_open["active_kernel_launches"]), 8)
        self.assertEqual(sched_open["era_pruned_nodes"], [])

        sched_alarm = fo.schedule_tji_multijet_ic_graph(n_cells=96, n_jets=8, g_somatic=0, g_safe=1)
        self.assertEqual(len(sched_alarm["active_kernel_launches"]), 1)
        self.assertEqual(len(sched_alarm["era_pruned_nodes"]), 7)
        self.assertEqual(sched_alarm["era_pruned_flops_saved"], 7 * 4096)


class TestF1CostateKKTAllocator(unittest.TestCase):
    def test_mixed_precision_bits_3_17x_and_controls(self) -> None:
        sq_weights = [64] * 4 + [16] * 4 + [4] * 8 + [1] * 16
        res = fo.allocate_mixed_precision_bits(sq_weights, total_bits=128, b_min=2, b_max=8)
        self.assertTrue(res["kkt_threshold_holds"])
        self.assertEqual(res["improving_swaps"], 0)
        self.assertEqual(sum(res["bits_kkt"]), 128)
        self.assertEqual(res["distortion_reduction_vs_uniform"], Fraction(92, 29))
        self.assertAlmostEqual(float(res["distortion_reduction_vs_uniform"]), 3.17241379, places=6)

        # Inverted adversarial allocation penalty
        bits_inv = [2] * 4 + [2] * 4 + [4] * 8 + [5] * 16
        d_inv = fo.mixed_precision_distortion_exact(sq_weights, bits_inv)
        inv_pen = fo.q_div(d_inv, res["distortion_uniform"])
        self.assertGreater(float(inv_pen), 14.0)

        # Homogeneous null -> exact 1/1
        hom = fo.allocate_mixed_precision_bits([1] * 32, total_bits=128, b_min=2, b_max=8)
        self.assertEqual(hom["distortion_reduction_vs_uniform"], Fraction(1, 1))
        self.assertEqual(hom["improving_swaps"], 0)

    def test_adaptive_repair_turns_2_18x_and_deadband(self) -> None:
        base_sens = [64, 64, 48, 48, 32, 32, 16, 16, 4, 4, 2, 2, 1, 1, 1, 1]
        rep = fo.allocate_adaptive_repair_turns(base_sens, total_turns=16)
        self.assertTrue(rep["kkt_threshold_holds"])
        self.assertEqual(rep["improving_swaps"], 0)
        self.assertEqual(sum(rep["turns_kkt"]), 16)
        self.assertEqual(rep["gain_ratio_vs_uniform"], Fraction(61, 28))
        self.assertAlmostEqual(float(rep["gain_ratio_vs_uniform"]), 2.17857143, places=6)

        # Harvest deadband eta = 4/5
        self.assertEqual(
            fo.kkt_harvest_deadband_transfer(
                eta=Fraction(4, 5),
                deploy_marginal=Fraction(5, 1),
                harvest_marginal=Fraction(4, 1),
            ),
            Fraction(0, 1),
        )
        self.assertEqual(
            fo.kkt_harvest_deadband_transfer(
                eta=Fraction(4, 5),
                deploy_marginal=Fraction(10, 1),
                harvest_marginal=Fraction(6, 1),
            ),
            Fraction(2, 1),
        )


class TestBrocotAndOswatitschWhitcomb(unittest.TestCase):
    def test_brocot_unimodular_scales_cayley_and_smoothness(self) -> None:
        pi_q = Fraction(3141592653589793238462643383279, 10**30)
        pi_256, uni_ok = fo.brocot_best_rational(pi_q, 256)
        self.assertTrue(uni_ok)
        self.assertEqual(pi_256, Fraction(355, 113))
        self.assertFalse(fo.is_two_stage_wheel_smooth(113, wheel_cap=64))
        self.assertTrue(fo.is_two_stage_wheel_smooth(120, wheel_cap=64))

        c_val, s_val = fo.cayley_circle_point(Fraction(99, 239))
        self.assertEqual(c_val * c_val + s_val * s_val, Fraction(1, 1))

        bench = fo.benchmark_brocot_vs_dyadic(q_budgets=(16, 64, 256, 1024))
        self.assertEqual(bench["wins"], 32)
        self.assertEqual(bench["total"], 32)
        self.assertTrue(bench["all_unimodular"])
        self.assertGreater(bench["geomean_gain_vs_dyadic"][256], 50.0)
        self.assertGreater(bench["geomean_gain_vs_dyadic"][1024], 190.0)

    def test_oswatitsch_1_over_n2_and_whitcomb_curvature(self) -> None:
        for n in (1, 2, 4, 8, 16):
            equal = [Fraction(1, n)] * n
            self.assertEqual(fo.oswatitsch_stage_loss(equal, order=3), Fraction(1, n * n))
            self.assertEqual(fo.oswatitsch_stage_loss(equal, order=2), Fraction(1, n))

        skew = fo.oswatitsch_stage_loss([Fraction(3, 4), Fraction(1, 4)], order=3)
        unif = fo.oswatitsch_stage_loss([Fraction(1, 2), Fraction(1, 2)], order=3)
        self.assertEqual(skew, Fraction(7, 16))
        self.assertEqual(unif, Fraction(1, 4))
        self.assertEqual(fo.q_div(skew, unif), Fraction(7, 4))

        c0 = Fraction(1, 100)
        self.assertGreater(fo.oswatitsch_overhead_cost(16, c0), fo.oswatitsch_overhead_cost(6, c0))

        fuselage = (10, 12, 14, 16, 18, 20, 22)
        wing = (0, 0, 2, 5, 2, 0, 0)
        unwaisted = tuple(a + b for a, b in zip(fuselage, wing))
        waisted = tuple((a - b) + b for a, b in zip(fuselage, wing))
        self.assertEqual(fo.whitcomb_curvature_energy(fuselage), Fraction(0, 1))
        self.assertEqual(fo.whitcomb_curvature_energy(unwaisted), Fraction(46, 1))
        self.assertEqual(fo.whitcomb_curvature_energy(waisted), Fraction(0, 1))


class TestInline6AndHad64Cavitation(unittest.TestCase):
    def test_inline6_exact_eisenstein_and_es_mse_gain(self) -> None:
        ex = fo.inline6_eisenstein_harmonics()
        self.assertTrue(ex["i6_balanced_k1_k2"])
        self.assertNotEqual(ex["i6_k3_force"], (0, 0))
        self.assertNotEqual(ex["i4_k2_force"], (0, 0))
        self.assertNotEqual(ex["nonmirror6_k1_moment"], (0, 0))

        bench = fo.benchmark_inline6_es(n_trials=64, seed=20261206)
        self.assertLess(bench["i6_max_cancelled_residual"], 1e-14)
        self.assertAlmostEqual(bench["i6_k3_obstruction_retention"], 1.0, places=12)
        self.assertAlmostEqual(bench["i4_k2_obstruction_retention"], 1.0, places=12)
        self.assertGreater(bench["nonmirror6_k1_moment_norm"], 1.15)
        self.assertGreater(bench["mse_gain_vs_iid"], 4000.0)
        self.assertGreater(bench["mse_gain_vs_inline4"], 7000.0)

    def test_had64_cavitation_shroud_and_involution_and_null(self) -> None:
        # Exact involution on 64-D test vector
        v = [(float((i * 17) % 13) - 6.0) * 0.25 for i in range(64)]
        h1 = fo.fwht_unitary_f64(v)
        h2 = fo.fwht_unitary_f64(h1)
        max_inv_err = max(abs(a - b) for a, b in zip(v, h2))
        self.assertLess(max_inv_err, 1e-14)

        bench = fo.benchmark_had64_cavitation(n_vecs=128, p_head=10.0, seed=20261206)
        self.assertTrue(bench["all_raw_cavitating"])
        self.assertTrue(bench["all_shroud_safe"])
        self.assertLess(bench["max_norm_err"], 1e-12)
        self.assertGreater(bench["cavitation_lift"], 25.0)
        self.assertAlmostEqual(bench["perm_null_lift"], 1.0, places=12)
        self.assertGreater(bench["mse_gain_4bit"], 7.0)

    def test_fail_closed_negative_controls(self) -> None:
        with self.assertRaises(SiliVerticalError):
            fo.q_div(Fraction(1, 1), Fraction(0, 1))
        with self.assertRaises(SiliVerticalError):
            fo.tji_exact_ceil_covering(48, 0)
        with self.assertRaises(SiliVerticalError):
            fo.solve_discrete_kkt_costate([[Fraction(1, 1), Fraction(2, 1)]], 1)
        with self.assertRaises(SiliVerticalError):
            fo.brocot_best_rational(Fraction(1, 3), 0)
        with self.assertRaises(SiliVerticalError):
            fo.fwht_unitary_f64([1.0, 2.0, 3.0])
        with self.assertRaises(SiliVerticalError):
            fo.had64_cavitation_margin([0.0] * 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
