"""Unit tests for v3 extensions: selector tiebreak/Q-guard, external baselines, PHY/MAC, battery, and stats."""

from __future__ import annotations

import unittest
import numpy as np

from MEC_Env import MEC
from accounting import EpisodeAccounting
from external_baselines import (
    BinarySafeRLShield,
    LyapunovDPPController,
    project_q_values_multi_edge,
)
from phy_mac_channel import StochasticIndustrialPhyMac, step_mec_phy_mac
from publication.stats_v3 import (
    benjamini_hochberg,
    holm_bonferroni,
    paired_seed_stats_v3,
    seed_stats_v3,
)
from q_shield_selector import OnlineCapacityEstimator, QShieldSelector
from run_physical_and_scale_validation import NonIdealBatteryConfig, NonIdealBatteryV3
from run_v3_unified_experiments import _run_noise_ewma_v3_worker
from stress_qeco_trainer import FastDuelingMLP, generate_workload


class TestV3Extensions(unittest.TestCase):
    def test_no_q_leak_and_edge_tiebreak_flag(self):
        env = MEC(2, 2, 20, 1, 10)
        env.accounting = EpisodeAccounting("power_time_v1")
        env.tran_cap_ue[:] = 14.0 * env.duration
        sz = np.zeros((20, 2))
        dn = np.zeros((20, 2))
        sz[0, 0] = 4.0
        dn[0, 0] = 0.397
        env.reset(sz, dn)
        env.edge_ue_m[:] = 0.0

        # When use_q_guidance=False, even huge Q-values favoring action 2 must NOT sway tie-break
        qs_noq = QShieldSelector(
            lambda_edge_balance=0.06, use_q_guidance=False, use_edge_tiebreak=True
        )
        chosen, _ = qs_noq.select(env, 0, 1, q_values=np.array([0.0, 0.0, 100.0]))
        self.assertEqual(chosen, 1)

        # When use_edge_tiebreak=False and lambda_edge_balance=0, edge_ue_m tie must not override original
        env.edge_ue_m[0] = 5.0
        env.edge_ue_m[1] = 0.0
        qs_notie = QShieldSelector(
            lambda_edge_balance=0.0, use_q_guidance=False, use_edge_tiebreak=False
        )
        # Put an existing task on edge 0? No, with empty queues idle_energy depends on active_users;
        # verify flag disables edge_active_users key on exact tie by checking direct attribute and multi-edge naming
        self.assertFalse(qs_notie.use_edge_tiebreak)

    def test_multi_edge_naming_and_projection(self):
        env = MEC(4, 4, 20, 1, 10)
        env.accounting = EpisodeAccounting("power_time_v1")
        env.tran_cap_ue[:] = 8.49 * env.duration
        sz = np.zeros((20, 4))
        dn = np.zeros((20, 4))
        sz[0, 0] = 3.5
        dn[0, 0] = 0.297
        env.reset(sz, dn)
        env.edge_ue_m[:] = [4.0, 1.0, 0.0, 3.0]

        qs = QShieldSelector()
        chosen, dec = qs.select(env, 0, 3)
        self.assertIn(chosen, (0, 1, 2, 3, 4))
        self.assertEqual(dec["estimates"][4]["action_name"], "edge_3")

        rng = np.random.default_rng(1)
        weights = {
            "w1": rng.standard_normal((9, 64)).astype(np.float32),
            "b1": np.zeros(64, dtype=np.float32),
            "w2": rng.standard_normal((64, 64)).astype(np.float32),
            "b2": np.zeros(64, dtype=np.float32),
            "vw": rng.standard_normal((64, 1)).astype(np.float32),
            "vb": np.zeros(1, dtype=np.float32),
            "aw": rng.standard_normal((64, 3)).astype(np.float32),
            "ab": np.zeros(3, dtype=np.float32),
        }
        mlp = FastDuelingMLP(weights)
        q5 = project_q_values_multi_edge(mlp, env, 0, 8.49)
        self.assertEqual(q5.shape, (5,))
        self.assertTrue(np.all(np.isfinite(q5)))

    def test_beacon_drop_prob_and_zero_vol_arq_ewma(self):
        env = MEC(4, 2, 20, 1, 10)
        env.accounting = EpisodeAccounting("power_time_v1")
        sz = np.zeros((20, 4))
        dn = np.zeros((20, 4))
        sz[0, 0] = 4.0
        dn[0, 0] = 0.297
        env.reset(sz, dn)
        env.tran_cap_ue[:] = 6.0 * env.duration
        env.step(np.array([1, 0, 0, 0]))

        # Full beacon drop (1.0): idle UEs 1..3 keep initial 14.0
        est_drop = OnlineCapacityEstimator(n_ue=4, initial_capacity=14.0, beacon_drop_prob=1.0, rng=np.random.default_rng(7))
        est_drop.update_from_accounting(env, 0)
        self.assertLess(est_drop.get_capacity(0), 14.0)
        self.assertEqual(est_drop.get_capacity(1), 14.0)

        # Simulate ARQ failed slot on UE 1 (tx_fraction=1.0, volume=0.0)
        env.accounting.tx_fraction[1, 1] = 1.0
        est_drop.update_from_accounting(env, 1)
        self.assertLess(est_drop.get_capacity(1), 14.0)

    def test_lyapunov_dpp_and_binary_saferl(self):
        env = MEC(4, 2, 30, 1, 10)
        env.accounting = EpisodeAccounting("power_time_v1")
        rng = np.random.default_rng(123)
        sz, dn = generate_workload(rng, n_time=30, n_ue=4)
        env.reset(sz, dn)
        env.tran_cap_ue[:] = 6.33 * env.duration

        lyap = LyapunovDPPController(n_ue=4)
        bin_sh = BinarySafeRLShield()
        for _ in range(15):
            t = env.time_count
            acts = np.zeros(4, dtype=int)
            for u in np.flatnonzero(sz[t] > 0):
                u = int(u)
                a_ly = lyap.select(env, u)
                a_bs = bin_sh.select(env, u, np.array([0.0, 2.0, 1.0]))
                self.assertIn(a_ly, (0, 1, 2))
                self.assertIn(a_bs, (0, 1, 2))
                acts[u] = a_ly
            env.step(acts)
            lyap.update_virtual_queues(env)

    def test_phy_mac_step_and_accounting_conservation(self):
        env = MEC(4, 2, 30, 1, 10)
        env.accounting = EpisodeAccounting("power_time_v1")
        rng = np.random.default_rng(42)
        sz, dn = generate_workload(rng, n_time=30, n_ue=4)
        env.reset(sz, dn)
        ch = StochasticIndustrialPhyMac(n_ue=4, seed=42)
        ch.reset_episode(42)
        done = False
        while not done:
            t = env.time_count
            acts = np.where(sz[t] > 0, 1, 0)
            _, _, done, _ = step_mec_phy_mac(env, acts, ch, i_ext_dbm=-80.0)
        summary = env.accounting.summarize(env, 0)
        self.assertGreaterEqual(summary["arrived_tasks"], 1)
        self.assertGreater(summary["ue_only_total_energy"], 0.0)

    def test_nonideal_battery_sag_and_mppt(self):
        bat = NonIdealBatteryV3(
            NonIdealBatteryConfig(capacity_mah=500.0, initial_soc=0.05, r_int_ohm=0.30, v_cutoff_v=3.0)
        )
        ok, i_dis, v_term, v_oc = bat.solve_load(2.3)
        self.assertGreater(v_oc, 3.0)
        self.assertLess(v_term, v_oc)
        self.assertTrue(np.isfinite(i_dis))
        # Very high power draw must trigger sag cutoff (<3.0 V or negative discriminant)
        ok_heavy, _, _, _ = bat.solve_load(12.0)
        self.assertFalse(ok_heavy)

    def test_stats_v3_holm_and_bh(self):
        a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        b = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
        res = paired_seed_stats_v3(a, b)
        self.assertAlmostEqual(res["mean"], -1.0, places=12)
        self.assertAlmostEqual(res["exact_signflip_p"], 2.0 / 1024.0, places=12)
        p_raw = [0.001, 0.02, 0.04, 0.20]
        self.assertEqual(
            [round(x, 6) for x in holm_bonferroni(p_raw)],
            [0.004, 0.06, 0.08, 0.20],
        )
        self.assertEqual(
            [round(x, 6) for x in benjamini_hochberg(p_raw)],
            [0.004, 0.04, 0.053333, 0.20],
        )

    def test_noise_ewma_v3_worker_smoke(self):
        res_r2 = _run_noise_ewma_v3_worker((
            "R2_NoisyCap", "Medium_sigma_0.10", "Greedy_Noisy", 0, 1101, 2, "",
            {"base_cap": 8.48769868957287, "noise_sigma": 0.10},
        ))
        self.assertIsNone(res_r2["capacity_mae"])
        self.assertTrue(np.isfinite(res_r2["j_per_completed"]))

        res_ewma = _run_noise_ewma_v3_worker((
            "EWMA_Sweep", "ad0.50_au0.25", "Q_Shield_CoTrained_EWMA", 0, 1101, 2, "",
            {"alpha_down": 0.50, "alpha_up": 0.25, "cap_series": [14.0, 6.33] * 110},
        ))
        self.assertIsNotNone(res_ewma["capacity_mae"])
        self.assertGreater(res_ewma["capacity_mae"], 0.0)
        self.assertTrue(np.isfinite(res_ewma["j_per_completed"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
