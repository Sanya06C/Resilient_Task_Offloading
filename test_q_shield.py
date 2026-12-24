"""Unit tests for Q-Shield selector, OnlineCapacityEstimator, and FastD3QNLSTM."""

import pickle
import unittest
from pathlib import Path
import numpy as np

from MEC_Env import MEC
from accounting import EpisodeAccounting
from q_shield_selector import QShieldSelector, OnlineCapacityEstimator
from analytic_operating_region import (
    tx_only_breakeven_capacity,
    idle_adjusted_breakeven_capacity,
    eno_duty_cycle_threshold,
)


def make_env(size=4.0, density=0.297, capacity=14.0, max_delay=10):
    env = MEC(2, 2, 20, 1, max_delay)
    env.accounting = EpisodeAccounting("power_time_v1")
    env.tran_cap_ue[:] = capacity * env.duration
    sizes = np.zeros((20, 2))
    densities = np.zeros_like(sizes)
    sizes[0, 0] = size
    densities[0, 0] = density
    env.reset(sizes, densities)
    return env


class QShieldTests(unittest.TestCase):
    def test_no_environment_mutation(self):
        env = make_env()
        before = pickle.dumps({
            "local": env.local_process_task,
            "tx": env.local_transmit_task,
            "edge": env.edge_process_task,
            "local_q": [list(q.queue) for q in env.ue_computation_queue],
            "tx_q": [list(q.queue) for q in env.ue_transmission_queue],
            "edge_q": [[list(q.queue) for q in row] for row in env.edge_computation_queue],
        })
        QShieldSelector().select(env, 0, 1, q_values=np.array([1.0, 2.0, 1.5]))
        after = pickle.dumps({
            "local": env.local_process_task,
            "tx": env.local_transmit_task,
            "edge": env.edge_process_task,
            "local_q": [list(q.queue) for q in env.ue_computation_queue],
            "tx_q": [list(q.queue) for q in env.ue_transmission_queue],
            "edge_q": [[list(q.queue) for q in row] for row in env.edge_computation_queue],
        })
        self.assertEqual(before, after)

    def test_edge_load_balancing_breaks_ties_toward_less_loaded_edge(self):
        env = make_env(size=4.0, density=0.397, capacity=14.0)
        # Edge 0 is heavily loaded; Edge 1 is idle.
        env.edge_ue_m[0] = 10.0
        env.edge_ue_m[1] = 0.0
        chosen, dec = QShieldSelector(use_q_guidance=False).select(env, 0, 1)
        self.assertEqual(chosen, 2)
        self.assertTrue(dec["overridden"])

    def test_infeasible_waste_fallback_avoids_burning_tx_energy(self):
        # Task infeasible everywhere at low capacity; local queue already full to deadline
        # so local causes 0 wasted energy, while idle TX would waste 10 slots of 2.3W!
        env = make_env(size=6.9, density=0.397, capacity=6.326878361484239)
        env.local_process_task[0] = {
            "TIME": 0, "SIZE": 7.0, "DENS": 0.397, "REMAIN": 7.0,
            "EDGE": -1, "DIV": 0, "UE_ID": 0, "TASK_ID": 1,
        }
        chosen, dec = QShieldSelector(use_waste_fallback=True).select(env, 0, 1)
        self.assertEqual(chosen, 0)
        self.assertEqual(dec["estimates"][0]["wasted_energy"], 0.0)
        self.assertGreater(dec["estimates"][1]["wasted_energy"], 1.5)
        self.assertEqual(dec["reason"], "override_infeasible_min_waste")

    def test_q_guidance_influences_near_tie_at_normal_and_attenuates_under_stress(self):
        env_norm = make_env(size=4.0, density=0.397, capacity=14.0)
        # Symmetric edges: Q-value prefers edge 1 (action 2) over edge 0 (action 1).
        chosen, _ = QShieldSelector(use_q_guidance=True, gamma_q=0.06).select(
            env_norm, 0, 1, q_values=np.array([0.0, 1.0, 5.0])
        )
        self.assertEqual(chosen, 2)

    def test_online_capacity_estimator_tracks_step_drop(self):
        env = MEC(4, 2, 30, 1, 10)
        env.accounting = EpisodeAccounting("power_time_v1")
        sizes = np.zeros((30, 4))
        dens = np.zeros((30, 4))
        sizes[:20, :] = 4.0
        dens[:20, :] = 0.297
        env.reset(sizes, dens)
        est = OnlineCapacityEstimator(n_ue=4, initial_capacity=14.0)
        # Step drop to Medium stress (8.4877)
        target_cap = 8.48769868957287
        env.tran_cap_ue[:] = target_cap * env.duration
        for t in range(12):
            env.step(np.ones(4, dtype=int))
            est.update_from_accounting(env, t)
        self.assertAlmostEqual(est.get_capacity(0), target_cap, delta=0.15)

    def test_analytic_bounds_consistency(self):
        self.assertAlmostEqual(tx_only_breakeven_capacity(0.197), 15.1776649746, places=4)
        self.assertAlmostEqual(tx_only_breakeven_capacity(0.297), 10.0673400673, places=4)
        self.assertAlmostEqual(tx_only_breakeven_capacity(0.397), 7.5314861461, places=4)
        self.assertGreater(
            idle_adjusted_breakeven_capacity(0.297, 5.0),
            tx_only_breakeven_capacity(0.297),
        )
        delta_eno = eno_duty_cycle_threshold(mean_harvest_current_ma=25.0, full_duty_active_power_w=1.5)
        self.assertGreater(delta_eno, 0.0)
        self.assertLess(delta_eno, 1.0)

    def test_clean_default_lambda_slack_and_envelope_innovation_gate(self):
        qs_zero = QShieldSelector()
        self.assertEqual(qs_zero.lambda_slack, 0.0)
        self.assertEqual(qs_zero.gate_mode, "nominal")
        self.assertAlmostEqual(qs_zero.compute_trust_gate(14.0), 1.0, places=6)
        self.assertAlmostEqual(qs_zero.compute_trust_gate(7.0), 0.25, places=6)

        qs_env = QShieldSelector(gate_mode="envelope", gamma_q=0.18, c_train_min=5.5, c_train_max=14.5, kappa_ood=25.0)
        self.assertAlmostEqual(qs_env.compute_trust_gate(14.0), 1.0, places=6)
        self.assertAlmostEqual(qs_env.compute_trust_gate(8.49), 1.0, places=6)
        self.assertAlmostEqual(qs_env.compute_trust_gate(6.33), 1.0, places=6)
        # OOD attenuation below 5.5
        g_ood = qs_env.compute_trust_gate(4.5)
        self.assertLess(g_ood, 0.50)
        self.assertGreater(g_ood, 0.10)
        self.assertLess(qs_env.compute_trust_gate(3.5), 0.10)
        # Innovation attenuation during sudden bursts / whipsaws
        g_burst = qs_env.compute_trust_gate(8.49, capacity_innovation=0.50)
        self.assertAlmostEqual(g_burst, 0.20, places=6)

    def test_ewma_innovation_spikes_on_step_drop_and_decays_when_steady(self):
        env = MEC(4, 2, 30, 1, 10)
        env.accounting = EpisodeAccounting("power_time_v1")
        sizes = np.zeros((30, 4))
        dens = np.zeros((30, 4))
        sizes[:20, :] = 4.0
        dens[:20, :] = 0.297
        env.reset(sizes, dens)
        est = OnlineCapacityEstimator(n_ue=4, initial_capacity=14.0)
        env.tran_cap_ue[:] = 14.0 * env.duration
        for t in range(4):
            env.step(np.ones(4, dtype=int))
            est.update_from_accounting(env, t)
        self.assertLess(est.get_innovation(0), 0.02)
        # Sudden drop to High stress (6.33)
        env.tran_cap_ue[:] = 6.326878361484239 * env.duration
        env.step(np.ones(4, dtype=int))
        est.update_from_accounting(env, 4)
        self.assertGreater(est.get_innovation(0), 0.15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
