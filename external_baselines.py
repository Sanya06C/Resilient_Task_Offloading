"""External literature baseline controllers and trainers for Q-Shield v3.

Implements:
1. CMDP-DRL (Wang et al. [34]): Lagrangian dual-ascent constrained D3QN trained
   with the exact same ShieldedNumpyD3QN architecture, seeds {201..210}, and
   stress+EWMA+jitter curriculum over [5.5, 14.5] as Co-Trained Q-Shield.
2. Lyapunov-DPP (Bi et al. [31] LyDROO-style): Zero-retrain virtual-queue
   drift-plus-penalty controller tracking per-UE deadline-violation deficit
   queues Z_u(t) and physical queue backlogs.
3. Binary-SafeRL (Alshiekh et al. [35]): Minimal-interference binary LTL-style
   safety automaton layered atop Stress-QECO-Aligned, replacing infeasible raw
   actions with the highest-Q feasible action and retaining a0 if F is empty.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting, aggregate
from q_shield_selector import OnlineCapacityEstimator, QShieldSelector
from shielded_qeco_trainer import (
    DEFAULT_C_MAX,
    DEFAULT_C_MIN,
    DEFAULT_SEEDS,
    ShieldedNumpyD3QN,
    _evaluate_validation,
)
from stress_qeco_trainer import (
    STRESS_QECO_FEATURES,
    FastDuelingMLP,
    build_stress_qeco_obs,
    generate_workload,
)

ROOT = Path(__file__).resolve().parent


def project_q_values_multi_edge(
    model: FastDuelingMLP,
    env: MEC,
    ue: int,
    capacity_per_sec: float,
) -> np.ndarray:
    """Query a 9-feature (2-edge) Dueling MLP on an environment with N_edge >= 2.

    For N_edge == 2, returns the exact native 3-action Q-vector.
    For N_edge > 2, projects the two least-loaded edge servers (e1, e2) into
    observation slots 4..7, queries the 3-action network for {local, e1, e2},
    and assigns min(Q) to all remaining edge servers.
    """
    if env.n_edge == 2:
        obs = build_stress_qeco_obs(env, ue, capacity_per_sec)
        return model.q_values(obs)

    t = env.time_count
    size = float(env.arrive_task_size[t, ue])
    if size <= 0.0:
        return np.zeros(env.n_actions, dtype=np.float64)

    order = np.argsort(env.edge_ue_m, kind="mergesort")
    e1, e2 = int(order[0]), int(order[1])
    dens = float(env.arrive_task_dens[t, ue])
    acc = env.accounting
    loc_rem = max(float(acc.predicted_local_finish[ue] - t + 1), 0.0) / float(env.max_delay)
    tx_rem = max(float(acc.predicted_tx_finish[ue] - t + 1), 0.0) / float(env.max_delay)
    edge_b = env.b_edge_comp[ue] / 20.0
    edge_m = env.edge_ue_m / float(max(env.n_ue, 1))
    obs = np.array(
        [
            size / float(Config.TASK_MAX_SIZE),
            dens / float(max(Config.TASK_COMP_DENS)),
            min(loc_rem, 1.5),
            min(tx_rem, 1.5),
            float(min(edge_b[e1], 2.0)),
            float(min(edge_b[e2], 2.0)),
            float(edge_m[e1]),
            float(edge_m[e2]),
            float(capacity_per_sec / Config.UE_TRAN_CAP),
        ],
        dtype=np.float32,
    )
    q3 = model.q_values(obs)
    q_full = np.full(env.n_actions, float(np.min(q3)), dtype=np.float64)
    q_full[0] = q3[0]
    q_full[1 + e1] = q3[1]
    q_full[1 + e2] = q3[2]
    return q_full


class LyapunovDPPController:
    """Virtual-queue Drift-Plus-Penalty online offloading controller (Bi et al. [31] style)."""

    def __init__(
        self,
        n_ue: int = Config.N_UE,
        v_lyap: float = 10.0,
        beta_z: float = 4.0,
        eps_dpp: float = 0.05,
    ) -> None:
        self.n_ue = int(n_ue)
        self.v_lyap = float(v_lyap)
        self.beta_z = float(beta_z)
        self.eps_dpp = float(eps_dpp)
        self._checker = QShieldSelector(
            lambda_slack=0.0,
            lambda_edge_balance=0.0,
            gamma_q=0.0,
            use_q_guidance=False,
            use_stress_gate=False,
            use_waste_fallback=False,
            use_edge_tiebreak=False,
        )
        self.z_queues = np.zeros(self.n_ue, dtype=float)
        self._prev_unfinish_by_ue = np.zeros(self.n_ue, dtype=int)

    def reset_episode(self, n_ue: int | None = None) -> None:
        if n_ue is not None:
            self.n_ue = int(n_ue)
        self.z_queues = np.zeros(self.n_ue, dtype=float)
        self._prev_unfinish_by_ue = np.zeros(self.n_ue, dtype=int)
        self._checker.reset_episode()

    def update_virtual_queues(self, env: MEC) -> None:
        """Update per-UE virtual deadline-deficit queues Z_u(t+1) after env.step."""
        cur_unfinish = np.sum(env.unfinish_task != 0, axis=0, dtype=int)
        v_exp = np.maximum(cur_unfinish - self._prev_unfinish_by_ue, 0)
        self._prev_unfinish_by_ue = cur_unfinish
        self.z_queues = np.maximum(self.z_queues + v_exp - self.eps_dpp, 0.0)

    def select(
        self,
        env: MEC,
        ue: int,
        capacity_override_per_sec: float | None = None,
    ) -> int:
        t = env.time_count
        size = float(env.arrive_task_size[t, ue])
        if size <= 0.0:
            return 0
        dens = float(env.arrive_task_dens[t, ue])
        c_u = (
            float(capacity_override_per_sec)
            if capacity_override_per_sec is not None
            else float(env.tran_cap_ue[ue, 0] / env.duration)
        )
        c_u = max(c_u, 1e-6)

        acc = env.accounting
        q_loc = max(float(acc.predicted_local_finish[ue] - t + 1.0), 0.0)
        q_tx = max(float(acc.predicted_tx_finish[ue] - t + 1.0), 0.0)

        c_loc_per_slot = float(env.comp_cap_ue[ue])
        c_loc_per_sec = c_loc_per_slot / env.duration
        w_loc = (size * dens) / c_loc_per_slot
        w_tx = size / (c_u * env.duration)
        e_full_loc = float(env.ue_p_comp * size * dens / c_loc_per_sec)

        loc_est = self._checker.estimate_local_detailed(env, ue)
        v_loc = 0.0 if loc_est["feasible"] else 1.0
        dl_loc = q_loc * w_loc
        z_factor = self.beta_z * (self.z_queues[ue] + 1.0)
        j_vals = [self.v_lyap * e_full_loc + dl_loc + z_factor * v_loc]

        for edge in range(env.n_edge):
            m_e = float(env.edge_ue_m[edge])
            c_edge_per_slot = float(env.comp_cap_edge[edge])
            c_edge_per_sec = c_edge_per_slot / env.duration
            w_edge = (size * dens * (m_e + 1.0)) / c_edge_per_slot
            e_full_edge = (
                float(env.ue_p_tran * size / c_u)
                + float(env.ue_p_idle * size * dens * (m_e + 1.0) / c_edge_per_sec)
            )
            edge_est = self._checker.estimate_edge_detailed(
                env, ue, edge, capacity_override_per_sec=c_u
            )
            v_edge = 0.0 if edge_est["feasible"] else 1.0
            dl_edge = q_tx * w_tx + 0.5 * (m_e / max(float(env.n_ue), 1.0)) * w_edge
            j_vals.append(self.v_lyap * e_full_edge + dl_edge + z_factor * v_edge)

        return int(min(range(env.n_actions), key=lambda a: (j_vals[a], a)))


class BinarySafeRLShield:
    """Minimal-interference binary LTL-style safety automaton (Alshiekh et al. [35])."""

    def __init__(self) -> None:
        self._checker = QShieldSelector(
            lambda_slack=0.0,
            lambda_edge_balance=0.0,
            gamma_q=0.0,
            use_q_guidance=False,
            use_stress_gate=False,
            use_waste_fallback=False,
            use_edge_tiebreak=False,
        )

    def reset_episode(self) -> None:
        self._checker.reset_episode()

    def select(
        self,
        env: MEC,
        ue: int,
        q_values: np.ndarray,
        capacity_override_per_sec: float | None = None,
    ) -> int:
        t = env.time_count
        if float(env.arrive_task_size[t, ue]) <= 0.0:
            return 0
        q_arr = np.asarray(q_values, dtype=float).reshape(-1)
        a0 = int(np.argmax(q_arr))

        feas_mask = [bool(self._checker.estimate_local_detailed(env, ue)["feasible"])]
        for edge in range(env.n_edge):
            feas_mask.append(
                bool(
                    self._checker.estimate_edge_detailed(
                        env, ue, edge, capacity_override_per_sec=capacity_override_per_sec
                    )["feasible"]
                )
            )

        if feas_mask[a0]:
            return a0
        feas_actions = [a for a, ok in enumerate(feas_mask) if ok]
        if feas_actions:
            return int(max(feas_actions, key=lambda a: (q_arr[a], -a)))
        return a0


def _train_cmdp_single_seed(args_tuple) -> dict:
    """Train one seed of CMDP-DRL (Lagrangian dual-ascent D3QN)."""
    seed, episodes, out_root, eps_sla, eta_lam, lam_init, lam_max = args_tuple
    out_dir = Path(out_root) / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    agent = ShieldedNumpyD3QN(
        n_features=STRESS_QECO_FEATURES,
        n_actions=3,
        hidden=64,
        lr=1e-3,
        gamma=0.90,
        buffer_size=50000,
        batch_size=128,
        tau=0.015,
        seed=seed,
    )
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.accounting = EpisodeAccounting("power_time_v1")
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)

    anchor_caps = [14.0, 10.0673400673, 8.48769868957287, 6.326878361484239]
    eps_start, eps_end = 1.0, 0.05
    decay_eps = int(episodes * 0.75)
    lam_cmdp = float(lam_init)
    lam_trajectory = []
    milestones = []

    for ep in range(episodes):
        u_draw = rng.random()
        use_ewma_ep = False
        shift_slot = -1
        cap_after = 14.0
        obs_noise_sigma = 0.0

        if u_draw < 0.25:
            use_ewma_ep = True
            cap = float(rng.choice([14.0, 10.0673400673, 8.48769868957287]))
            cap_after = float(rng.uniform(DEFAULT_C_MIN, DEFAULT_C_MAX))
            shift_slot = int(rng.integers(25, 70))
            est.reset(initial_capacity=cap)
        elif u_draw < 0.65:
            cap = float(rng.choice(anchor_caps))
            if rng.random() < 0.5:
                obs_noise_sigma = float(rng.uniform(0.02, 0.10))
        else:
            cap = float(rng.uniform(DEFAULT_C_MIN, DEFAULT_C_MAX))
            if rng.random() < 0.5:
                obs_noise_sigma = float(rng.uniform(0.02, 0.10))

        env.tran_cap_ue[:] = cap * env.duration
        sizes, dens = generate_workload(rng)
        env.reset(sizes, dens)
        epsilon = max(eps_end, eps_start - (eps_start - eps_end) * (ep / max(decay_eps, 1)))

        pending = {}
        last_key_by_ue = {}
        pending_next = {}
        done = False
        while not done:
            t = env.time_count
            if use_ewma_ep and t == shift_slot:
                env.tran_cap_ue[:] = cap_after * env.duration
            cur_true_cap = float(env.tran_cap_ue[0, 0] / env.duration)
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sizes[t] > 0)
            if len(active) > 0:
                cap_inputs = []
                for u in active:
                    u_int = int(u)
                    if use_ewma_ep:
                        c_in = est.get_capacity(u_int)
                    elif obs_noise_sigma > 0.0:
                        c_in = float(np.clip(cur_true_cap * (1.0 + rng.normal(0.0, obs_noise_sigma)), 1.5, 25.0))
                    else:
                        c_in = cur_true_cap
                    cap_inputs.append(c_in)
                ob = np.stack([build_stress_qeco_obs(env, int(u), cap_inputs[i]) for i, u in enumerate(active)])
                qb = agent.q_values_batch(ob)
                for i, u in enumerate(active):
                    u_int = int(u)
                    act = int(rng.integers(0, 3)) if rng.random() < epsilon else int(np.argmax(qb[i]))
                    if u_int in last_key_by_ue:
                        pending_next[last_key_by_ue[u_int]] = ob[i]
                    actions[u_int] = act
                    pending[(t, u_int)] = (ob[i], act)
                    last_key_by_ue[u_int] = (t, u_int)

            _, _, done = env.step(actions)
            if use_ewma_ep:
                est.update_from_accounting(env, t)

        acc = env.accounting
        row = acc.summarize(env, ep)
        for (t_arr, u), (obs_u, act) in pending.items():
            failed = bool(env.unfinish_task[t_arr, u] != 0 or env.process_delay[t_arr, u] > env.max_delay)
            e_loc = float(acc.task_active_seconds["local"][t_arr, u] * env.ue_p_comp)
            e_tx = float(acc.task_active_seconds["tx"][t_arr, u] * env.ue_p_tran)
            tx_d = float(env.process_delay_trans[t_arr, u])
            tot_d = float(env.process_delay[t_arr, u])
            e_idle = float(max(tot_d - tx_d, 0.0) * env.duration * env.ue_p_idle) if (act > 0 and tx_d > 0) else 0.0
            e_ue = e_loc + e_tx + e_idle
            reward = -e_ue - (lam_cmdp if failed else 0.0) - 0.03 * tot_d
            if (t_arr, u) in pending_next:
                ns, is_term = pending_next[(t_arr, u)], False
            else:
                ns, is_term = np.zeros(STRESS_QECO_FEATURES, dtype=np.float32), True
            agent.store(obs_u, act, reward, ns, is_term)

        loss = agent.learn(steps=35, use_feasible_mask=False)
        v_hat = float(row["deadline_violation_fraction"])
        lam_cmdp = float(np.clip(lam_cmdp + eta_lam * (v_hat - eps_sla), 0.0, lam_max))
        lam_trajectory.append(round(lam_cmdp, 4))

        if (ep + 1) in (50, 100, 150, 200, episodes):
            milestones.append({
                "episode": ep + 1,
                "epsilon": round(epsilon, 4),
                "grad_steps": agent.grad_steps,
                "loss": round(loss, 5),
                "lambda_cmdp": round(lam_cmdp, 4),
                "last_viol_pct": round(100.0 * v_hat, 2),
            })

    fast_model = agent.export_fast()
    ckpt_name = "cmdp_drl.npz"
    ckpt_path = out_dir / ckpt_name
    fast_model.save_npz(ckpt_path)
    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    val_summary = _evaluate_validation(fast_model, shielded=False)
    elapsed = time.perf_counter() - t0
    meta = {
        "seed": int(seed),
        "mode": "cmdp_drl",
        "trainer": "ShieldedNumpyD3QN",
        "train_episodes": int(episodes),
        "total_gradient_steps": int(agent.grad_steps),
        "elapsed_seconds": round(elapsed, 2),
        "eps_sla": float(eps_sla),
        "eta_lambda": float(eta_lam),
        "lambda_init": float(lam_init),
        "lambda_final": round(lam_cmdp, 4),
        "lambda_trajectory": lam_trajectory,
        "checkpoint_file": ckpt_name,
        "checkpoint_sha256": sha256,
        "validation_20ep": val_summary,
        "milestones": milestones,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[CMDP-DRL seed={seed}] done in {elapsed:.1f}s | lam={lam_cmdp:.2f} | "
        f"Norm={val_summary['Normal']['j_per_completed']:.4f} ({val_summary['Normal']['violation_pct']:.2f}%) | "
        f"High={val_summary['High']['j_per_completed']:.4f} ({val_summary['High']['violation_pct']:.2f}%)",
        flush=True,
    )
    return meta


def validate_lyapunov_v(
    v_grid: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0),
    val_seeds: tuple[int, ...] = (9001, 9002),
    episodes_per_seed: int = 10,
) -> dict:
    """Validate Lyapunov-DPP V_lyap on disjoint validation seeds {9001, 9002}."""
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.accounting = EpisodeAccounting("power_time_v1")
    out = {}
    for v_val in v_grid:
        ctrl = LyapunovDPPController(n_ue=Config.N_UE, v_lyap=v_val, beta_z=4.0, eps_dpp=0.05)
        out[str(v_val)] = {}
        for st_name, cap in (("Normal", 14.0), ("Medium", 8.48769868957287), ("High", 6.326878361484239)):
            env.tran_cap_ue[:] = cap * env.duration
            rows = []
            for vs in val_seeds:
                rng = np.random.default_rng(vs)
                for ep in range(episodes_per_seed):
                    sz, dn = generate_workload(rng)
                    env.reset(sz, dn)
                    ctrl.reset_episode(env.n_ue)
                    done = False
                    while not done:
                        t = env.time_count
                        actions = np.zeros(env.n_ue, dtype=int)
                        for u in np.flatnonzero(sz[t] > 0):
                            actions[int(u)] = ctrl.select(env, int(u), capacity_override_per_sec=cap)
                        _, _, done = env.step(actions)
                        ctrl.update_virtual_queues(env)
                    rows.append(env.accounting.summarize(env, ep))
            agg = aggregate(rows)
            out[str(v_val)][st_name] = {
                "j_per_completed": round(agg["pooled_ue_energy_per_completed_task_j"], 4),
                "violation_pct": round(100.0 * agg["pooled_deadline_violation_fraction"], 2),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CMDP-DRL and validate Lyapunov-DPP.")
    parser.add_argument("--train-cmdp", action="store_true")
    parser.add_argument("--validate-lyapunov", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--eps-sla", type=float, default=0.12)
    parser.add_argument("--eta-lambda", type=float, default=0.25)
    parser.add_argument("--lambda-init", type=float, default=2.0)
    parser.add_argument("--lambda-max", type=float, default=15.0)
    args = parser.parse_args()

    if args.train_cmdp:
        out_root = ROOT / "cmdp_drl_checkpoints"
        out_root.mkdir(parents=True, exist_ok=True)
        tasks = [
            (s, args.episodes, str(out_root), args.eps_sla, args.eta_lambda, args.lambda_init, args.lambda_max)
            for s in args.seeds
        ]
        results = {}
        t0 = time.perf_counter()
        if min(args.workers, len(tasks)) == 1:
            for ta in tasks:
                m = _train_cmdp_single_seed(ta)
                results[f"seed_{m['seed']}"] = m
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
                for m in pool.map(_train_cmdp_single_seed, tasks):
                    results[f"seed_{m['seed']}"] = m
        (out_root / "training_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"=== Completed CMDP-DRL ({len(results)} seeds) in {time.perf_counter() - t0:.1f}s ===", flush=True)

    if args.validate_lyapunov:
        v_res = validate_lyapunov_v()
        out_path = ROOT / "publication" / "evidence_v3" / "lyapunov_dpp_validation.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(v_res, indent=2), encoding="utf-8")
        print(f"Saved Lyapunov-DPP validation check -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
