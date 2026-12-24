"""Unified Shield-in-the-Loop Co-Trained Q-Shield & 10-Seed Stress-QECO Trainer.

Implements the unified ML + IIoT algorithm (Q-Shield Co-Trained):
- Trains a 9-feature capacity-conditioned Dueling Double DQN *inside* the active
  Q-Shield causal FIFO feasibility + waste-minimization fallback + Online EWMA
  capacity-estimation loop across C_eff in [5.5, 14.5] (including dynamic
  mid-episode stress shifts and realistic capacity estimation noise).
- Stores the shield-executed action a_u*(t) and next-state feasible action mask
  F(s_{t+1}), performing feasible-set-masked Double-DQN bootstrapping so the
  learned Q-function is mathematically aligned with the runtime shield dynamics.
- Uses an SLA-adjusted efficiency reward combining UE energy, wasted energy on
  failure, deadline violation penalty, and mild delay shaping:
      r_qshield = -E_UE - beta_waste * E_wasted - beta_viol * I[viol] - 0.03 * D
- Also trains matched 10-seed Unshielded Stress-QECO baselines using the exact
  same pure-NumPy Dueling Double DQN optimizer and seeds {201..210}:
      r_stress  = -E_UE - 4.0 * I[viol] - 0.03 * D

Saves lightweight, bit-reproducible FastDuelingMLP `.npz` checkpoints with
SHA-256 hashes under `shielded_qeco_checkpoints/` and `stress_qeco_checkpoints/`.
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
from q_shield_selector import QShieldSelector, OnlineCapacityEstimator
from stress_qeco_trainer import (
    STRESS_QECO_FEATURES,
    FastDuelingMLP,
    build_stress_qeco_obs,
    generate_workload,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = [201, 202, 203, 204, 205, 206, 207, 208, 209, 210]
DEFAULT_GAMMA_IN = 0.38
DEFAULT_C_MIN = 5.5
DEFAULT_C_MAX = 14.5
DEFAULT_KAPPA_OOD = 25.0
DEFAULT_INNOVATION_SCALE = 0.25


class ShieldedNumpyD3QN:
    """Pure-NumPy Dueling Double DQN supporting feasible-set-masked bootstrapping."""

    def __init__(
        self,
        n_features: int = STRESS_QECO_FEATURES,
        n_actions: int = 3,
        hidden: int = 64,
        lr: float = 1e-3,
        gamma: float = 0.90,
        buffer_size: int = 50000,
        batch_size: int = 128,
        tau: float = 0.015,
        seed: int = 42,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_features = int(n_features)
        self.n_actions = int(n_actions)
        self.hidden = int(hidden)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.buffer_size = int(buffer_size)
        self.batch_size = int(batch_size)
        self.tau = float(tau)

        def he(r: int, c: int) -> np.ndarray:
            return (self.rng.standard_normal((r, c)) * np.sqrt(2.0 / r)).astype(np.float32)

        self.params = {
            "w1": he(n_features, hidden),
            "b1": np.zeros(hidden, dtype=np.float32),
            "w2": he(hidden, hidden),
            "b2": np.zeros(hidden, dtype=np.float32),
            "vw": he(hidden, 1) * np.float32(0.5),
            "vb": np.zeros(1, dtype=np.float32),
            "aw": he(hidden, n_actions) * np.float32(0.5),
            "ab": np.zeros(n_actions, dtype=np.float32),
        }
        self.target = {k: v.copy() for k, v in self.params.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_t = 0
        self.grad_steps = 0

        self.s_buf = np.zeros((buffer_size, n_features), dtype=np.float32)
        self.a_buf = np.zeros(buffer_size, dtype=np.int32)
        self.r_buf = np.zeros(buffer_size, dtype=np.float32)
        self.ns_buf = np.zeros((buffer_size, n_features), dtype=np.float32)
        self.d_buf = np.zeros(buffer_size, dtype=np.float32)
        self.nf_buf = np.ones((buffer_size, n_actions), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    @staticmethod
    def _forward(p: dict[str, np.ndarray], x: np.ndarray):
        z1 = x @ p["w1"] + p["b1"]
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ p["w2"] + p["b2"]
        h2 = np.maximum(z2, 0.0)
        val = h2 @ p["vw"] + p["vb"]
        adv = h2 @ p["aw"] + p["ab"]
        q = val + (adv - np.mean(adv, axis=1, keepdims=True))
        return q, (x, z1, h1, z2, h2)

    def q_values_batch(self, x: np.ndarray) -> np.ndarray:
        q, _ = self._forward(self.params, np.asarray(x, dtype=np.float32))
        return q

    def store(
        self,
        s: np.ndarray,
        a: int,
        r: float,
        ns: np.ndarray,
        done: bool,
        next_feasible_mask: np.ndarray | None = None,
    ) -> None:
        self.s_buf[self.ptr] = s
        self.a_buf[self.ptr] = a
        self.r_buf[self.ptr] = r
        self.ns_buf[self.ptr] = ns
        self.d_buf[self.ptr] = 1.0 if done else 0.0
        if next_feasible_mask is not None and np.any(next_feasible_mask > 0.5):
            self.nf_buf[self.ptr] = next_feasible_mask.astype(np.float32)
        else:
            self.nf_buf[self.ptr] = 1.0
        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def learn(self, steps: int = 1, use_feasible_mask: bool = True) -> float:
        if self.size < self.batch_size * 4:
            return 0.0
        last_loss = 0.0
        b = self.batch_size
        ar = np.arange(b)
        b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)

        for _ in range(steps):
            idx = self.rng.integers(0, self.size, size=b)
            s = self.s_buf[idx]
            a = self.a_buf[idx]
            r = self.r_buf[idx]
            ns = self.ns_buf[idx]
            d = self.d_buf[idx]
            nf = self.nf_buf[idx]

            q_next_online, _ = self._forward(self.params, ns)
            if use_feasible_mask:
                # Mask infeasible next actions out of Double-DQN argmax
                masked_q = np.where(nf > 0.5, q_next_online, np.float32(-1e9))
                best_a = np.argmax(masked_q, axis=1)
            else:
                best_a = np.argmax(q_next_online, axis=1)
            q_next_target, _ = self._forward(self.target, ns)
            y = r + (1.0 - d) * np.float32(self.gamma) * q_next_target[ar, best_a]

            q_pred, (x, z1, h1, z2, h2) = self._forward(self.params, s)
            err = q_pred[ar, a] - y
            abs_err = np.abs(err)
            loss = float(np.mean(np.where(abs_err <= 1.0, 0.5 * err * err, abs_err - 0.5)))
            d_qa = np.clip(err, -1.0, 1.0) / np.float32(b)

            dq = np.zeros_like(q_pred)
            dq[ar, a] = d_qa

            d_val = np.sum(dq, axis=1, keepdims=True)
            d_adv = dq - np.mean(dq, axis=1, keepdims=True)

            grads = {
                "vw": h2.T @ d_val,
                "vb": np.sum(d_val, axis=0),
                "aw": h2.T @ d_adv,
                "ab": np.sum(d_adv, axis=0),
            }
            dh2 = d_val @ self.params["vw"].T + d_adv @ self.params["aw"].T
            dz2 = dh2 * (z2 > 0.0)
            grads["w2"] = h1.T @ dz2
            grads["b2"] = np.sum(dz2, axis=0)

            dh1 = dz2 @ self.params["w2"].T
            dz1 = dh1 * (z1 > 0.0)
            grads["w1"] = x.T @ dz1
            grads["b1"] = np.sum(dz1, axis=0)

            gnorm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if gnorm > 5.0:
                scale = np.float32(5.0 / gnorm)
                for k in grads:
                    grads[k] *= scale

            self.adam_t += 1
            bc1 = np.float32(1.0 - b1 ** self.adam_t)
            bc2 = np.float32(1.0 - b2 ** self.adam_t)
            lr_t = np.float32(self.lr)
            for k, g in grads.items():
                self.m[k] = b1 * self.m[k] + (np.float32(1.0) - b1) * g
                self.v[k] = b2 * self.v[k] + (np.float32(1.0) - b2) * (g * g)
                m_hat = self.m[k] / bc1
                v_hat = self.v[k] / bc2
                self.params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + eps)
                self.target[k] = (
                    (np.float32(1.0) - np.float32(self.tau)) * self.target[k]
                    + np.float32(self.tau) * self.params[k]
                )

            self.grad_steps += 1
            last_loss = loss
        return last_loss

    def export_fast(self) -> FastDuelingMLP:
        return FastDuelingMLP({k: v.copy() for k, v in self.params.items()})


def make_cotrained_shield(gamma_in: float = DEFAULT_GAMMA_IN) -> QShieldSelector:
    """Canonical runtime Q-Shield configuration for Unified Co-Trained mode."""
    return QShieldSelector(
        lambda_slack=0.0,
        lambda_edge_balance=0.06,
        gamma_q=float(gamma_in),
        eta_block=0.04,
        use_q_guidance=True,
        use_stress_gate=True,
        use_waste_fallback=True,
        gate_mode="envelope",
        c_train_min=DEFAULT_C_MIN,
        c_train_max=DEFAULT_C_MAX,
        kappa_ood=DEFAULT_KAPPA_OOD,
        innovation_scale=DEFAULT_INNOVATION_SCALE,
        use_innovation_gate=True,
    )


def make_zeroretrain_shield() -> QShieldSelector:
    """Canonical runtime Q-Shield configuration for Zero-Retrain frozen QECO mode."""
    return QShieldSelector(
        lambda_slack=0.0,
        lambda_edge_balance=0.06,
        gamma_q=0.06,
        eta_block=0.04,
        use_q_guidance=True,
        use_stress_gate=True,
        use_waste_fallback=True,
        gate_mode="nominal",
        c_nom=Config.UE_TRAN_CAP,
        innovation_scale=DEFAULT_INNOVATION_SCALE,
        use_innovation_gate=True,
    )


def _evaluate_validation(
    model: FastDuelingMLP,
    *,
    shielded: bool,
    gamma_in: float = DEFAULT_GAMMA_IN,
    val_seeds: tuple[int, ...] = (9001, 9002),
    episodes_per_seed: int = 10,
    fixed_obs_cap: float | None = None,
) -> dict:
    """Evaluate a trained model on disjoint validation seeds (never test seeds)."""
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.accounting = EpisodeAccounting("power_time_v1")
    qs = make_cotrained_shield(gamma_in=gamma_in) if shielded else None

    out = {}
    for name, cap in (
        ("Normal", 14.0),
        ("Medium", 8.48769868957287),
        ("High", 6.326878361484239),
        ("Extreme_OOD", 4.5),
    ):
        env.tran_cap_ue[:] = cap * env.duration
        rows = []
        for vs in val_seeds:
            rng = np.random.default_rng(vs)
            for ep in range(episodes_per_seed):
                sz, dn = generate_workload(rng)
                env.reset(sz, dn)
                if qs is not None:
                    qs.reset_episode()
                done = False
                while not done:
                    t = env.time_count
                    actions = np.zeros(env.n_ue, dtype=int)
                    active = np.flatnonzero(sz[t] > 0)
                    if len(active) > 0:
                        obs_cap = float(fixed_obs_cap) if fixed_obs_cap is not None else cap
                        ob = np.stack([build_stress_qeco_obs(env, int(u), obs_cap) for u in active])
                        qb = model.q_values_batch(ob)
                        for i, u in enumerate(active):
                            u = int(u)
                            act = int(np.argmax(qb[i]))
                            if qs is not None:
                                act, _ = qs.select(env, u, act, q_values=qb[i])
                            actions[u] = act
                    _, _, done = env.step(actions)
                rows.append(env.accounting.summarize(env, ep))
        agg = aggregate(rows)
        out[name] = {
            "ue_energy_j": round(agg["ue_only_total_energy"]["mean_per_episode"], 3),
            "j_per_completed": round(agg["pooled_ue_energy_per_completed_task_j"], 4),
            "violation_pct": round(100.0 * agg["pooled_deadline_violation_fraction"], 2),
            "wasted_ue_pct": round(100.0 * agg["pooled_wasted_ue_energy_fraction"], 2),
            "offload_pct": round(100.0 * agg["pooled_offloaded_fraction"], 2),
        }
    return out


def train_single_seed(args_tuple) -> dict:
    """Train one seed of Q-Shield (cotrained), Stress-QECO (unshielded / unshielded_aligned), or Nominal-QECO-Fixed."""
    seed, episodes, out_root, mode, gamma_in, beta_viol, beta_waste = args_tuple
    is_shielded = (mode == "cotrained")
    use_aligned_curriculum = mode in ("cotrained", "unshielded_aligned")
    use_aligned_reward = mode in ("cotrained", "unshielded_aligned")
    is_nominal_fixed = (mode == "nominal_fixed")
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
    qs = make_cotrained_shield(gamma_in=gamma_in) if is_shielded else None
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)

    anchor_caps = [14.0, 10.0673400673, 8.48769868957287, 6.326878361484239]
    eps_start = 0.85 if is_shielded else 1.0
    eps_end = 0.05
    decay_eps = int(episodes * 0.75)
    milestones = []

    for ep in range(episodes):
        # Curriculum over [5.5, 14.5] + dynamic EWMA episodes for co-trained shield & aligned control
        u_draw = rng.random()
        use_ewma_ep = False
        shift_slot = -1
        cap_after = 14.0
        obs_noise_sigma = 0.0

        if is_nominal_fixed:
            cap = float(Config.UE_TRAN_CAP)
        elif use_aligned_curriculum and u_draw < 0.25:
            # Dynamic mid-episode stress drop / recovery tracked via live Online EWMA
            use_ewma_ep = True
            cap = float(rng.choice([14.0, 10.0673400673, 8.48769868957287]))
            cap_after = float(rng.uniform(DEFAULT_C_MIN, DEFAULT_C_MAX))
            shift_slot = int(rng.integers(25, 70))
            est.reset(initial_capacity=cap)
        elif u_draw < 0.65:
            cap = float(rng.choice(anchor_caps))
            if use_aligned_curriculum and rng.random() < 0.5:
                obs_noise_sigma = float(rng.uniform(0.02, 0.10))
        else:
            cap = float(rng.uniform(DEFAULT_C_MIN, DEFAULT_C_MAX))
            if use_aligned_curriculum and rng.random() < 0.5:
                obs_noise_sigma = float(rng.uniform(0.02, 0.10))

        env.tran_cap_ue[:] = cap * env.duration
        sizes, dens = generate_workload(rng)
        env.reset(sizes, dens)
        if qs is not None:
            qs.reset_episode()

        epsilon = max(eps_end, eps_start - (eps_start - eps_end) * (ep / max(decay_eps, 1)))
        pending = {}         # (t_arr, u) -> (obs, executed_act)
        last_key_by_ue = {}  # u -> previous (t_arr, u)
        pending_next = {}    # prev_key -> (next_obs, next_feas_mask)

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
                inn_inputs = []
                for u in active:
                    u_int = int(u)
                    if use_ewma_ep:
                        c_in = est.get_capacity(u_int)
                        inn_u = est.get_innovation(u_int)
                    elif obs_noise_sigma > 0.0:
                        c_in = float(np.clip(cur_true_cap * (1.0 + rng.normal(0.0, obs_noise_sigma)), 1.5, 25.0))
                        inn_u = abs(c_in - cur_true_cap) / max(cur_true_cap, 1.0)
                    else:
                        c_in = cur_true_cap
                        inn_u = 0.0
                    cap_inputs.append(c_in)
                    inn_inputs.append(inn_u)

                obs_batch = np.stack([
                    build_stress_qeco_obs(env, int(u), cap_inputs[i])
                    for i, u in enumerate(active)
                ])
                q_batch = agent.q_values_batch(obs_batch)

                for i, u in enumerate(active):
                    u_int = int(u)
                    obs_u = obs_batch[i]
                    c_in = cap_inputs[i]
                    inn_u = inn_inputs[i]

                    if is_shielded:
                        raw_act = int(np.argmax(q_batch[i]))
                        shield_act, dec = qs.select(
                            env,
                            u_int,
                            raw_act,
                            q_values=q_batch[i],
                            capacity_override_per_sec=c_in,
                            capacity_innovation=inn_u,
                        )
                        feas_mask = np.asarray(dec["feasible_mask"], dtype=np.float32)
                        if rng.random() < epsilon:
                            feas_actions = np.flatnonzero(feas_mask > 0.5)
                            if len(feas_actions) > 0:
                                act = int(rng.choice(feas_actions))
                            else:
                                # Keep waste-minimizing fallback even during exploration
                                act = int(shield_act)
                        else:
                            act = int(shield_act)
                    else:
                        feas_mask = np.ones(3, dtype=np.float32)
                        if rng.random() < epsilon:
                            act = int(rng.integers(0, 3))
                        else:
                            act = int(np.argmax(q_batch[i]))

                    if u_int in last_key_by_ue:
                        pending_next[last_key_by_ue[u_int]] = (obs_u, feas_mask)

                    actions[u_int] = act
                    pending[(t, u_int)] = (obs_u, act)
                    last_key_by_ue[u_int] = (t, u_int)

            _, _, done = env.step(actions)
            if use_ewma_ep:
                est.update_from_accounting(env, t)

        # Assign exact terminal physical power-time reward to every arrived task
        acc = env.accounting
        for (t_arr, u), (obs_u, act) in pending.items():
            failed = bool(env.unfinish_task[t_arr, u] != 0 or env.process_delay[t_arr, u] > env.max_delay)
            e_loc = float(acc.task_active_seconds["local"][t_arr, u] * env.ue_p_comp)
            e_tx = float(acc.task_active_seconds["tx"][t_arr, u] * env.ue_p_tran)
            tx_d = float(env.process_delay_trans[t_arr, u])
            tot_d = float(env.process_delay[t_arr, u])
            e_idle = float(max(tot_d - tx_d, 0.0) * env.duration * env.ue_p_idle) if (act > 0 and tx_d > 0) else 0.0
            e_ue = e_loc + e_tx + e_idle

            if use_aligned_reward:
                e_wasted = e_ue if failed else 0.0
                reward = -e_ue - beta_waste * e_wasted - (beta_viol if failed else 0.0) - 0.03 * tot_d
            else:
                reward = -e_ue - (4.0 if failed else 0.0) - 0.03 * tot_d

            if (t_arr, u) in pending_next:
                ns, nf_mask = pending_next[(t_arr, u)]
                is_term = False
            else:
                ns = np.zeros(STRESS_QECO_FEATURES, dtype=np.float32)
                nf_mask = np.ones(3, dtype=np.float32)
                is_term = True
            agent.store(obs_u, act, reward, ns, is_term, next_feasible_mask=nf_mask)

        loss = agent.learn(steps=35, use_feasible_mask=is_shielded)
        if (ep + 1) in (50, 100, 150, 200, episodes):
            row = acc.summarize(env, ep)
            milestones.append({
                "episode": ep + 1,
                "epsilon": round(epsilon, 4),
                "grad_steps": agent.grad_steps,
                "loss": round(loss, 5),
                "last_ue_j": round(row["ue_only_total_energy"], 2),
                "last_viol_pct": round(100.0 * row["deadline_violation_fraction"], 2),
            })
            print(
                f"  [{mode} seed={seed}] ep {ep+1}/{episodes} ({time.perf_counter()-t0:.1f}s) | loss={loss:.4f} | eps={epsilon:.2f}",
                flush=True,
            )

    fast_model = agent.export_fast()
    ckpt_names = {
        "cotrained": "qshield_cotrained.npz",
        "unshielded": "stress_qeco.npz",
        "unshielded_aligned": "stress_qeco_aligned.npz",
        "nominal_fixed": "nominal_qeco_fixed.npz",
    }
    ckpt_name = ckpt_names[mode]
    ckpt_path = out_dir / ckpt_name
    fast_model.save_npz(ckpt_path)
    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    val_summary = _evaluate_validation(
        fast_model,
        shielded=is_shielded,
        gamma_in=gamma_in,
        fixed_obs_cap=(float(Config.UE_TRAN_CAP) if is_nominal_fixed else None),
    )
    elapsed = time.perf_counter() - t0
    meta = {
        "seed": int(seed),
        "mode": mode,
        "trainer": "ShieldedNumpyD3QN",
        "train_episodes": int(episodes),
        "total_gradient_steps": int(agent.grad_steps),
        "elapsed_seconds": round(elapsed, 2),
        "n_features": STRESS_QECO_FEATURES,
        "hidden_units": 64,
        "gamma_in": float(gamma_in) if is_shielded else None,
        "reward_formula": (
            f"-E_UE - {beta_waste}*E_wasted - {beta_viol}*I[viol] - 0.03*D"
            if use_aligned_reward
            else "-E_UE - 4.0*I[viol] - 0.03*D"
        ),
        "training_envelope": [float(Config.UE_TRAN_CAP), float(Config.UE_TRAN_CAP)] if is_nominal_fixed else [DEFAULT_C_MIN, DEFAULT_C_MAX],
        "feasible_masked_bootstrap": bool(is_shielded),
        "ewma_curriculum_fraction": 0.25 if use_aligned_curriculum else 0.0,
        "checkpoint_file": ckpt_name,
        "checkpoint_sha256": sha256,
        "validation_20ep": val_summary,
        "milestones": milestones,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[{mode} seed={seed}] done in {elapsed:.1f}s | "
        f"Norm={val_summary['Normal']['j_per_completed']:.4f} ({val_summary['Normal']['violation_pct']:.2f}%) | "
        f"Med={val_summary['Medium']['j_per_completed']:.4f} ({val_summary['Medium']['violation_pct']:.2f}%) | "
        f"High={val_summary['High']['j_per_completed']:.4f} ({val_summary['High']['violation_pct']:.2f}%) | "
        f"OOD={val_summary['Extreme_OOD']['j_per_completed']:.4f} ({val_summary['Extreme_OOD']['violation_pct']:.2f}%)",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Unified Co-Trained Q-Shield, Stress-QECO, Stress-QECO-Aligned, or Nominal-QECO-Fixed.")
    parser.add_argument(
        "--mode",
        choices=["cotrained", "unshielded", "both", "unshielded_aligned", "nominal_fixed"],
        default="both",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--gamma-in", type=float, default=DEFAULT_GAMMA_IN)
    parser.add_argument("--beta-viol", type=float, default=3.5)
    parser.add_argument("--beta-waste", type=float, default=1.0)
    parser.add_argument("--calibrate-gamma", action="store_true", help="Sweep gamma_in on disjoint validation seeds after seed 201.")
    args = parser.parse_args()

    out_dirs = {
        "cotrained": "shielded_qeco_checkpoints",
        "unshielded": "stress_qeco_checkpoints",
        "unshielded_aligned": "stress_qeco_aligned_checkpoints",
        "nominal_fixed": "nominal_qeco_fixed_checkpoints",
    }
    modes = ["cotrained", "unshielded"] if args.mode == "both" else [args.mode]
    for mode in modes:
        out_root = ROOT / out_dirs[mode]
        out_root.mkdir(parents=True, exist_ok=True)
        tasks = [
            (s, args.episodes, str(out_root), mode, args.gamma_in, args.beta_viol, args.beta_waste)
            for s in args.seeds
        ]
        t0 = time.perf_counter()
        print(f"=== Training {len(tasks)} seeds for mode={mode} (episodes={args.episodes}, workers={args.workers}) ===", flush=True)
        results = {}
        if min(args.workers, len(tasks)) == 1:
            for t_arg in tasks:
                meta = train_single_seed(t_arg)
                results[f"seed_{meta['seed']}"] = meta
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
                for meta in pool.map(train_single_seed, tasks):
                    results[f"seed_{meta['seed']}"] = meta
        (out_root / "training_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"=== Completed mode={mode} ({len(results)} seeds) in {time.perf_counter() - t0:.1f}s ===", flush=True)

        if args.calibrate_gamma and mode == "cotrained":
            m0 = FastDuelingMLP.load_npz(out_root / f"seed_{args.seeds[0]}" / "qshield_cotrained.npz")
            print("\n=== Disjoint Validation Sweep for gamma_in (seeds 9001, 9002) ===", flush=True)
            for g in (0.06, 0.12, 0.18, 0.22, 0.28, 0.35, 0.45):
                v = _evaluate_validation(m0, shielded=True, gamma_in=g)
                print(
                    f"  gamma_in={g:.2f} | "
                    f"Norm: {v['Normal']['j_per_completed']:.4f} ({v['Normal']['violation_pct']:.2f}%) | "
                    f"Med: {v['Medium']['j_per_completed']:.4f} ({v['Medium']['violation_pct']:.2f}%) | "
                    f"High: {v['High']['j_per_completed']:.4f} ({v['High']['violation_pct']:.2f}%) | "
                    f"OOD: {v['Extreme_OOD']['j_per_completed']:.4f} ({v['Extreme_OOD']['violation_pct']:.2f}%)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
