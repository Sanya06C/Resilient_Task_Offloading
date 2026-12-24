"""Capacity-conditioned, stress-trained Dueling Double DQN (Stress-QECO) baseline.

Addresses the key baseline requirement: trains a fresh D3QN policy from scratch
across the full network-stress spectrum (C_eff in [5.5, 14.5]) with effective
transmission capacity, task computation density, and corrected causal queue
observations explicitly provided in the state space, optimizing exact power-time
UE energy plus deadline compliance.

Saves lightweight NumPy weight archives (.npz) and training audit JSONs under
`stress_qeco_checkpoints/` for fast, bit-reproducible multi-seed evaluation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting, aggregate


STRESS_QECO_FEATURES = 9


def build_stress_qeco_obs(env: MEC, ue: int, capacity_per_sec: float) -> np.ndarray:
    """Construct 9-feature capacity-aware, bug-corrected causal observation for UE u."""
    t = env.time_count
    size = float(env.arrive_task_size[t, ue])
    if size <= 0.0:
        return np.zeros(STRESS_QECO_FEATURES, dtype=np.float32)
    dens = float(env.arrive_task_dens[t, ue])
    acc = env.accounting
    loc_rem = max(float(acc.predicted_local_finish[ue] - t + 1), 0.0) / float(env.max_delay)
    tx_rem = max(float(acc.predicted_tx_finish[ue] - t + 1), 0.0) / float(env.max_delay)
    edge_b = env.b_edge_comp[ue] / 20.0
    edge_m = env.edge_ue_m / float(max(env.n_ue, 1))
    return np.array(
        [
            size / float(Config.TASK_MAX_SIZE),
            dens / float(max(Config.TASK_COMP_DENS)),
            min(loc_rem, 1.5),
            min(tx_rem, 1.5),
            float(min(edge_b[0], 2.0)),
            float(min(edge_b[1], 2.0)),
            float(edge_m[0]),
            float(edge_m[1]),
            float(capacity_per_sec / Config.UE_TRAN_CAP),
        ],
        dtype=np.float32,
    )


class FastDuelingMLP:
    """Pure-NumPy inference mirror for trained Stress-QECO / EH-QECO v3 Dueling DQN."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.w1 = weights["w1"].astype(np.float32)
        self.b1 = weights["b1"].astype(np.float32)
        self.w2 = weights["w2"].astype(np.float32)
        self.b2 = weights["b2"].astype(np.float32)
        self.vw = weights["vw"].astype(np.float32)
        self.vb = weights["vb"].astype(np.float32)
        self.aw = weights["aw"].astype(np.float32)
        self.ab = weights["ab"].astype(np.float32)
        self.n_features = int(self.w1.shape[0])
        self.n_actions = int(self.aw.shape[1])

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        h1 = np.maximum(x @ self.w1 + self.b1, 0.0)
        h2 = np.maximum(h1 @ self.w2 + self.b2, 0.0)
        v = h2 @ self.vw + self.vb
        a = h2 @ self.aw + self.ab
        return (v + (a - np.mean(a))).astype(np.float64)

    def q_values_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_batch, dtype=np.float32)
        h1 = np.maximum(x @ self.w1 + self.b1, 0.0)
        h2 = np.maximum(h1 @ self.w2 + self.b2, 0.0)
        v = h2 @ self.vw + self.vb
        a = h2 @ self.aw + self.ab
        return (v + (a - np.mean(a, axis=1, keepdims=True))).astype(np.float64)

    def choose_action(self, obs: np.ndarray) -> int:
        return int(np.argmax(self.q_values(obs)))

    def save_npz(self, path: str | Path) -> None:
        np.savez(
            path,
            w1=self.w1, b1=self.b1,
            w2=self.w2, b2=self.b2,
            vw=self.vw, vb=self.vb,
            aw=self.aw, ab=self.ab,
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "FastDuelingMLP":
        with np.load(path, allow_pickle=False) as d:
            return cls({k: d[k] for k in ("w1", "b1", "w2", "b2", "vw", "vb", "aw", "ab")})


class TF2DuelingDoubleDQN:
    """Fast TensorFlow 2 Dueling Double DQN trainer exporting exact FastDuelingMLP weights."""

    def __init__(
        self,
        n_features: int,
        n_actions: int = 3,
        hidden: int = 64,
        lr: float = 1e-3,
        gamma: float = 0.90,
        buffer_size: int = 40000,
        batch_size: int = 128,
        tau: float = 0.01,
        seed: int = 42,
    ) -> None:
        import tensorflow as tf

        tf.random.set_seed(seed)
        self.tf = tf
        self.n_features = n_features
        self.n_actions = n_actions
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.tau = float(tau)
        self.buffer_size = int(buffer_size)

        self.online = self._build_model(n_features, n_actions, hidden)
        self.target = self._build_model(n_features, n_actions, hidden)
        self.target.set_weights(self.online.get_weights())
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        self.loss_fn = tf.keras.losses.Huber()

        self.s_buf = np.zeros((buffer_size, n_features), dtype=np.float32)
        self.a_buf = np.zeros(buffer_size, dtype=np.int32)
        self.r_buf = np.zeros(buffer_size, dtype=np.float32)
        self.ns_buf = np.zeros((buffer_size, n_features), dtype=np.float32)
        self.d_buf = np.zeros(buffer_size, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.grad_steps = 0

        @tf.function
        def _train_step(s, a, r, ns, done):
            q_next_online = self.online(ns, training=False)
            best_a = tf.argmax(q_next_online, axis=1, output_type=tf.int32)
            q_next_target = self.target(ns, training=False)
            idx = tf.stack([tf.range(tf.shape(best_a)[0]), best_a], axis=1)
            max_q_next = tf.gather_nd(q_next_target, idx)
            y = r + (1.0 - done) * self.gamma * max_q_next

            with tf.GradientTape() as tape:
                q_pred = self.online(s, training=True)
                act_idx = tf.stack([tf.range(tf.shape(a)[0]), a], axis=1)
                q_a = tf.gather_nd(q_pred, act_idx)
                loss = self.loss_fn(y, q_a)
            grads = tape.gradient(loss, self.online.trainable_variables)
            grads = [tf.clip_by_norm(g, 5.0) for g in grads]
            self.optimizer.apply_gradients(zip(grads, self.online.trainable_variables))

            for tw, ow in zip(self.target.trainable_variables, self.online.trainable_variables):
                tw.assign((1.0 - self.tau) * tw + self.tau * ow)
            return loss

        self._train_step = _train_step

    def _build_model(self, n_features: int, n_actions: int, hidden: int):
        tf = self.tf
        inp = tf.keras.Input(shape=(n_features,), dtype=tf.float32)
        h1 = tf.keras.layers.Dense(hidden, activation="relu", name="d1")(inp)
        h2 = tf.keras.layers.Dense(hidden, activation="relu", name="d2")(h1)
        val = tf.keras.layers.Dense(1, name="val")(h2)
        adv = tf.keras.layers.Dense(n_actions, name="adv")(h2)
        q = val + (adv - tf.keras.ops.mean(adv, axis=1, keepdims=True))
        return tf.keras.Model(inputs=inp, outputs=q)

    def store(self, s: np.ndarray, a: int, r: float, ns: np.ndarray, done: bool) -> None:
        self.s_buf[self.ptr] = s
        self.a_buf[self.ptr] = a
        self.r_buf[self.ptr] = r
        self.ns_buf[self.ptr] = ns
        self.d_buf[self.ptr] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def export_fast(self) -> FastDuelingMLP:
        w1, b1 = self.online.get_layer("d1").get_weights()
        w2, b2 = self.online.get_layer("d2").get_weights()
        vw, vb = self.online.get_layer("val").get_weights()
        aw, ab = self.online.get_layer("adv").get_weights()
        return FastDuelingMLP({"w1": w1, "b1": b1, "w2": w2, "b2": b2, "vw": vw, "vb": vb, "aw": aw, "ab": ab})

    def learn(self, rng: np.random.Generator, steps: int = 1) -> float:
        if self.size < self.batch_size * 4:
            return 0.0
        last_loss = 0.0
        for _ in range(steps):
            idx = rng.integers(0, self.size, size=self.batch_size)
            loss = self._train_step(
                self.s_buf[idx], self.a_buf[idx], self.r_buf[idx], self.ns_buf[idx], self.d_buf[idx]
            )
            last_loss = float(loss.numpy())
            self.grad_steps += 1
        return last_loss


def generate_workload(rng: np.random.Generator, n_time: int = Config.N_TIME, n_ue: int = Config.N_UE,
                      max_delay: int = Config.MAX_DELAY, arrive_prob: float = Config.TASK_ARRIVE_PROB):
    sizes = rng.uniform(Config.TASK_MIN_SIZE, Config.TASK_MAX_SIZE, size=(n_time, n_ue))
    sizes *= rng.random((n_time, n_ue)) < arrive_prob
    sizes[-max_delay:, :] = 0.0
    dens = np.zeros_like(sizes)
    dens[sizes > 0] = rng.choice(Config.TASK_COMP_DENS, size=int(np.count_nonzero(sizes)))
    return sizes, dens


def train_single_seed(args_tuple) -> dict:
    seed, episodes, out_root = args_tuple
    out_dir = Path(out_root) / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    agent = TF2DuelingDoubleDQN(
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

    # Curriculum: mixture of exact profile capacities + continuous coverage [5.5, 14.5]
    anchor_caps = [14.0, 10.07, 8.48769868957287, 6.326878361484239]
    eps_start, eps_end = 1.0, 0.05
    decay_eps = int(episodes * 0.75)
    milestones = []

    for ep in range(episodes):
        if rng.random() < 0.5:
            cap = float(rng.choice(anchor_caps))
        else:
            cap = float(rng.uniform(5.5, 14.5))
        env.tran_cap_ue[:] = cap * env.duration
        sizes, dens = generate_workload(rng)
        env.reset(sizes, dens)

        epsilon = max(eps_end, eps_start - (eps_start - eps_end) * (ep / max(decay_eps, 1)))
        fast_policy = agent.export_fast()

        # Track pending arrived tasks per UE for exact terminal reward credit assignment.
        pending = {}  # (t_arr, ue) -> (obs, action)
        last_obs_by_ue = {}  # ue -> last obs seen (for next-state linkage)
        pending_next = {}  # (t_arr, ue) -> next_obs when next task arrives at same UE

        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sizes[t] > 0)
            if len(active) > 0:
                obs_batch = np.stack([build_stress_qeco_obs(env, int(u), cap) for u in active])
                q_batch = fast_policy.q_values_batch(obs_batch)
                for idx_u, u in enumerate(active):
                    u = int(u)
                    obs_u = obs_batch[idx_u]
                    if u in last_obs_by_ue:
                        prev_key = last_obs_by_ue[u]
                        pending_next[prev_key] = obs_u
                    if rng.random() < epsilon:
                        act = int(rng.integers(0, 3))
                    else:
                        act = int(np.argmax(q_batch[idx_u]))
                    actions[u] = act
                    pending[(t, u)] = (obs_u, act)
                    last_obs_by_ue[u] = (t, u)

            _, _, done = env.step(actions)

        # Assign exact terminal power-time reward to every arrived task in the episode.
        acc = env.accounting
        for (t_arr, u), (obs_u, act) in pending.items():
            failed = bool(env.unfinish_task[t_arr, u] != 0 or env.process_delay[t_arr, u] > env.max_delay)
            e_loc = float(acc.task_active_seconds["local"][t_arr, u] * env.ue_p_comp)
            e_tx = float(acc.task_active_seconds["tx"][t_arr, u] * env.ue_p_tran)
            tx_d = float(env.process_delay_trans[t_arr, u])
            tot_d = float(env.process_delay[t_arr, u])
            e_idle = float(max(tot_d - tx_d, 0.0) * env.duration * env.ue_p_idle) if (act > 0 and tx_d > 0) else 0.0
            e_ue = e_loc + e_tx + e_idle

            # Exact physical reward: minimize UE energy + strong deadline SLA penalty + mild latency shaping.
            reward = -e_ue - (4.0 if failed else 0.0) - 0.03 * tot_d
            if (t_arr, u) in pending_next:
                ns = pending_next[(t_arr, u)]
                is_term = False
            else:
                ns = np.zeros(STRESS_QECO_FEATURES, dtype=np.float32)
                is_term = True
            agent.store(obs_u, act, reward, ns, is_term)

        loss = agent.learn(rng, steps=35)

        if (ep + 1) % 50 == 0 or ep == episodes - 1:
            row = acc.summarize(env, ep)
            milestones.append({
                "episode": ep + 1,
                "epsilon": round(float(epsilon), 4),
                "grad_steps": agent.grad_steps,
                "loss": round(loss, 5),
                "last_cap": round(cap, 3),
                "last_ue_j": round(row["ue_only_total_energy"], 2),
                "last_viol_pct": round(100.0 * row["deadline_violation_fraction"], 2),
            })
            print(
                f"[Stress-QECO seed={seed}] ep {ep+1}/{episodes} | steps={agent.grad_steps} "
                f"| eps={epsilon:.3f} | loss={loss:.4f} | cap={cap:.2f} "
                f"| UE={row['ue_only_total_energy']:.1f}J | viol={100*row['deadline_violation_fraction']:.1f}%",
                flush=True,
            )

    final_policy = agent.export_fast()
    ckpt_path = out_dir / "stress_qeco.npz"
    final_policy.save_npz(ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # Quick internal validation across Normal, Medium, High on fixed val seed 9999
    val_rng = np.random.default_rng(9999)
    val_workloads = [generate_workload(val_rng) for _ in range(10)]
    val_summary = {}
    for name, cap in (("Normal", 14.0), ("Medium", 8.48769868957287), ("High", 6.326878361484239)):
        env.tran_cap_ue[:] = cap * env.duration
        vrows = []
        for idx, (sz, dn) in enumerate(val_workloads):
            env.reset(sz.copy(), dn.copy())
            done = False
            while not done:
                t = env.time_count
                actions = np.zeros(env.n_ue, dtype=int)
                active = np.flatnonzero(sz[t] > 0)
                if len(active) > 0:
                    ob = np.stack([build_stress_qeco_obs(env, int(u), cap) for u in active])
                    qb = final_policy.q_values_batch(ob)
                    for i, u in enumerate(active):
                        actions[int(u)] = int(np.argmax(qb[i]))
                _, _, done = env.step(actions)
            vrows.append(env.accounting.summarize(env, idx))
        agg = aggregate(vrows)
        val_summary[name] = {
            "ue_energy_j": round(agg["ue_only_total_energy"]["mean_per_episode"], 3),
            "j_per_completed": round(agg["pooled_ue_energy_per_completed_task_j"], 4),
            "violation_pct": round(100.0 * agg["pooled_deadline_violation_fraction"], 2),
            "offload_pct": round(100.0 * agg["pooled_offloaded_fraction"], 2),
        }

    meta = {
        "seed": seed,
        "train_episodes": episodes,
        "total_gradient_steps": agent.grad_steps,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_features": STRESS_QECO_FEATURES,
        "checkpoint_file": str(ckpt_path.name),
        "checkpoint_sha256": ckpt_sha,
        "validation_10ep": val_summary,
        "milestones": milestones,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Stress-QECO seed={seed}] DONE in {meta['elapsed_seconds']}s | val={val_summary}", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[201, 202, 203, 204, 205])
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "stress_qeco_checkpoints")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tasks = [(s, args.episodes, str(args.output)) for s in args.seeds]
    results = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for meta in pool.map(train_single_seed, tasks):
            results[f"seed_{meta['seed']}"] = meta

    summary_path = args.output / "training_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nAll {len(args.seeds)} Stress-QECO seeds trained in {time.perf_counter()-t0:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
