"""Fast, deterministic pure-NumPy Dueling Double DQN with Adam and Huber loss.

Exports weights identical to `stress_qeco_trainer.FastDuelingMLP` (.npz format)
while avoiding TensorFlow multi-process overhead for rapid 10-seed training.
"""

from __future__ import annotations

import numpy as np
from stress_qeco_trainer import FastDuelingMLP


class NumpyDuelingDoubleDQN:
    """Two-hidden-layer Dueling Double DQN trained via exact analytical backprop + Adam."""

    def __init__(
        self,
        n_features: int,
        n_actions: int = 3,
        hidden: int = 48,
        lr: float = 1.5e-3,
        gamma: float = 0.90,
        buffer_size: int = 40000,
        batch_size: int = 128,
        tau: float = 0.02,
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

        def he(r, c):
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

    def store(self, s: np.ndarray, a: int, r: float, ns: np.ndarray, done: bool) -> None:
        self.s_buf[self.ptr] = s
        self.a_buf[self.ptr] = a
        self.r_buf[self.ptr] = r
        self.ns_buf[self.ptr] = ns
        self.d_buf[self.ptr] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def learn(self, steps: int = 1) -> float:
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

            q_next_online, _ = self._forward(self.params, ns)
            best_a = np.argmax(q_next_online, axis=1)
            q_next_target, _ = self._forward(self.target, ns)
            y = r + (1.0 - d) * np.float32(self.gamma) * q_next_target[ar, best_a]

            q_pred, (x, z1, h1, z2, h2) = self._forward(self.params, s)
            err = q_pred[ar, a] - y
            # Huber loss (delta = 1.0)
            abs_err = np.abs(err)
            loss = float(np.mean(np.where(abs_err <= 1.0, 0.5 * err * err, abs_err - 0.5)))
            d_qa = np.clip(err, -1.0, 1.0) / np.float32(b)

            dq = np.zeros_like(q_pred)
            dq[ar, a] = d_qa

            # Dueling head backprop: q = val + adv - mean(adv)
            d_val = np.sum(dq, axis=1, keepdims=True)
            d_adv = dq - np.mean(dq, axis=1, keepdims=True)

            grads = {}
            grads["vw"] = h2.T @ d_val
            grads["vb"] = np.sum(d_val, axis=0)
            grads["aw"] = h2.T @ d_adv
            grads["ab"] = np.sum(d_adv, axis=0)

            dh2 = d_val @ self.params["vw"].T + d_adv @ self.params["aw"].T
            dz2 = dh2 * (z2 > 0.0)
            grads["w2"] = h1.T @ dz2
            grads["b2"] = np.sum(dz2, axis=0)

            dh1 = dz2 @ self.params["w2"].T
            dz1 = dh1 * (z1 > 0.0)
            grads["w1"] = x.T @ dz1
            grads["b1"] = np.sum(dz1, axis=0)

            # Global norm clipping at 5.0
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
                self.target[k] = (np.float32(1.0) - np.float32(self.tau)) * self.target[k] + np.float32(self.tau) * self.params[k]

            self.grad_steps += 1
            last_loss = loss
        return last_loss

    def export_fast(self) -> FastDuelingMLP:
        return FastDuelingMLP({k: v.copy() for k, v in self.params.items()})
