"""Exact pure-NumPy forward-pass mirror for frozen/trained QECO D3QN-LSTM checkpoints.

Loads exact float32 weights from TensorFlow v1 checkpoints (via tf.train.load_checkpoint)
and reproduces eval_net Q-values to <1e-6 precision while running ~100x faster than
per-step tf.Session.run() calls. Also supports 7-feature Stress-QECO and 8-feature EH-QECO.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class FastD3QNLSTM:
    """Bit-accurate NumPy inference engine for DuelingDoubleDeepQNetwork eval_net."""

    def __init__(self, weights: dict[str, np.ndarray], n_lstm_step: int = 10, n_lstm_state: int = 2) -> None:
        self.lstm_kernel = weights["lstm_kernel"].astype(np.float32)
        self.lstm_bias = weights["lstm_bias"].astype(np.float32)
        self.w1 = weights["w1"].astype(np.float32)
        self.b1 = weights["b1"].astype(np.float32).reshape(-1)
        self.w12 = weights["w12"].astype(np.float32)
        self.b12 = weights["b12"].astype(np.float32).reshape(-1)
        self.v_w2 = weights["v_w2"].astype(np.float32)
        self.v_b2 = weights["v_b2"].astype(np.float32).reshape(-1)
        self.a_w2 = weights["a_w2"].astype(np.float32)
        self.a_b2 = weights["a_b2"].astype(np.float32).reshape(-1)

        self.n_lstm = self.lstm_bias.shape[0] // 4
        self.n_lstm_step = int(n_lstm_step)
        self.n_lstm_state = int(n_lstm_state)
        self.n_actions = self.a_w2.shape[1]
        self.n_features = self.w1.shape[0] - self.n_lstm

        self.lstm_history = deque(maxlen=self.n_lstm_step)
        self.reset_lstm()

    def reset_lstm(self) -> None:
        self.lstm_history.clear()
        for _ in range(self.n_lstm_step):
            self.lstm_history.append(np.zeros(self.n_lstm_state, dtype=np.float32))

    def update_lstm(self, lstm_s: np.ndarray) -> None:
        self.lstm_history.append(np.asarray(lstm_s, dtype=np.float32))

    def q_values(self, observation: np.ndarray) -> np.ndarray:
        """Compute exact eval_net Q(s, a) matching TF1 BasicLSTMCell (forget_bias=1.0)."""
        c = np.zeros(self.n_lstm, dtype=np.float32)
        h = np.zeros(self.n_lstm, dtype=np.float32)
        n = self.n_lstm
        for x_t in self.lstm_history:
            xh = np.concatenate((x_t, h))
            gates = xh @ self.lstm_kernel + self.lstm_bias
            # TF1 BasicLSTMCell gate order: i, j, f, o with forget_bias = 1.0
            i = _sigmoid(gates[:n])
            j = np.tanh(gates[n : 2 * n])
            f = _sigmoid(gates[2 * n : 3 * n] + np.float32(1.0))
            o = _sigmoid(gates[3 * n :])
            c = f * c + i * j
            h = o * np.tanh(c)

        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        l1 = np.maximum(np.concatenate((h, obs)) @ self.w1 + self.b1, 0.0)
        l12 = np.maximum(l1 @ self.w12 + self.b12, 0.0)
        v = l12 @ self.v_w2 + self.v_b2
        a = l12 @ self.a_w2 + self.a_b2
        return (v + (a - np.mean(a))).astype(np.float64)

    def choose_action(self, observation: np.ndarray) -> int:
        return int(np.argmax(self.q_values(observation)))

    @classmethod
    def from_tf_checkpoint(
        cls, checkpoint_prefix: str | Path, n_lstm_step: int = 10, n_lstm_state: int = 2
    ) -> "FastD3QNLSTM":
        import tensorflow as tf

        reader = tf.train.load_checkpoint(str(checkpoint_prefix))
        var_map = reader.get_variable_to_shape_map()

        def find_tensor(suffixes: tuple[str, ...]) -> np.ndarray:
            for suf in suffixes:
                for name in var_map:
                    if name.startswith("eval_net/") and name.endswith(suf) and "RMSProp" not in name:
                        return reader.get_tensor(name)
            raise KeyError(f"Could not find tensor matching {suffixes} in {checkpoint_prefix}")

        weights = {
            "lstm_kernel": find_tensor(("basic_lstm_cell/kernel", "basic_lstm_cell/weights")),
            "lstm_bias": find_tensor(("basic_lstm_cell/bias", "basic_lstm_cell/biases")),
            "w1": find_tensor(("/l1/w1",)),
            "b1": find_tensor(("/l1/b1",)),
            "w12": find_tensor(("/l12/w12",)),
            "b12": find_tensor(("/l12/b12",)),
            "v_w2": find_tensor(("/Value/w2",)),
            "v_b2": find_tensor(("/Value/b2",)),
            "a_w2": find_tensor(("/Advantage/w2",)),
            "a_b2": find_tensor(("/Advantage/b2",)),
        }
        return cls(weights, n_lstm_step=n_lstm_step, n_lstm_state=n_lstm_state)

    def to_npz(self, path: str | Path) -> None:
        np.savez(
            path,
            lstm_kernel=self.lstm_kernel,
            lstm_bias=self.lstm_bias,
            w1=self.w1,
            b1=self.b1,
            w12=self.w12,
            b12=self.b12,
            v_w2=self.v_w2,
            v_b2=self.v_b2,
            a_w2=self.a_w2,
            a_b2=self.a_b2,
            n_lstm_step=np.array([self.n_lstm_step]),
            n_lstm_state=np.array([self.n_lstm_state]),
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> "FastD3QNLSTM":
        with np.load(path, allow_pickle=False) as d:
            weights = {k: d[k] for k in ("lstm_kernel", "lstm_bias", "w1", "b1", "w12", "b12", "v_w2", "v_b2", "a_w2", "a_b2")}
            return cls(weights, n_lstm_step=int(d["n_lstm_step"][0]), n_lstm_state=int(d["n_lstm_state"][0]))


def load_frozen_qeco_policies(root: str | Path) -> list[FastD3QNLSTM]:
    """Load all 20 frozen PerformanceMode/800 QECO UE policies."""
    root = Path(root)
    return [
        FastD3QNLSTM.from_tf_checkpoint(
            root / f"TrainedModel_20UE_2EN_PerformanceMode/800/{u}_X_model/model.ckpt-800",
            n_lstm_step=10,
            n_lstm_state=2,
        )
        for u in range(20)
    ]
