from collections import deque
import math
from pathlib import Path
import random
from typing import Deque, Optional, Tuple, Union
import numpy as np


ACTION_NAMES = ["STAY_ALIGN", "SHIFT_LEFT", "SHIFT_RIGHT", "SLOW_HOLD"]


class ReplayBuffer:
    def __init__(self, capacity: int = 30000):
        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.buffer.append((state.astype(np.float32), int(action), float(reward), next_state.astype(np.float32), bool(done)))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.stack(states),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.stack(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class ValueBrain:
    """
    Scores candidate path actions (0..3) and converts scores into softmax probabilities.
    Uses a target network for steadier TD(0) targets and supports save/load.
    """

    def __init__(self, state_dim: int, num_actions: int = 4, hidden_dim: int = 64, lr: float = 8e-4):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.train_steps = 0

        rng = np.random.default_rng(42)
        self.w1 = rng.normal(0.0, math.sqrt(2.0 / state_dim), (state_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = rng.normal(0.0, math.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.w3 = rng.normal(0.0, 0.01, (hidden_dim, num_actions)).astype(np.float32)
        self.b3 = np.zeros(num_actions, dtype=np.float32)

        self.sync_target_network()

    def sync_target_network(self) -> None:
        self.tw1 = self.w1.copy()
        self.tb1 = self.b1.copy()
        self.tw2 = self.w2.copy()
        self.tb2 = self.b2.copy()
        self.tw3 = self.w3.copy()
        self.tb3 = self.b3.copy()

    def save_weights(self, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w3=self.w3,
            b3=self.b3,
            state_dim=np.array([self.state_dim], dtype=np.int64),
            num_actions=np.array([self.num_actions], dtype=np.int64),
            hidden_dim=np.array([self.hidden_dim], dtype=np.int64),
        )
        return path

    def load_weights(self, filepath: Union[str, Path], strict_shape: bool = True) -> bool:
        path = Path(filepath)
        if path.suffix != ".npz" and not path.exists() and path.with_suffix(".npz").exists():
            path = path.with_suffix(".npz")
        if not path.exists():
            return False

        data = np.load(path)
        w1, b1 = data["w1"].astype(np.float32), data["b1"].astype(np.float32)
        w2, b2 = data["w2"].astype(np.float32), data["b2"].astype(np.float32)
        w3, b3 = data["w3"].astype(np.float32), data["b3"].astype(np.float32)

        if strict_shape and (
            w1.shape != self.w1.shape
            or w2.shape != self.w2.shape
            or w3.shape != self.w3.shape
            or b1.shape != self.b1.shape
            or b2.shape != self.b2.shape
            or b3.shape != self.b3.shape
        ):
            raise ValueError(
                f"Weight shape mismatch loading {path}: "
                f"expected w1={self.w1.shape}, w2={self.w2.shape}, w3={self.w3.shape}, "
                f"got w1={w1.shape}, w2={w2.shape}, w3={w3.shape}"
            )

        self.w1, self.b1 = w1, b1
        self.w2, self.b2 = w2, b2
        self.w3, self.b3 = w3, b3
        self.state_dim = int(self.w1.shape[0])
        self.hidden_dim = int(self.w1.shape[1])
        self.num_actions = int(self.w3.shape[1])
        self.sync_target_network()
        return True

    def forward(self, states: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        h1 = np.maximum(0.0, states @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)
        q_vals = h2 @ self.w3 + self.b3
        return q_vals, (states, h1, h2)

    def forward_target(self, states: np.ndarray) -> np.ndarray:
        h1 = np.maximum(0.0, states @ self.tw1 + self.tb1)
        h2 = np.maximum(0.0, h1 @ self.tw2 + self.tb2)
        return h2 @ self.tw3 + self.tb3

    def predict_values(self, state: np.ndarray) -> np.ndarray:
        q_vals, _ = self.forward(state[None, :])
        return q_vals[0]

    def softmax_probs(
        self,
        values: np.ndarray,
        temperature: float = 0.5,
        feasibility_mask: Optional[np.ndarray] = None,
        min_explore_prob: float = 0.06,
    ) -> np.ndarray:
        temp = max(1e-3, temperature)
        scaled = values / temp
        if feasibility_mask is not None:
            scaled = np.where(feasibility_mask > 0.5, scaled, -1e4)
        shifted = scaled - np.max(scaled)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps)

        # Prevent single-action collapse (like always picking SHIFT_LEFT) across feasible actions
        if feasibility_mask is not None:
            feasible = feasibility_mask > 0.5
            n_feasible = int(np.sum(feasible))
            if n_feasible > 1 and min_explore_prob > 0.0:
                floor = min(min_explore_prob, 0.25 / n_feasible)
                probs = np.where(feasible, np.maximum(probs, floor), 0.0)
                probs = probs / np.sum(probs)

        return probs

    def select_path(
        self,
        state: np.ndarray,
        temperature: float = 0.5,
        feasibility_mask: Optional[np.ndarray] = None,
        greedy: bool = False,
    ) -> Tuple[int, np.ndarray, np.ndarray]:
        values = self.predict_values(state)
        probs = self.softmax_probs(values, temperature=temperature, feasibility_mask=feasibility_mask)
        if greedy:
            action = int(np.argmax(probs))
        else:
            action = int(np.random.choice(self.num_actions, p=probs))
        return action, probs, values

    def train_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        gamma: float = 0.97,
        target_sync_every: int = 100,
    ) -> float:
        q_curr, (s_in, h1, h2) = self.forward(states)
        q_next = self.forward_target(next_states)

        max_next_v = np.max(q_next, axis=1)
        targets = rewards + gamma * (1.0 - dones) * max_next_v

        batch_size = states.shape[0]
        pred_selected = q_curr[np.arange(batch_size), actions]
        diff = pred_selected - targets
        loss = float(np.mean(diff ** 2))

        grad_q = np.zeros_like(q_curr)
        grad_q[np.arange(batch_size), actions] = (2.0 / batch_size) * diff

        grad_w3 = h2.T @ grad_q
        grad_b3 = np.sum(grad_q, axis=0)

        grad_h2 = grad_q @ self.w3.T
        grad_h2[h2 <= 0.0] = 0.0
        grad_w2 = h1.T @ grad_h2
        grad_b2 = np.sum(grad_h2, axis=0)

        grad_h1 = grad_h2 @ self.w2.T
        grad_h1[h1 <= 0.0] = 0.0
        grad_w1 = s_in.T @ grad_h1
        grad_b1 = np.sum(grad_h1, axis=0)

        for g in (grad_w1, grad_b1, grad_w2, grad_b2, grad_w3, grad_b3):
            np.clip(g, -5.0, 5.0, out=g)

        self.w1 -= self.lr * grad_w1
        self.b1 -= self.lr * grad_b1
        self.w2 -= self.lr * grad_w2
        self.b2 -= self.lr * grad_b2
        self.w3 -= self.lr * grad_w3
        self.b3 -= self.lr * grad_b3

        self.train_steps += 1
        if self.train_steps % target_sync_every == 0:
            self.sync_target_network()

        return loss