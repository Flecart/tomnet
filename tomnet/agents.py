from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from .env import NUM_ACTIONS, ACTIONS, Gridworld


@dataclass
class RandomAgent:
    rng: np.random.Generator
    action_probs: np.ndarray  # shape (5,)

    @classmethod
    def from_dirichlet(cls, alpha: float, seed: int | None = None) -> "RandomAgent":
        rng = np.random.default_rng(seed)
        action_probs = rng.dirichlet(np.full(NUM_ACTIONS, alpha, dtype=np.float64)).astype(np.float32)
        return cls(rng=rng, action_probs=action_probs)

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.choice(NUM_ACTIONS, p=self.action_probs))


@dataclass
class VIRewards:
    move_cost: float = 0.01
    wall_cost: float = 0.05
    object_rewards: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


class ValueIterationAgent:
    def __init__(self, rewards: VIRewards, discount: float = 1.0, iters: int = 50):
        self.rewards = rewards
        self.discount = discount
        self.iters = iters

    def act(self, env: Gridworld, obs: np.ndarray) -> int:
        # Build state reward grid from obs: last channel is agent; preceding channels encode objects
        H, W, K = obs.shape
        obj_channels = K - 1 - 1  # minus walls and agent; subgoal channel not rewarded here
        r = np.full((H, W), -self.rewards.move_cost, dtype=np.float32)
        # walls are impassable in this simplified VI; add extra negative cost near walls if needed
        # add terminal rewards on object positions
        for k in range(4):
            rew = self.rewards.object_rewards[k]
            if rew != 0.0:
                ys, xs = np.where(obs[:, :, 1 + k] > 0.5)
                for y, x in zip(ys, xs):
                    r[y, x] = rew
        # Simple synchronous value iteration on 4-connected grid with stay
        V = np.zeros_like(r, dtype=np.float32)
        for _ in range(self.iters):
            newV = V.copy()
            for y in range(H):
                for x in range(W):
                    vals = []
                    for dy, dx in ACTIONS:
                        ny, nx = np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)
                        vals.append(r[int(ny), int(nx)] + self.discount * V[int(ny), int(nx)])
                    newV[y, x] = max(vals)
            V = newV
        # derive greedy action from current agent position in obs
        ay, ax = np.argwhere(obs[:, :, -1] > 0.5)[0]
        best_a = 0
        best_q = -1e9
        for a, (dy, dx) in enumerate(ACTIONS):
            ny, nx = np.clip(int(ay) + dy, 0, H - 1), np.clip(int(ax) + dx, 0, W - 1)
            q = r[ny, nx] + self.discount * V[ny, nx]
            if q > best_q:
                best_q = q
                best_a = a
        return best_a

