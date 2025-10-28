from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
import numpy as np

# Actions: up/down/left/right/stay
ACTIONS = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]
NUM_ACTIONS = 5


@dataclass
class GridSpec:
    width: int = 11
    height: int = 11
    num_objects: int = 4
    include_subgoal: bool = False
    max_steps: int = 31
    swap_prob: float = 0.0  # used only when include_subgoal


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    done: bool
    info: Dict


class Gridworld:
    def __init__(self, spec: GridSpec):
        self.spec = spec
        self.rng = np.random.default_rng()
        self.reset()

    def reset(self) -> np.ndarray:
        W, H = self.spec.width, self.spec.height
        self.t = 0
        self.done = False
        self.agent_pos = self._sample_empty()
        # channels: walls (1), objects (num_objects), agent (1) => K = 1 + num_objects + 1
        self.walls = np.zeros((H, W), dtype=np.int8)
        self.objects = {k: self._sample_empty() for k in range(self.spec.num_objects)}
        self.subgoal = self._sample_empty() if self.spec.include_subgoal else None
        return self._render_obs()

    def _render_obs(self) -> np.ndarray:
        W, H = self.spec.width, self.spec.height
        K = 1 + self.spec.num_objects + 1 + (1 if self.spec.include_subgoal else 0)
        obs = np.zeros((H, W, K), dtype=np.float32)
        # walls
        obs[:, :, 0] = self.walls
        # objects (only those that still exist)
        for k, pos in self.objects.items():
            y, x = pos
            obs[y, x, 1 + k] = 1.0
        # subgoal
        idx = 1 + self.spec.num_objects
        if self.spec.include_subgoal and self.subgoal is not None:
            y, x = self.subgoal
            obs[y, x, idx] = 1.0
            idx += 1
        # agent
        ay, ax = self.agent_pos
        obs[ay, ax, -1] = 1.0
        return obs

    def _sample_empty(self) -> Tuple[int, int]:
        H, W = self.spec.height, self.spec.width
        return int(self.rng.integers(0, H)), int(self.rng.integers(0, W))

    def step(self, action_idx: int) -> StepResult:
        if self.done:
            raise RuntimeError("Environment is done; call reset().")
        dy, dx = ACTIONS[action_idx]
        y, x = self.agent_pos
        ny, nx = np.clip(y + dy, 0, self.spec.height - 1), np.clip(x + dx, 0, self.spec.width - 1)
        self.agent_pos = (int(ny), int(nx))
        self.t += 1

        reward = 0.0
        done = False
        consumed: Optional[int] = None

        # check object consumption
        for k, (oy, ox) in list(self.objects.items()):
            if (oy, ox) == self.agent_pos:
                consumed = k
                reward += 1.0  # generic terminal reward for algorithmic agents; random agents ignore
                del self.objects[k]
                done = True
                break

        # subgoal effects (optional swap mechanic)
        if not done and self.spec.include_subgoal and self.subgoal == self.agent_pos:
            reward += 1.0
            if self.spec.swap_prob > 0 and self.rng.random() < self.spec.swap_prob:
                # permute object positions randomly
                keys = list(self.objects.keys())
                if len(keys) > 1:
                    positions = [self.objects[k] for k in keys]
                    self.rng.shuffle(positions)
                    for k, pos in zip(keys, positions):
                        self.objects[k] = pos

        if self.t >= self.spec.max_steps:
            done = True

        self.done = done
        info = {"consumed": consumed}
        return StepResult(self._render_obs(), reward, done, info)

