from __future__ import annotations

from .experiments_random import main as run_random
from .experiments_goals import main as run_goals
from .env import GridSpec, Gridworld
from .agents import RandomAgent
from .viz import play_pygame, show_obs_matplotlib, HAS_PYGAME
import numpy as np
import matplotlib.pyplot as plt


def demo_playout():
    env = Gridworld(GridSpec(include_subgoal=True, swap_prob=0.1, max_steps=40))
    agent = RandomAgent.from_dirichlet(alpha=0.5)
    frames = {}
    s = env.reset()
    frames[0] = s
    t = 0
    while True:
        a = agent.act(s)
        step = env.step(a)
        t += 1
        frames[t] = step.obs
        s = step.obs
        if step.done or t >= 40:
            break
    if HAS_PYGAME:
        try:
            play_pygame(frames, fps=6, scale=32)
        except Exception:
            pass
    else:
        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        show_obs_matplotlib(ax, frames[t], scale=24)
        plt.tight_layout()
        plt.savefig("demo_final_frame.png", dpi=150)


def main():
    print("Running ToMnet experiments...")
    run_random()
    run_goals()
    print("Showing a short playout demo...")
    demo_playout()
    print("Done.")


if __name__ == "__main__":
    main()
