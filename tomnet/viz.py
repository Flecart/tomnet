from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

try:
    import pygame
    HAS_PYGAME = True
except Exception:
    HAS_PYGAME = False

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

COLORS = {
    "empty": (240, 240, 240),
    "wall": (40, 40, 40),
    "agent": (220, 30, 30),
    0: (255, 105, 180),  # pink
    1: (70, 130, 180),   # steel blue
    2: (34, 139, 34),    # green
    3: (255, 165, 0),    # orange
    "subgoal": (50, 50, 200),
}


def render_frame(obs: np.ndarray, scale: int = 24) -> np.ndarray:
    H, W, K = obs.shape
    img = np.full((H * scale, W * scale, 3), 240, dtype=np.uint8)
    # walls channel 0
    walls = obs[:, :, 0] > 0.5
    for y in range(H):
        for x in range(W):
            y0, y1 = y * scale, (y + 1) * scale
            x0, x1 = x * scale, (x + 1) * scale
            if walls[y, x]:
                img[y0:y1, x0:x1] = COLORS["wall"]
            # objects 1..4
            for k in range(4):
                if obs[y, x, 1 + k] > 0.5:
                    img[y0:y1, x0:x1] = COLORS[k]
            # subgoal (optional)
            if K >= 7 and obs[y, x, 1 + 4] > 0.5:  # channel after objects
                img[y0:y1, x0:x1] = COLORS["subgoal"]
            # agent last
            if obs[y, x, -1] > 0.5:
                img[y0:y1, x0:x1] = COLORS["agent"]
    return img


def show_obs_matplotlib(ax: Axes, obs: np.ndarray, scale: int = 24) -> None:
    ax.imshow(render_frame(obs, scale=scale))
    ax.axis("off")


def play_pygame(frames: Dict[int, np.ndarray], fps: int = 6, scale: int = 24) -> None:
    if not HAS_PYGAME:
        raise RuntimeError("pygame not available")
    first = next(iter(frames.values()))
    H, W, _ = first.shape
    size = (W * scale, H * scale)
    pygame.init()
    screen = pygame.display.set_mode(size)
    clock = pygame.time.Clock()
    running = True
    t = 0
    keys = sorted(frames.keys())
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        idx = keys[t % len(keys)]
        frame = render_frame(frames[idx], scale=scale)
        surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(fps)
        t += 1
    pygame.quit()
