from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .env import GridSpec, Gridworld
from .agents import RandomAgent
from .models import ToMNetConfig


class RandomSnapshots(Dataset):
    def __init__(self, num_agents: int, alpha: float, rng: np.random.Generator, num_past: int = 5):
        self.num_agents = num_agents
        self.alpha = alpha
        self.rng = rng
        self.num_past = num_past
        self.spec = GridSpec()

    def __len__(self) -> int:
        return self.num_agents

    def __getitem__(self, idx: int):
        agent = RandomAgent.from_dirichlet(self.alpha, seed=int(self.rng.integers(1, 1_000_000)))
        # generate N past single-step snapshots
        past_states = []
        past_actions = []
        for _ in range(self.num_past):
            env = Gridworld(self.spec)
            s0 = env.reset()
            a = agent.act(s0)
            past_states.append(s0)
            onehot = np.zeros(5, dtype=np.float32)
            onehot[a] = 1.0
            past_actions.append(onehot)
        # query: fresh env, predict first action
        env = Gridworld(self.spec)
        q = env.reset()
        target = agent.act(q)
        return (
            torch.from_numpy(np.stack(past_states)).permute(0, 3, 1, 2),  # [N, C, H, W]
            torch.from_numpy(np.stack(past_actions)),  # [N, 5]
            torch.from_numpy(q).permute(2, 0, 1),  # [C, H, W]
            torch.tensor(target, dtype=torch.long),
        )


def collate(batch):
    past_states, past_actions, queries, targets = zip(*batch)
    N = past_states[0].shape[0]
    ps = torch.stack(past_states)  # [B, N, C, H, W]
    pa = torch.stack(past_actions)  # [B, N, 5]
    q = torch.stack(queries)  # [B, C, H, W]
    t = torch.stack(targets)
    return ps, pa, q, t


@dataclass
class TrainCfg:
    alpha: float = 0.01
    num_agents: int = 2000
    num_past: int = 5
    batch_size: int = 32
    epochs: int = 2
    lr: float = 1e-3
    device: str = "cpu"


def train_and_eval(cfg: TrainCfg):
    rng = np.random.default_rng(0)
    ds = RandomSnapshots(cfg.num_agents, cfg.alpha, rng, num_past=cfg.num_past)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate)

    # state channels: walls(1)+objects(4)+agent(1)=6
    model = ToMNetConfig(state_channels=6, emb_dim=2, num_actions=5).build().to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    for epoch in range(cfg.epochs):
        model.train()
        tot_loss = 0.0
        tot_acc = 0.0
        count = 0
        for ps, pa, q, t in dl:
            ps = ps.to(cfg.device).float()
            pa = pa.to(cfg.device).float()
            q = q.to(cfg.device).float()
            t = t.to(cfg.device)
            logits, _ = model(ps, pa, q)
            loss = F.cross_entropy(logits, t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * t.size(0)
            preds = logits.argmax(dim=1)
            tot_acc += (preds == t).float().sum().item()
            count += t.size(0)
        print(f"[random] epoch {epoch+1}: loss={tot_loss/count:.3f} acc={tot_acc/count:.3f}")


def main():
    train_and_eval(TrainCfg())


if __name__ == "__main__":
    main()

