from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt

from .env import GridSpec, Gridworld
from .agents import ValueIterationAgent, VIRewards
from .models import ToMNetConfig


@dataclass
class GoalAgentSpec:
    object_rewards: Tuple[float, float, float, float]
    move_cost: float = 0.01
    wall_cost: float = 0.05


class PastFullTrajDataset(Dataset):
    def __init__(self, num_agents: int, rng: np.random.Generator):
        self.num_agents = num_agents
        self.rng = rng
        self.spec = GridSpec()

    def __len__(self) -> int:
        return self.num_agents

    def _sample_rewards(self) -> Tuple[float, float, float, float]:
        r = self.rng.dirichlet(np.array([0.01, 0.01, 0.01, 0.01]))
        # make a sparse preference by normalizing
        top = int(np.argmax(r))
        pref = np.zeros(4, dtype=np.float32)
        pref[top] = 1.0
        return tuple(pref.tolist())

    def __getitem__(self, idx: int):
        # sample agent reward
        rewards = self._sample_rewards()
        vi = ValueIterationAgent(VIRewards(object_rewards=rewards))
        # past full trajectory
        env = Gridworld(self.spec)
        s = env.reset()
        traj_states = []
        traj_actions = []
        for _ in range(self.spec.max_steps):
            a = vi.act(env, s)
            traj_states.append(s)
            onehot = np.zeros(5, dtype=np.float32)
            onehot[a] = 1.0
            traj_actions.append(onehot)
            step = env.step(a)
            s = step.obs
            if step.done:
                break
        past_states = torch.from_numpy(np.stack(traj_states)).permute(0, 3, 1, 2)  # [T, C, H, W]
        past_actions = torch.from_numpy(np.stack(traj_actions))  # [T, 5]
        # query env and target first action
        env = Gridworld(self.spec)
        q = env.reset()
        target = vi.act(env, q)
        return past_states, past_actions, torch.from_numpy(q).permute(2, 0, 1), torch.tensor(target)


def collate_varlen(batch):
    # pad sequences to max T
    maxT = max(ps.shape[0] for ps, _, _, _ in batch)
    B = len(batch)
    C, H, W = batch[0][0].shape[1:]
    ps = torch.zeros(B, maxT, C, H, W)
    pa = torch.zeros(B, maxT, 5)
    mask = torch.zeros(B, maxT, dtype=torch.bool)
    q = torch.stack([b[2] for b in batch])
    t = torch.stack([b[3] for b in batch]).long()
    for i, (pst, pat, _, _) in enumerate(batch):
        T = pst.shape[0]
        ps[i, :T] = pst
        pa[i, :T] = pat
        mask[i, :T] = True
    # For the current ToMnet snapshot char net we will reduce to snapshots by sampling K points
    K = 10
    idxs = []
    for i in range(B):
        valid = torch.nonzero(mask[i]).squeeze(1)
        if valid.numel() == 0:
            idxs.append(valid)
            continue
        choice = valid[torch.randint(0, valid.numel(), (min(K, valid.numel()),))]
        idxs.append(choice)
    # build fixed N tensors
    N = max(len(ix) for ix in idxs) if idxs else 1
    ps_fixed = torch.zeros(B, N, C, H, W)
    pa_fixed = torch.zeros(B, N, 5)
    for i, ix in enumerate(idxs):
        if len(ix) == 0:
            continue
        take = ix[:N]
        pad_needed = N - take.numel()
        pad_ix = take[-1].repeat(pad_needed) if pad_needed > 0 else torch.tensor([], dtype=torch.long)
        full_ix = torch.cat([take, pad_ix]) if pad_needed > 0 else take
        ps_fixed[i] = ps[i, full_ix]
        pa_fixed[i] = pa[i, full_ix]
    return ps_fixed, pa_fixed, q, t


@dataclass
class TrainCfg:
    num_agents: int = 1000
    batch_size: int = 16
    epochs: int = 2
    lr: float = 1e-3
    device: str = "cpu"


def train_and_plot(cfg: TrainCfg):
    rng = np.random.default_rng(1)
    ds = PastFullTrajDataset(cfg.num_agents, rng)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_varlen)
    model = ToMNetConfig(state_channels=6, emb_dim=2, num_actions=5).build().to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    hist = []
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
        hist.append((tot_loss / count, tot_acc / count))
        print(f"[goals] epoch {epoch+1}: loss={tot_loss/count:.3f} acc={tot_acc/count:.3f}")

    # Simple plot
    losses, accs = zip(*hist)
    plt.figure(figsize=(5, 3))
    plt.plot(losses, label="loss")
    plt.plot(accs, label="acc")
    plt.legend()
    plt.tight_layout()
    plt.savefig("goals_training.png", dpi=150)


def main():
    train_and_plot(TrainCfg())


if __name__ == "__main__":
    main()
