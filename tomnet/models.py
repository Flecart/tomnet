from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3):
        super().__init__()
        p = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, padding=p)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class CharacterNetSnapshots(nn.Module):
    def __init__(self, in_ch: int, emb_dim: int = 2):
        super().__init__()
        self.trunk = nn.Sequential(
            ConvBlock(in_ch, 32),
            ConvBlock(32, 32),
            ConvBlock(32, 32),
        )
        self.head = nn.Linear(32, emb_dim)

    def forward(self, x_snapshots: torch.Tensor) -> torch.Tensor:
        # x_snapshots: [B, N, C, H, W]
        B, N, C, H, W = x_snapshots.shape
        x = x_snapshots.reshape(B * N, C, H, W)
        h = self.trunk(x)
        h = h.mean(dim=(2, 3))
        e = self.head(h)  # [B*N, emb]
        e = e.reshape(B, N, -1).sum(dim=1)
        return e  # [B, emb]


class PredictionNet(nn.Module):
    def __init__(self, in_ch: int, emb_dim: int, num_actions: int = 5):
        super().__init__()
        # spatialise embedding by tiling and concat with query state
        self.trunk = nn.Sequential(
            ConvBlock(in_ch + emb_dim, 32),
            ConvBlock(32, 32),
            ConvBlock(32, 32),
        )
        self.policy = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, num_actions),
        )

    def forward(self, query_state: torch.Tensor, e_char: torch.Tensor) -> torch.Tensor:
        # query_state: [B, C, H, W], e_char: [B, E]
        B, C, H, W = query_state.shape
        E = e_char.shape[1]
        e = e_char.view(B, E, 1, 1).expand(B, E, H, W)
        x = torch.cat([query_state, e], dim=1)
        h = self.trunk(x)
        logits = self.policy(h)
        return logits


class ToMNet(nn.Module):
    def __init__(self, state_channels: int, emb_dim: int = 2, num_actions: int = 5):
        super().__init__()
        self.char = CharacterNetSnapshots(in_ch=state_channels + 5, emb_dim=emb_dim)
        self.pred = PredictionNet(in_ch=state_channels, emb_dim=emb_dim, num_actions=num_actions)

    def forward(self, past_states: torch.Tensor, past_actions_onehot: torch.Tensor, query_state: torch.Tensor):
        # past_states: [B, N, C, H, W], past_actions_onehot: [B, N, 5]
        B, N, C, H, W = past_states.shape
        # spatialise actions
        actions_spatial = past_actions_onehot.view(B, N, 5, 1, 1).expand(B, N, 5, H, W)
        snaps = torch.cat([past_states, actions_spatial], dim=2)
        e_char = self.char(snaps)
        logits = self.pred(query_state, e_char)
        return logits, e_char


@dataclass
class ToMNetConfig:
    state_channels: int
    emb_dim: int = 2
    num_actions: int = 5

    def build(self) -> ToMNet:
        return ToMNet(self.state_channels, self.emb_dim, self.num_actions)

