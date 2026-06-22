# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""PointNet-based ActorCritic for 3D lidar point cloud observations.

The lidar point cloud is kept in a separate observation group ("lidar") and
encoded via a lightweight PointNet into a compact latent vector before being
concatenated with proprioceptive observations and fed to the policy MLP.

Architecture:
    Point cloud (batch, num_points, 3)
           ↓
      SharedMLP (3 → 64 → 128 → 256)   per-point features
           ↓
      MaxPool over points               global feature
           ↓
      Linear(256 → latent_dim)          compact latent
           ↓
      concat with proprioception
           ↓
      policy MLP
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from typing import Any

from rsl_rl.modules import ActorCritic


class PointNetEncoder(nn.Module):
    """Lightweight PointNet encoder: per-point MLPs → max-pool → latent vector.

    Input:  (batch, num_points * 3) flattened XYZ
    Output: (batch, latent_dim)
    """

    def __init__(self, num_points: int, latent_dim: int = 128):
        super().__init__()
        self.num_points = num_points

        # Per-point shared MLP (applied as Conv1d with kernel_size=1)
        self.point_mlp = nn.Sequential(
            nn.Conv1d(3, 32, 1),
            nn.ELU(),
            nn.Conv1d(32, 64, 1),
            nn.ELU(),
            nn.Conv1d(64, 128, 1),
            nn.ELU(),
        )

        # Global feature → latent
        self.fc = nn.Sequential(
            nn.Linear(128, latent_dim),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode flattened point cloud to latent vector.

        Args:
            x: (batch, num_points * 3) flattened XYZ coordinates.

        Returns:
            (batch, latent_dim) latent vector.
        """
        batch = x.shape[0]
        # Reshape to (batch, num_points, 3) then transpose to (batch, 3, num_points)
        x = x.view(batch, self.num_points, 3).transpose(1, 2)
        # Per-point features: (batch, 256, num_points)
        x = self.point_mlp(x)
        # Max-pool over points: (batch, 256)
        x = x.max(dim=-1)[0]
        # Project to latent: (batch, latent_dim)
        return self.fc(x)


class PointNetActorCritic(ActorCritic):
    """ActorCritic with PointNet-encoded lidar point cloud observations.

    The lidar point cloud lives in a dedicated observation group. This class
    encodes it via PointNet into a compact latent, then concatenates with
    proprioceptive observations before the standard actor/critic MLPs.

    Extra kwargs consumed (not passed to parent):
        lidar_group_name: Name of the lidar obs group in the TensorDict. Default: "lidar".
        lidar_num_points: Number of 3D points (rays). Default: 2880.
        lidar_latent_dim: Dimension of the PointNet output latent. Default: 128.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        lidar_group_name: str = "lidar",
        lidar_num_points: int = 2880,
        lidar_latent_dim: int = 128,
        **kwargs: dict[str, Any],
    ):
        self._lidar_group_name = lidar_group_name
        self._lidar_latent_dim = lidar_latent_dim

        # Derive actual num_points from observation shape instead of config
        lidar_obs_dim = obs[lidar_group_name].shape[-1]
        self._lidar_num_points = lidar_obs_dim // 3

        # Build fake obs where lidar is replaced by its latent dim so the
        # parent ActorCritic creates MLPs with the correct input size.
        fake_obs = TensorDict({}, batch_size=obs.batch_size)
        for key in obs.keys():
            if key == lidar_group_name:
                # Replace (batch, num_points*3) with (batch, latent_dim)
                fake_obs[key] = torch.zeros(
                    *obs.batch_size, lidar_latent_dim, device=obs[key].device
                )
            else:
                fake_obs[key] = obs[key]

        # Parent builds actor/critic MLPs with input = proprio_dim + latent_dim
        super().__init__(fake_obs, obs_groups, num_actions, **kwargs)

        # Create PointNet encoder (shared between actor and critic)
        self.pointnet_encoder = PointNetEncoder(self._lidar_num_points, lidar_latent_dim)
        print(
            f"PointNet encoder: {self._lidar_num_points} points × 3 → {lidar_latent_dim}-d latent"
        )

    def _encode_obs(self, obs: TensorDict, group_key: str) -> torch.Tensor:
        """Encode observations for a given group, applying PointNet to lidar."""
        parts = []
        for group_name in self.obs_groups[group_key]:
            if group_name == self._lidar_group_name:
                parts.append(self.pointnet_encoder(obs[group_name]))
            else:
                parts.append(obs[group_name])
        return torch.cat(parts, dim=-1)

    def get_actor_obs(self, obs: TensorDict) -> torch.Tensor:
        return self._encode_obs(obs, "policy")

    def get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        return self._encode_obs(obs, "critic")
