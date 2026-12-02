from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.register_buffer("layout_version", torch.tensor(2))
        self.seed = nn.Linear(in_dim, 64 * 7 * 5)
        self.conv = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 6, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.seed(x).reshape(x.shape[0], 64, 7, 5)
        x = F.interpolate(x, size=(35, 20), mode="bilinear", align_corners=False)
        x = self.conv(x)
        # Channels are [left_x, left_y, left_z, right_x, right_y, right_z].
        return x.reshape(x.shape[0], 2, 3, 35, 20).permute(0, 1, 3, 4, 2).contiguous()


class TactileDecoder(nn.Module):
    def __init__(self, z_ctrl_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(z_ctrl_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.force_resultant_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 12),
        )
        self.force_head = SpatialHead(hidden_dim)
        self.mesh3dflow_head = SpatialHead(hidden_dim)

    def forward(self, z_ctrl_t: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(z_ctrl_t)
        return {
            "force_resultant": self.force_resultant_head(h),
            "force": self.force_head(h),
            "mesh3dflow": self.mesh3dflow_head(h),
        }
