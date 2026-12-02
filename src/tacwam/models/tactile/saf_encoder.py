from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGridEncoder(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, out_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, spatial_size: Sequence[int]) -> torch.Tensor:
        x = self.net(x)
        return F.interpolate(x, size=tuple(spatial_size), mode="bilinear", align_corners=False)


class SAFEncoder(nn.Module):
    def __init__(
        self,
        tactile_vae: nn.Module,
        z_ctrl_dim: int = 128,
        rectify_latent_dim: int = 48,
        force_latent_dim: int = 32,
        flow_latent_dim: int = 32,
        fused_dim: int = 64,
    ):
        super().__init__()
        self.tactile_vae = tactile_vae
        self.z_ctrl_dim = int(z_ctrl_dim)
        self.rectify_latent_dim = int(rectify_latent_dim)
        self.force_latent_dim = int(force_latent_dim)
        self.flow_latent_dim = int(flow_latent_dim)
        self.force_encoder = ConvGridEncoder(int(force_latent_dim))
        self.flow_encoder = ConvGridEncoder(int(flow_latent_dim))

        self.side_fusion = nn.Sequential(
            nn.Conv2d(
                self.rectify_latent_dim + force_latent_dim + flow_latent_dim,
                fused_dim,
                kernel_size=1,
            ),
            nn.GELU(),
            nn.Conv2d(fused_dim, fused_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(fused_dim, fused_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.bilateral_fusion = nn.Sequential(
            nn.Conv2d(fused_dim * 2, fused_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(fused_dim, fused_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.control_refine = nn.Sequential(
            nn.Conv2d(fused_dim, fused_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.control_head = nn.Sequential(
            nn.Linear(fused_dim, z_ctrl_dim),
            nn.GELU(),
            nn.Linear(z_ctrl_dim, z_ctrl_dim),
        )

        self._freeze_tactile_vae()

    def _freeze_tactile_vae(self) -> None:
        self.tactile_vae.eval()
        self.tactile_vae.requires_grad_(False)

    def refreeze_frozen_modules(self) -> None:
        self._freeze_tactile_vae()

    @torch.no_grad()
    def _encode_rectify(self, rectify: torch.Tensor) -> torch.Tensor:
        batch, num_sides, _, height, width = rectify.shape
        x = rectify.reshape(batch * num_sides, 3, 1, height, width)
        z = self.tactile_vae.encode(x, device=x.device, tiled=False)
        if z.ndim != 5:
            raise ValueError(f"Unexpected tactile VAE latent shape: {tuple(z.shape)}")
        z = z[:, :, 0]
        return z.reshape(batch, num_sides, z.shape[1], z.shape[2], z.shape[3])

    @torch.no_grad()
    def encode_rectify(self, rectify: torch.Tensor) -> torch.Tensor:
        if rectify.ndim != 5:
            raise ValueError(f"`rectify` must be [B,2,3,H,W], got {tuple(rectify.shape)}")
        return self._encode_rectify(rectify)

    def forward(
        self,
        *,
        rectify: Optional[torch.Tensor] = None,
        rectify_latent: Optional[torch.Tensor] = None,
        force: torch.Tensor,
        mesh3dflow: torch.Tensor,
    ) -> torch.Tensor:
        if (rectify is None) == (rectify_latent is None):
            raise ValueError("Exactly one of `rectify` or `rectify_latent` must be provided.")
        if rectify is not None and rectify.ndim != 5:
            raise ValueError(f"`rectify` must be [B,2,3,H,W], got {tuple(rectify.shape)}")
        if rectify_latent is not None and rectify_latent.ndim != 5:
            raise ValueError(
                f"`rectify_latent` must be [B,2,C,H,W], got {tuple(rectify_latent.shape)}"
            )
        if force.ndim != 5 or mesh3dflow.ndim != 5:
            raise ValueError(
                f"`force`/`mesh3dflow` must be [B,2,35,20,3], got {tuple(force.shape)} and {tuple(mesh3dflow.shape)}"
            )

        if force.shape[1:] != (2, 35, 20, 3) or mesh3dflow.shape != force.shape:
            raise ValueError("force and mesh3dflow must have matching [B,2,35,20,3] layout.")
        image = rectify if rectify is not None else rectify_latent
        if image.shape[:2] != force.shape[:2]:
            raise ValueError(
                "Tactile images and fields must have matching batch and sensor dimensions."
            )
        expected_channels = 3 if rectify is not None else self.rectify_latent_dim
        if image.shape[2] != expected_channels:
            raise ValueError(f"Tactile image representation requires {expected_channels} channels.")
        self.refreeze_frozen_modules()

        if rectify_latent is None:
            rectify_latent = self._encode_rectify(rectify)
        else:
            rectify_latent = rectify_latent.to(device=force.device, dtype=force.dtype)
        batch, num_sides, _, latent_h, latent_w = rectify_latent.shape

        force_grid = force.permute(0, 1, 4, 2, 3).reshape(batch * num_sides, 3, 35, 20)
        flow_grid = mesh3dflow.permute(0, 1, 4, 2, 3).reshape(batch * num_sides, 3, 35, 20)
        force_latent = self.force_encoder(force_grid, spatial_size=(latent_h, latent_w))
        flow_latent = self.flow_encoder(flow_grid, spatial_size=(latent_h, latent_w))
        rectify_latent = rectify_latent.reshape(
            batch * num_sides, self.rectify_latent_dim, latent_h, latent_w
        )
        side_tokens = self.side_fusion(
            torch.cat([rectify_latent, force_latent, flow_latent], dim=1)
        )
        side_tokens = side_tokens.reshape(
            batch, num_sides, side_tokens.shape[1], latent_h, latent_w
        )

        fused = self.bilateral_fusion(torch.cat([side_tokens[:, 0], side_tokens[:, 1]], dim=1))
        pooled = self.control_refine(fused).mean(dim=(2, 3))
        return self.control_head(pooled)
