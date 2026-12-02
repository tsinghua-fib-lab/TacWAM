from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .saf_encoder import SAFEncoder
from .tactile_decoder import TactileDecoder


class SAFPretrainingModel(nn.Module):
    def __init__(
        self,
        e_step: SAFEncoder,
        r_tac: TactileDecoder,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        lambda_force: float = 1.0,
        lambda_resultant: float = 1.5,
        lambda_flow: float = 1.0,
    ):
        super().__init__()
        self.e_step = e_step
        self.r_tac = r_tac
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.lambda_force = float(lambda_force)
        self.lambda_resultant = float(lambda_resultant)
        self.lambda_flow = float(lambda_flow)
        self.to(device=self.device, dtype=self.torch_dtype)
        self.configure_training()

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        parameter = next(self.parameters())
        self.device = parameter.device
        self.torch_dtype = parameter.dtype
        return self

    def configure_training(self):
        self.requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.e_step.refreeze_frozen_modules()
        return self

    def training_loss(self, sample):
        rectify = sample.get("rectify")
        rectify_latent = sample.get("rectify_latent")
        if rectify is not None:
            rectify = rectify.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        if rectify_latent is not None:
            rectify_latent = rectify_latent.to(
                device=self.device, dtype=self.torch_dtype, non_blocking=True
            )
        force = sample["force"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        mesh3dflow = sample["mesh3dflow"].to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        force_resultant = sample["force_resultant"].to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        if force_resultant.shape != (force.shape[0], 12):
            raise ValueError("force_resultant must be [B,12], matching the tactile batch.")

        z_ctrl_t = self.e_step(
            rectify=rectify,
            rectify_latent=rectify_latent,
            force=force,
            mesh3dflow=mesh3dflow,
        )
        pred = self.r_tac(z_ctrl_t)

        loss_force = F.smooth_l1_loss(pred["force"].float(), force.float())
        loss_resultant = F.smooth_l1_loss(pred["force_resultant"].float(), force_resultant.float())
        loss_flow = F.smooth_l1_loss(pred["mesh3dflow"].float(), mesh3dflow.float())
        loss_total = (
            self.lambda_force * loss_force
            + self.lambda_resultant * loss_resultant
            + self.lambda_flow * loss_flow
        )
        return loss_total, {
            "loss_force": (self.lambda_force * loss_force).detach(),
            "loss_resultant": (self.lambda_resultant * loss_resultant).detach(),
            "loss_flow": (self.lambda_flow * loss_flow).detach(),
        }

    def save_checkpoint(self, path, step=None):
        torch.save(
            {
                "format_version": 2,
                "e_step": self.e_step.state_dict(),
                "r_tac": self.r_tac.state_dict(),
                "step": step,
            },
            path,
        )

    def load_checkpoint(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 2:
            raise ValueError(
                f"Expected SAF checkpoint format_version=2, got {payload.get('format_version')!r}."
            )
        self.e_step.load_state_dict(payload["e_step"], strict=True)
        self.r_tac.load_state_dict(payload["r_tac"], strict=True)
        self.configure_training()
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
