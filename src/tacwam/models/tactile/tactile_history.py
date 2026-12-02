from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class TactileHistoryEncoderOutput:
    history_global: torch.Tensor
    aux_preds: dict[str, torch.Tensor]


class TemporalConvBlock(nn.Module):
    def __init__(self, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"`kernel_size` must be a positive odd integer, got {kernel_size}")
        self.norm = nn.LayerNorm(hidden_dim)
        self.depthwise_conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_dim,
        )
        self.pointwise = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.depthwise_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.pointwise(torch.nn.functional.silu(x))
        return x + residual


class TactileHistoryEncoder(nn.Module):
    """Summarize a fixed window of SAF latents into chunk-level context."""

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 256,
        history_global_dim: int = 256,
        num_layers: int = 3,
        conv_kernel_size: int = 3,
        contact_event_dim: int = 6,
    ):
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"`num_layers` must be > 0, got {num_layers}")
        if contact_event_dim != 6:
            raise ValueError(f"`contact_event_dim` must be 6, got {contact_event_dim}")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.history_global_dim = int(history_global_dim)
        self.num_layers = int(num_layers)
        self.contact_event_dim = int(contact_event_dim)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.layers = nn.ModuleList(
            [TemporalConvBlock(hidden_dim, kernel_size=conv_kernel_size) for _ in range(num_layers)]
        )
        self.sequence_norm = nn.LayerNorm(hidden_dim)
        pooled_dim = hidden_dim * 4
        self.global_mlp = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, history_global_dim),
        )
        self.contact_event_head = nn.Linear(history_global_dim, contact_event_dim)

    def forward(self, step_embeddings: torch.Tensor) -> TactileHistoryEncoderOutput:
        if step_embeddings.ndim != 3:
            raise ValueError(
                f"`step_embeddings` must be [B, T, D], got {tuple(step_embeddings.shape)}"
            )
        if step_embeddings.shape[-1] != self.input_dim:
            raise ValueError(
                f"`step_embeddings` last dim must be {self.input_dim}, got {step_embeddings.shape[-1]}"
            )
        if step_embeddings.shape[1] <= 0:
            raise ValueError("`step_embeddings` must contain at least one timestep.")
        x = self.input_proj(step_embeddings)
        for layer in self.layers:
            x = layer(x)
        hidden_sequence = self.sequence_norm(x)
        pooled = torch.cat(
            [
                hidden_sequence[:, -1],
                hidden_sequence.mean(dim=1),
                hidden_sequence.max(dim=1).values,
                hidden_sequence.std(dim=1, unbiased=False),
            ],
            dim=-1,
        )
        history_global = self.global_mlp(pooled)
        aux_preds = {"contact_event": self.contact_event_head(history_global)}
        return TactileHistoryEncoderOutput(history_global=history_global, aux_preds=aux_preds)
