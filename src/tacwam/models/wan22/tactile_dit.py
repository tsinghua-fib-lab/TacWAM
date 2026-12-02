import os
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
from tacwam.utils.logging_config import get_logger
from .helpers.gradient import gradient_checkpoint_forward
from .wan_video_dit import DiTBlock, precompute_freqs_cis, sinusoidal_embedding_1d

logger = get_logger(__name__)


class TactileHead(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int, eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.proj = nn.Linear(hidden_dim, out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, hidden_dim) / hidden_dim**0.5)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.modulation.to(dtype=t.dtype, device=t.device) + t.unsqueeze(1)).chunk(
            2, dim=1
        )
        shift = shift.squeeze(1)
        scale = scale.squeeze(1)
        x = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.proj(x)


class TactileDiT(nn.Module):
    TACTILE_BACKBONE_SKIP_PREFIXES = ("tactile_future_tokenizer.", "history_global_proj.", "head.")
    TACTILE_BACKBONE_META_KEYS = (
        "hidden_dim",
        "ffn_dim",
        "num_layers",
        "num_heads",
        "attn_head_dim",
        "text_dim",
        "freq_dim",
        "eps",
    )

    def __init__(
        self,
        hidden_dim: int,
        tactile_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        history_global_dim: int | None = None,
        use_gradient_checkpointing: bool = False,
        max_seq_len: int = 4096,
    ):
        super().__init__()
        if history_global_dim is None:
            raise ValueError("history_global_dim is required")
        self.hidden_dim = hidden_dim
        self.tactile_dim = tactile_dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.history_global_dim = history_global_dim
        self.max_seq_len = int(max_seq_len)
        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}")
        self.tactile_future_tokenizer = nn.Sequential(
            nn.Linear(tactile_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6))
        self.history_global_proj = nn.Sequential(
            nn.Linear(history_global_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 6),
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = TactileHead(hidden_dim=hidden_dim, out_dim=tactile_dim, eps=eps)
        self.freqs = precompute_freqs_cis(attn_head_dim, end=self.max_seq_len)
        self.use_gradient_checkpointing = use_gradient_checkpointing

    @classmethod
    def backbone_key_set(cls, keys) -> set[str]:
        return {
            key
            for key in keys
            if not any((key.startswith(prefix) for prefix in cls.TACTILE_BACKBONE_SKIP_PREFIXES))
        }

    @classmethod
    def from_pretrained(
        cls,
        tactile_dit_config: dict[str, Any],
        tactile_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "TactileDiT":
        if tactile_dit_config is None:
            raise ValueError("`tactile_dit_config` is required for TactileDiT.from_pretrained().")
        tactile_dit_config = dict(tactile_dit_config)
        if skip_dit_load_from_pretrain:
            logger.info("Constructing tactile expert architecture.")
            return cls(**tactile_dit_config).to(device=device, dtype=torch_dtype)
        if not tactile_dit_pretrained_path:
            logger.info(
                "No `tactile_dit_pretrained_path` provided, initializing TactileDiT with random weights."
            )
            return cls(**tactile_dit_config).to(device=device, dtype=torch_dtype)
        from pathlib import Path

        p = Path(tactile_dit_pretrained_path).expanduser().resolve()
        tactile_dit_pretrained_path = str(p)
        if not os.path.isfile(tactile_dit_pretrained_path):
            raise FileNotFoundError(
                f"`tactile_dit_pretrained_path` does not exist: {tactile_dit_pretrained_path}"
            )
        tactile_cfg = dict(tactile_dit_config)
        tactile_expert = cls(**tactile_cfg).to(device=device, dtype=torch_dtype)
        tactile_state = tactile_expert.state_dict()
        expected_backbone_keys = cls.backbone_key_set(tactile_state.keys())
        payload = torch.load(tactile_dit_pretrained_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(
                f"Invalid tactile backbone payload type from {tactile_dit_pretrained_path}: {type(payload)}"
            )
        meta = payload.get("meta")
        backbone_state_dict = payload.get("backbone_state_dict")
        if not isinstance(meta, dict) or not isinstance(backbone_state_dict, dict):
            raise ValueError(
                f"Invalid tactile backbone payload from {tactile_dit_pretrained_path}: missing meta/backbone_state_dict."
            )
        expected_meta = {
            "hidden_dim": int(tactile_cfg["hidden_dim"]),
            "ffn_dim": int(tactile_cfg["ffn_dim"]),
            "num_layers": int(tactile_cfg["num_layers"]),
            "num_heads": int(tactile_cfg["num_heads"]),
            "attn_head_dim": int(tactile_cfg["attn_head_dim"]),
            "text_dim": int(tactile_cfg["text_dim"]),
            "freq_dim": int(tactile_cfg["freq_dim"]),
            "eps": float(tactile_cfg["eps"]),
        }
        for key in cls.TACTILE_BACKBONE_META_KEYS:
            if key not in meta:
                raise ValueError(f"`meta.{key}` missing in {tactile_dit_pretrained_path}")
            expected_value = expected_meta[key]
            got_value = meta[key]
            if key == "eps":
                if abs(float(got_value) - float(expected_value)) > 1e-12:
                    raise ValueError(
                        f"`meta.{key}` mismatch in {tactile_dit_pretrained_path}: expected {expected_value}, got {got_value}"
                    )
            elif int(got_value) != int(expected_value):
                raise ValueError(
                    f"`meta.{key}` mismatch in {tactile_dit_pretrained_path}: expected {expected_value}, got {got_value}"
                )
        provided_backbone_keys = cls.backbone_key_set(backbone_state_dict.keys())
        missing_keys = sorted(expected_backbone_keys - provided_backbone_keys)
        unexpected_keys = sorted(provided_backbone_keys - expected_backbone_keys)
        if missing_keys or unexpected_keys:
            raise ValueError(
                f"Tactile backbone key mismatch in payload. missing={missing_keys[:10]}{('...' if len(missing_keys) > 10 else '')}, unexpected={unexpected_keys[:10]}{('...' if len(unexpected_keys) > 10 else '')}"
            )
        merged_state = dict(tactile_state)
        for key in expected_backbone_keys:
            value = backbone_state_dict[key]
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    f"`backbone_state_dict[{key}]` must be torch.Tensor in {tactile_dit_pretrained_path}, got {type(value)}"
                )
            target = merged_state[key]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"Shape mismatch for `{key}` in {tactile_dit_pretrained_path}: expected {tuple(target.shape)}, got {tuple(value.shape)}"
                )
            merged_state[key] = value.to(device=target.device, dtype=target.dtype)
        tactile_expert.load_state_dict(merged_state, strict=True)
        logger.info(
            "Loaded TactileDiT backbone from %s (keys=%d; random_kept_prefixes=%s).",
            tactile_dit_pretrained_path,
            len(expected_backbone_keys),
            list(cls.TACTILE_BACKBONE_SKIP_PREFIXES),
        )
        return tactile_expert.to(device=device, dtype=torch_dtype)

    @staticmethod
    def build_internal_attention_mask(future_len: int, device: torch.device) -> torch.Tensor:
        future_len = int(future_len)
        mask = torch.ones((future_len, future_len), dtype=torch.bool, device=device)
        if future_len > 0:
            mask[0, 1:] = False
        return mask

    def pre_dit(
        self,
        tactile_future_tokens: torch.Tensor,
        tactile_history_global: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if tactile_future_tokens.ndim != 3:
            raise ValueError(
                f"`tactile_future_tokens` must be 3D [B, T, D], got shape {tuple(tactile_future_tokens.shape)}"
            )
        if tactile_future_tokens.shape[2] != self.tactile_dim:
            raise ValueError(
                f"`tactile_future_tokens` last dim must be {self.tactile_dim}, got {tactile_future_tokens.shape[2]}"
            )
        if tactile_history_global.ndim != 2:
            raise ValueError(
                f"`tactile_history_global` must be 2D [B, D], got shape {tuple(tactile_history_global.shape)}"
            )
        if tactile_history_global.shape[1] != self.history_global_dim:
            raise ValueError(
                f"`tactile_history_global` last dim must be {self.history_global_dim}, got {tactile_history_global.shape[1]}"
            )
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be 1D [B] or [1], got shape {tuple(timestep.shape)}")
        if context.ndim != 3:
            raise ValueError(f"`context` must be 3D [B, L, D], got shape {tuple(context.shape)}")
        batch_size = tactile_future_tokens.shape[0]
        if tactile_history_global.shape[0] != batch_size:
            raise ValueError(
                "Batch mismatch between tactile future and tactile history global inputs."
            )
        if context.shape[0] != batch_size:
            raise ValueError(
                f"Batch mismatch between tactile tokens and text context: {batch_size} vs {context.shape[0]}"
            )
        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(
                f"`timestep` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}"
            )
        if timestep.shape[0] == 1 and batch_size > 1:
            if self.training:
                raise ValueError("During training, tactile timestep length must match batch_size.")
            timestep = timestep.expand(batch_size)
        if context_mask is None:
            context_mask = torch.ones(
                (batch_size, context.shape[1]), dtype=torch.bool, device=context.device
            )
        else:
            if context_mask.ndim != 2:
                raise ValueError(
                    f"`context_mask` must be 2D [B, L], got shape {tuple(context_mask.shape)}"
                )
            if context_mask.shape[0] != batch_size or context_mask.shape[1] != context.shape[1]:
                raise ValueError(
                    f"`context_mask` shape must match `context` shape [B, L], got {tuple(context_mask.shape)} vs {tuple(context.shape)}"
                )
        future_len = int(tactile_future_tokens.shape[1])
        seq_len = future_len
        if seq_len > self.freqs.shape[0]:
            raise ValueError(
                f"Tactile token length {seq_len} exceeds RoPE cache {self.freqs.shape[0]}."
            )
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))
        hist_bias = self.history_global_proj(
            tactile_history_global.to(device=t.device, dtype=t.dtype)
        ).unflatten(1, (6, self.hidden_dim))
        t_mod = t_mod + hist_bias
        tokens = self.tactile_future_tokenizer(tactile_future_tokens)
        context_emb = self.text_embedding(context)
        context_attn_mask = context_mask.unsqueeze(1).expand(-1, seq_len, -1)
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)
        self_attn_mask = self.build_internal_attention_mask(future_len, tokens.device)
        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_attn_mask,
            "self_attn_mask": self_attn_mask,
            "meta": {
                "batch_size": batch_size,
                "history_len": 0,
                "future_len": future_len,
                "seq_len": seq_len,
            },
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        return self.head(tokens, pre_state["t"])

    def forward(
        self,
        tactile_future_tokens: torch.Tensor,
        tactile_history_global: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pre_state = self.pre_dit(
            tactile_future_tokens=tactile_future_tokens,
            tactile_history_global=tactile_history_global,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )
        x = pre_state["tokens"]
        for block in self.blocks:
            x = gradient_checkpoint_forward(
                block,
                self.use_gradient_checkpointing and self.training,
                x,
                pre_state["context"],
                pre_state["t_mod"],
                pre_state["freqs"],
                pre_state["context_mask"],
                pre_state["self_attn_mask"],
            )
        return self.post_dit(x, pre_state)
