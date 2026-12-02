"""Generate synthetic sample dictionaries for SAF and joint-training examples."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class SyntheticSAFDataset(Dataset):
    """Return one preprocessed, bilateral tactile timestep per sample."""

    def __init__(self, length=64, seed=42, rectify_size=(224, 128)):
        self.length = int(length)
        self.seed = int(seed)
        self.rectify_size = tuple(rectify_size)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        g = torch.Generator().manual_seed(self.seed + index)
        return {
            "rectify": torch.rand((2, 3, *self.rectify_size), generator=g) * 2 - 1,
            "force": torch.randn((2, 35, 20, 3), generator=g),
            "mesh3dflow": torch.randn((2, 35, 20, 3), generator=g),
            "force_resultant": torch.randn((12,), generator=g),
        }


class SyntheticTacWAMDataset(Dataset):
    """Return synthetic joint-training samples with tactile latents."""

    video_sample_indices = tuple(range(0, 33, 4))

    def __init__(self, length=64, seed=42, video_size=(224, 448), context_len=128, text_dim=4096):
        self.length = int(length)
        self.seed = int(seed)
        self.video_size = tuple(video_size)
        self.context_len = int(context_len)
        self.text_dim = int(text_dim)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        g = torch.Generator().manual_seed(self.seed + index)
        history = torch.randn((32, 128), generator=g)
        future = torch.randn((32, 128), generator=g)
        future[0] = history[-1]
        video_shape = (3, len(self.video_sample_indices), *self.video_size)
        return {
            "video": torch.rand(video_shape, generator=g) * 2 - 1,
            "action": torch.randn((32, 7), generator=g),
            "proprio": torch.randn((32, 7), generator=g),
            "context": torch.randn((self.context_len, self.text_dim), generator=g),
            "context_mask": torch.ones(self.context_len, dtype=torch.bool),
            "tactile_history_z_ctrl": history,
            "tactile_future_z_ctrl": future,
            "tactile_target_force": torch.randn((32, 2, 35, 20, 3), generator=g),
            "tactile_target_mesh3dflow": torch.randn((32, 2, 35, 20, 3), generator=g),
            "tactile_target_force_resultant": torch.randn((32, 12), generator=g),
            "tactile_history_contact": torch.randint(0, 2, (32,), generator=g).float(),
        }
