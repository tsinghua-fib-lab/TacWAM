"""Seed Python, NumPy and PyTorch randomness for each distributed rank."""

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
    else:
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    process_seed = int(seed) + rank
    random.seed(process_seed)
    np.random.seed(process_seed % (2**32))
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)
