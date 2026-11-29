"""Shared helpers: seeding and device selection."""
import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """cuda, then mps (Apple Silicon), then cpu. CATALOG_LENS_DEVICE=cpu forces a device (used for CPU benchmarks)."""
    if os.environ.get("CATALOG_LENS_DEVICE"):
        return torch.device(os.environ["CATALOG_LENS_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
