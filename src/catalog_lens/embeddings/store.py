"""Torch-free access to the cached embeddings (so FAISS processes never load PyTorch; see DECISIONS.md)."""
from pathlib import Path

import numpy as np

from catalog_lens.config import load_config


def emb_dir(cfg) -> Path:
    return cfg["paths"]["artifacts"] / "embeddings"


def load_embeddings(split: str, kind: str, cfg=None) -> tuple[np.ndarray, np.ndarray]:
    d = emb_dir(cfg or load_config())
    return np.load(d / f"{split}_{kind}.npy"), np.load(d / f"{split}_ids.npy")
