import pandas as pd
import torch

from catalog_lens.models.fusion_mlp import FusionMLP, TabularEncoder


def test_output_shape():
    assert FusionMLP(1024, 5)(torch.randn(3, 1024)).shape == (3, 5)


def test_tabular_encoder_dims_and_unseen():
    df = pd.DataFrame({"gender": ["Men", "Women"], "masterCategory": ["Apparel", "Footwear"],
                       "baseColour": ["Red", "Blue"], "season": ["Summer", None]})
    enc = TabularEncoder().fit(df)
    assert enc.dim == 2 + 2 + 2 + 2  # season has Summer + __missing__
    X = enc.transform(pd.DataFrame({"gender": ["Boys"], "masterCategory": ["Apparel"], "baseColour": ["Red"],
                                    "season": ["Summer"]}))
    assert X.shape == (1, 8) and X.sum() == 3  # unseen gender -> zeros


def test_ablation_flags_change_dim(monkeypatch):
    import numpy as np

    from catalog_lens.models import fusion_mlp
    df = pd.DataFrame({"id": [1, 2], "gender": ["Men", "Women"], "masterCategory": ["A", "B"],
                       "baseColour": ["Red", "Blue"], "season": ["Summer", "Fall"]})
    monkeypatch.setattr(fusion_mlp, "load_embeddings", lambda split, kind, cfg: (np.ones((2, 512)), np.array([1, 2])))
    enc = TabularEncoder().fit(df)
    dim = lambda **f: fusion_mlp.build_features("train", df, None, tab_enc=enc, **f).shape[1]
    assert dim(image=True, text=False) == 512
    assert dim(image=False, text=True) == 512
    assert dim(image=True, text=True) == 1024
    assert dim(image=True, text=True, tabular=True) == 1024 + enc.dim
