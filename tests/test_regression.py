"""No-metric-regression gate: the shipped fusion model on 50 committed VAL items must not get worse."""
import json
from pathlib import Path

import numpy as np
import torch

from catalog_lens.eval.metrics import macro_f1
from catalog_lens.models.fusion_mlp import FusionMLP

FX = Path(__file__).parent / "fixtures"


def test_macro_f1_does_not_regress():
    d = np.load(FX / "regression_50.npz", allow_pickle=False)
    ref = json.loads((FX / "regression_50.json").read_text())
    ck = torch.load(FX / "fusion_img_txt.pt", map_location="cpu")
    m = FusionMLP(ck["in_dim"], len(ck["labels"]))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    with torch.no_grad():
        pred = np.array(ck["labels"])[m(torch.from_numpy(d["X"])).argmax(1).numpy()]
    f1 = macro_f1(d["y"], pred, ref["labels"])
    assert f1 >= ref["macro_f1"] - 1e-6, f"macro-F1 regressed: {f1:.4f} < {ref['macro_f1']:.4f}"
    assert (pred == d["expected_pred"]).mean() >= 0.98, "predictions drifted from the stored expected outputs"
