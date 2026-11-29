"""Build tests/fixtures/regression_50.npz + fusion_img_txt.pt from 50 stratified VAL items (never test).

Run once after training: python scripts/make_regression_fixture.py
"""
import json
import shutil

import numpy as np
import torch

from catalog_lens.config import ROOT, load_config
from catalog_lens.data.load import load_splits
from catalog_lens.embeddings.store import load_embeddings
from catalog_lens.eval.metrics import macro_f1
from catalog_lens.llm.extract import stratified_sample
from catalog_lens.models.fusion_mlp import FusionMLP

cfg = load_config()
splits, labels = load_splits(cfg)
va = splits["val"].reset_index(drop=True)
s = stratified_sample(va, cfg["target"], 50, 5, cfg["seed"])
img, _ = load_embeddings("val", "image", cfg)
txt, _ = load_embeddings("val", "text", cfg)
X = np.concatenate([img[s.index], txt[s.index]], 1).astype(np.float32)
fx = ROOT / "tests" / "fixtures"
fx.mkdir(parents=True, exist_ok=True)
shutil.copy(cfg["paths"]["artifacts"] / "fusion_img_txt.pt", fx / "fusion_img_txt.pt")
ck = torch.load(fx / "fusion_img_txt.pt")
m = FusionMLP(ck["in_dim"], len(labels))
m.load_state_dict(ck["state_dict"])
m.eval()
with torch.no_grad():
    pred = np.array(labels)[m(torch.from_numpy(X)).argmax(1).numpy()]
y = s[cfg["target"]].values
f1 = macro_f1(y, pred, labels)
np.savez_compressed(fx / "regression_50.npz", X=X, y=np.asarray(list(y), dtype=str), ids=s["id"].to_numpy(dtype=np.int64), expected_pred=np.asarray(list(pred), dtype=str))
(fx / "regression_50.json").write_text(json.dumps({"macro_f1": f1, "accuracy": float((pred == y).mean()),
                                                   "labels": labels, "class_counts": s[cfg["target"]].value_counts().to_dict()}, indent=2))
print(f"fixture macro-F1={f1:.4f} acc={(pred == y).mean():.3f}", s[cfg["target"]].value_counts().to_dict())
