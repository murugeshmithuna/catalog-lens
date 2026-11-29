"""Late-fusion MLP over cached CLIP image/text embeddings (+ optional one-hot tabular features).

Run: python -m catalog_lens.models.fusion_mlp     (runs the 4-way ablation on val)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from catalog_lens.config import load_config
from catalog_lens.data.load import load_splits
from catalog_lens.embeddings.store import load_embeddings
from catalog_lens.eval.bootstrap import bootstrap_ci
from catalog_lens.eval.metrics import macro_f1, save_eval
from catalog_lens.models.finetune_cnn import class_weights
from catalog_lens.utils import set_seed

TAB_COLS = ["gender", "masterCategory", "baseColour", "season"]
VARIANTS = {
    "fusion_img_val": dict(image=True, text=False, tabular=False),
    "fusion_txt_val": dict(image=False, text=True, tabular=False),
    "fusion_img_txt_val": dict(image=True, text=True, tabular=False),
    "fusion_img_txt_tab_val": dict(image=True, text=True, tabular=True),
}


class FusionMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


class TabularEncoder:
    """One-hot encoder fit on train; unseen values map to all-zeros."""

    def __init__(self, cols=TAB_COLS):
        self.cols = cols

    def fit(self, df):
        self.vocab = {c: sorted(df[c].fillna("__missing__").unique()) for c in self.cols}
        return self

    @property
    def dim(self):
        return sum(len(v) for v in self.vocab.values())

    def transform(self, df) -> np.ndarray:
        parts = []
        for c in self.cols:
            v = df[c].fillna("__missing__")
            cat = pd.Categorical(v.where(v.isin(self.vocab[c])), categories=self.vocab[c])  # unseen -> NaN
            parts.append(np.eye(len(self.vocab[c]), dtype=np.float32)[cat.codes.clip(min=0)] * (cat.codes >= 0)[:, None])
        return np.concatenate(parts, axis=1)


def build_features(split, df, cfg, image=True, text=True, tabular=False, tab_enc=None) -> np.ndarray:
    parts = []
    for kind, on in (("image", image), ("text", text)):
        if on:
            X, ids = load_embeddings(split, kind, cfg)
            assert (ids == df["id"].values).all()
            parts.append(X)
    if tabular:
        parts.append(tab_enc.transform(df))
    return np.concatenate(parts, axis=1).astype(np.float32)


def train_fusion(Xtr, ytr, Xva, yva, labels, seed=42, epochs=60, patience=8, lr=1e-3, bs=512, weight_power=1.0):
    set_seed(seed)
    model = FusionMLP(Xtr.shape[1], len(labels))
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(ytr, len(labels), power=weight_power))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t, ytr_t, Xva_t = torch.from_numpy(Xtr), torch.tensor(np.asarray(ytr), dtype=torch.long), torch.from_numpy(Xva)
    lab = np.array(labels)
    best, best_state, bad, hist = -1, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xtr_t), generator=g).split(bs):
            opt.zero_grad()
            loss_fn(model(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            f1 = macro_f1(lab[yva], lab[model(Xva_t).argmax(1).numpy()], labels)
        hist.append(f1)
        if f1 > best:
            best, best_state, bad = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_epoch": int(np.argmax(hist)) + 1, "epochs_run": len(hist), "val_f1_history": hist}


def main():
    cfg = load_config()
    t, res, art = cfg["target"], cfg["paths"]["results"], cfg["paths"]["artifacts"]
    splits, labels = load_splits(cfg)
    lab2id = {l: i for i, l in enumerate(labels)}
    ytr = splits["train"][t].map(lab2id).values
    yva = splits["val"][t].map(lab2id).values
    tab = TabularEncoder().fit(splits["train"])
    lab = np.array(labels)
    f = lambda a, b: macro_f1(a, b, labels)
    table = {}
    for name, flags in VARIANTS.items():
        Xtr = build_features("train", splits["train"], cfg, tab_enc=tab, **flags)
        Xva = build_features("val", splits["val"], cfg, tab_enc=tab, **flags)
        model, info = train_fusion(Xtr, ytr, Xva, yva, labels, seed=cfg["seed"])
        with torch.no_grad():
            proba = torch.softmax(model(torch.from_numpy(Xva)), 1).numpy()
        pred = lab[proba.argmax(1)]
        save_eval(name, lab[yva], pred, labels, res, {"model": name, "flags": flags, "in_dim": Xtr.shape[1],
                                                      **{k: v for k, v in info.items() if k != "val_f1_history"}})
        point, lo, hi = bootstrap_ci(lab[yva], pred, f, seed=cfg["seed"])
        table[name] = {"flags": flags, "in_dim": int(Xtr.shape[1]), "macro_f1": point, "ci95": [lo, hi],
                       "accuracy": float((pred == lab[yva]).mean()), **{k: info[k] for k in ("best_epoch", "epochs_run")}}
        print(f"{name:<26} dim={Xtr.shape[1]:<5} macro-F1={point:.4f} [{lo:.4f}, {hi:.4f}]  best_epoch={info['best_epoch']}")
        torch.save({"state_dict": model.state_dict(), "in_dim": Xtr.shape[1], "labels": labels, "flags": flags,
                    "tab_vocab": tab.vocab}, art / f"{name.replace('_val', '')}.pt")
        np.save(art / f"{name}_proba.npy", proba)
    (res / "fusion_ablation_val.json").write_text(json.dumps(table, indent=2))

    names = list(table)
    pts = [table[n]["macro_f1"] for n in names]
    err = np.array([[p - table[n]["ci95"][0], table[n]["ci95"][1] - p] for n, p in zip(names, pts)]).T
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["image", "text", "image+text", "image+text\n+tabular"], pts, yerr=err, capsize=5, color="#4C72B0")
    for i, p in enumerate(pts):
        ax.text(i, p + 0.03, f"{p:.3f}", ha="center")
    ax.set_ylim(0, 1)
    ax.set_ylabel("val macro-F1 (95% CI)")
    ax.set_title("Fusion MLP ablation on CLIP embeddings")
    fig.tight_layout()
    fig.savefig(res / "fusion_ablation_val.png", dpi=120)


if __name__ == "__main__":
    main()
