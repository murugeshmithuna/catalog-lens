"""Linear probes (balanced logistic regression) on frozen CLIP embeddings.

Run: python -m catalog_lens.models.linear_probe
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from catalog_lens.config import load_config
from catalog_lens.data.load import load_splits
from catalog_lens.embeddings.clip_embed import load_embeddings
from catalog_lens.eval.metrics import macro_f1, save_eval


def aligned(split: str, kind: str, df, cfg):
    X, ids = load_embeddings(split, kind, cfg)
    assert (ids == df["id"].values).all(), f"{split} embeddings out of order"
    return X


def probe(kind: str, cfg, splits, labels):
    t = cfg["target"]
    Xtr, Xva = aligned("train", kind, splits["train"], cfg), aligned("val", kind, splits["val"], cfg)
    ytr, yva = splits["train"][t].values, splits["val"][t].values
    sweep, models = {}, {}
    for C in [0.1, 1, 10, 100]:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=cfg["seed"]).fit(Xtr, ytr)
        sweep[C], models[C] = macro_f1(yva, m.predict(Xva), labels), m
        print(f"  {kind} C={C}: val macro-F1={sweep[C]:.4f}")
    best = max(sweep, key=sweep.get)
    res = save_eval(f"probe_{kind}_val", yva, models[best].predict(Xva), labels, cfg["paths"]["results"],
                    {"model": f"clip_{kind}_linear_probe", "best_C": best,
                     "C_sweep": {str(k): v for k, v in sweep.items()}})
    print(f"probe_{kind}: best C={best} acc={res['accuracy']:.4f} macro-F1={res['macro_f1']:.4f}")


def main():
    cfg = load_config()
    splits, labels = load_splits(cfg)
    for kind in ("image", "text"):
        probe(kind, cfg, splits, labels)


if __name__ == "__main__":
    main()
