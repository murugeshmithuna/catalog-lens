"""LightGBM on categorical catalog attributes. Run: python -m catalog_lens.baselines.tabular_lgbm"""
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from catalog_lens.config import load_config
from catalog_lens.data.load import load_splits
from catalog_lens.eval.metrics import save_eval

FEATURES = ["gender", "masterCategory", "subCategory", "articleType", "baseColour", "season"]


def to_cat(df: pd.DataFrame, cats: dict) -> pd.DataFrame:
    out = {}
    for c in FEATURES:
        v = df[c].fillna("__missing__")
        out[c] = pd.Categorical(v.where(v.isin(cats[c])), categories=cats[c])  # unseen -> NaN
    return pd.DataFrame(out)


def main():
    cfg = load_config()
    splits, labels = load_splits(cfg)
    t, res = cfg["target"], cfg["paths"]["results"]
    tr, va = splits["train"], splits["val"]
    cats = {c: sorted(tr[c].fillna("__missing__").unique()) for c in FEATURES}  # unseen val values -> NaN
    lab2id = {l: i for i, l in enumerate(labels)}
    Xtr, Xva = to_cat(tr, cats), to_cat(va, cats)
    ytr, yva = tr[t].map(lab2id).values, va[t].map(lab2id).values

    # balanced sample weights, same idea as class_weight="balanced"
    counts = np.bincount(ytr, minlength=len(labels))
    w = (len(ytr) / (len(labels) * counts))[ytr]

    model = lgb.LGBMClassifier(objective="multiclass", n_estimators=2000, learning_rate=0.05, num_leaves=31,
                               min_child_samples=10, random_state=cfg["seed"], verbose=-1)
    model.fit(Xtr, ytr, sample_weight=w, eval_X=Xva, eval_y=yva,
              callbacks=[lgb.early_stopping(50, verbose=False)])
    pred = np.array(labels)[model.predict(Xva)]

    imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    imp.plot.barh(ax=ax)
    ax.set_xlabel("total gain")
    ax.set_title("LightGBM feature importance (gain)")
    fig.tight_layout()
    fig.savefig(res / "lgbm_feature_importance.png", dpi=120)

    m = save_eval("lgbm_val", va[t].values, pred, labels, res,
                  {"model": "lightgbm", "best_iteration": int(model.best_iteration_),
                   "feature_importance_gain": {k: float(v) for k, v in imp.sort_values(ascending=False).items()}})
    print(f"lgbm (iters={model.best_iteration_}): acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f}")
    print("top features:", list(imp.sort_values(ascending=False).index[:3]))
    return m


def predict_test():
    """Refit with the val-chosen tree count on train and write test predictions to results/preds/lgbm_test_raw.npy.
    Runs in its own process: LightGBM and PyTorch bundle different OpenMP runtimes and crash in one process on macOS."""
    import json
    cfg = load_config()
    splits, labels = load_splits(cfg)
    t, res, seed = cfg["target"], cfg["paths"]["results"], cfg["seed"]
    tr, te = splits["train"], splits["test"]
    cats = {c: sorted(tr[c].fillna("__missing__").unique()) for c in FEATURES}
    lab2id = {l: i for i, l in enumerate(labels)}
    ytr = tr[t].map(lab2id).values
    counts = np.bincount(ytr, minlength=len(labels))
    n_iter = json.loads((res / "lgbm_val.json").read_text())["best_iteration"]
    model = lgb.LGBMClassifier(objective="multiclass", n_estimators=n_iter, learning_rate=0.05, num_leaves=31,
                               min_child_samples=10, random_state=seed, verbose=-1)
    model.fit(to_cat(tr, cats), ytr, sample_weight=(len(ytr) / (len(labels) * counts))[ytr])
    np.save(res / "preds" / "lgbm_test_raw.npy", np.array(labels, dtype=object)[model.predict(to_cat(te, cats))],
            allow_pickle=True)


if __name__ == "__main__":
    import sys
    predict_test() if "--test" in sys.argv else main()
