"""Print a val comparison table from results/*_val.json with bootstrap CIs. Run: python -m catalog_lens.eval.report"""
import json

import numpy as np

from catalog_lens.config import load_config
from catalog_lens.data.load import load_splits
from catalog_lens.eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from catalog_lens.eval.metrics import macro_f1

ORDER = ["majority_val", "tfidf_val", "lgbm_val", "probe_image_val", "probe_text_val", "cnn_val",
         "fusion_img_txt_val", "fusion_img_txt_tab_val"]


def main():
    cfg = load_config()
    res = cfg["paths"]["results"]
    splits, labels = load_splits(cfg)
    y = splits["val"][cfg["target"]].values
    f = lambda a, b: macro_f1(a, b, labels)
    rows = {}
    print(f"{'model':<26}{'acc':>8}{'macro-F1':>10}{'95% CI':>20}")
    for name in ORDER:
        p = res / "preds" / f"{name}.npy"
        if not p.exists():
            continue
        pred = np.load(p, allow_pickle=True)
        acc = float((pred == y).mean())
        point, lo, hi = bootstrap_ci(y, pred, f, n=1000, seed=cfg["seed"])
        rows[name] = {"accuracy": acc, "macro_f1": point, "ci95": [lo, hi]}
        print(f"{name:<26}{acc:>8.4f}{point:>10.4f}{f'[{lo:.4f}, {hi:.4f}]':>20}")
    (res / "val_summary.json").write_text(json.dumps(rows, indent=2))
    pairs = [("fusion_img_txt_val", "tfidf_val"), ("fusion_img_txt_val", "probe_text_val"), ("cnn_val", "probe_image_val"),
             ("probe_image_val", "tfidf_val"), ("probe_text_val", "tfidf_val"), ("fusion_img_txt_tab_val", "fusion_img_txt_val")]
    paired = {}
    for a, b in pairs:
        pa, pb = (np.load(res / "preds" / f"{n}.npy", allow_pickle=True) for n in (a, b))
        paired[f"{a}_minus_{b}"] = dict(zip(["diff", "low", "high", "p_not_better"],
                                            paired_bootstrap_diff(y, pa, pb, f, seed=cfg["seed"])))
    (res / "val_paired.json").write_text(json.dumps(paired, indent=2))
    return rows


if __name__ == "__main__":
    main()
