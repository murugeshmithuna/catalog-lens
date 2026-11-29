"""P10 fix experiment: soften class weights for the fusion model, compare on val with a paired bootstrap.

Run: python -m catalog_lens.models.fix_class_weights
"""
import json

import numpy as np
import torch

from catalog_lens.config import load_config
from catalog_lens.data.load import load_splits
from catalog_lens.eval.bootstrap import paired_bootstrap_diff
from catalog_lens.eval.metrics import compute_metrics, macro_f1, save_eval
from catalog_lens.models.fusion_mlp import TabularEncoder, build_features, train_fusion


def main():
    cfg = load_config()
    t, res, art = cfg["target"], cfg["paths"]["results"], cfg["paths"]["artifacts"]
    splits, labels = load_splits(cfg)
    lab, lab2id = np.array(labels), {l: i for i, l in enumerate(labels)}
    ytr, yva = splits["train"][t].map(lab2id).values, splits["val"][t].map(lab2id).values
    tab = TabularEncoder().fit(splits["train"])
    Xtr = build_features("train", splits["train"], cfg, image=True, text=True, tab_enc=tab)
    Xva = build_features("val", splits["val"], cfg, image=True, text=True, tab_enc=tab)
    before = np.load(res / "preds" / "fusion_img_txt_val.npy", allow_pickle=True)
    f = lambda a, b: macro_f1(a, b, labels)
    out = {"before": "fusion_img_txt (power=1.0, fully balanced)", "runs": {}}
    for power in (0.5, 0.0):
        model, info = train_fusion(Xtr, ytr, Xva, yva, labels, seed=cfg["seed"], weight_power=power)
        with torch.no_grad():
            proba = torch.softmax(model(torch.from_numpy(Xva)), 1).numpy()
        pred = lab[proba.argmax(1)]
        m = compute_metrics(lab[yva], pred, labels)
        d = paired_bootstrap_diff(lab[yva], pred, before, f, seed=cfg["seed"])
        name = f"fusion_img_txt_w{str(power).replace('.', '')}_val"
        save_eval(name, lab[yva], pred, labels, res, {"weight_power": power, "best_epoch": info["best_epoch"]})
        np.save(art / f"{name}_proba.npy", proba)
        torch.save({"state_dict": model.state_dict(), "in_dim": Xtr.shape[1], "labels": labels,
                    "flags": {"image": True, "text": True, "tabular": False}, "weight_power": power},
                   art / f"{name.replace('_val', '')}.pt")
        out["runs"][str(power)] = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                                   "per_class_f1": {c: v["f1"] for c, v in m["per_class"].items()},
                                   "per_class_recall": {c: v["recall"] for c, v in m["per_class"].items()},
                                   "minus_before": dict(zip(["diff", "low", "high", "p_not_better"], d))}
        print(f"power={power}: macro-F1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} diff vs before={[round(x, 4) for x in d]}")
    bm = compute_metrics(lab[yva], before, labels)
    out["before_metrics"] = {"macro_f1": bm["macro_f1"], "accuracy": bm["accuracy"],
                             "per_class_f1": {c: v["f1"] for c, v in bm["per_class"].items()},
                             "per_class_recall": {c: v["recall"] for c, v in bm["per_class"].items()}}
    (res / "fix_class_weights_val.json").write_text(json.dumps(out, indent=2))
    print("before per-class F1:", {c: round(v, 3) for c, v in out["before_metrics"]["per_class_f1"].items()})
    for p, r in out["runs"].items():
        print(f"power={p} per-class F1:", {c: round(v, 3) for c, v in r["per_class_f1"].items()})


if __name__ == "__main__":
    main()
