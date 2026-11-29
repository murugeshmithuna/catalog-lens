"""Slice (fairness) evaluation in three layers. Run: python -m catalog_lens.eval.slices --split val --model fusion_img_txt

Layer 1: exact metadata slices (gender, masterCategory, baseColour group).
Layer 2: estimated image type (on_model vs product_only) via CLIP zero-shot; 100-image human check file.
Layer 3: estimated apparent skin tone (ITA) on on_model images only; 100-image human check file.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from catalog_lens.config import ROOT, load_config
from catalog_lens.data.load import load_splits
from catalog_lens.eval.bootstrap import bootstrap_ci
from catalog_lens.eval.metrics import macro_f1
from catalog_lens.eval.skin_tone_proxy import estimate

MIN_SLICE = 100
PROMPTS = {"on_model": ["a photo of a person wearing clothes", "a photo of a model wearing an outfit"],
           "product_only": ["a product photo of clothing on a plain background", "a product photo of shoes, a bag, a watch or an accessory on a plain background"]}
COLOUR_GROUPS = {
    "neutral_dark": {"Black", "Navy Blue", "Charcoal", "Grey Melange", "Grey", "Steel"},
    "neutral_light": {"White", "Off White", "Cream", "Beige", "Silver", "Skin", "Nude"},
    "brown_tan": {"Brown", "Tan", "Coffee Brown", "Khaki", "Mushroom Brown", "Bronze", "Copper", "Taupe", "Camel Brown", "Rust"},
    "red_pink_purple": {"Red", "Maroon", "Pink", "Magenta", "Purple", "Lavender", "Burgundy", "Rose", "Peach", "Mauve", "Wine"},
    "blue_green": {"Blue", "Turquoise Blue", "Teal", "Green", "Olive", "Sea Green", "Lime Green", "Fluorescent Green"},
    "yellow_orange_gold": {"Yellow", "Orange", "Gold", "Mustard", "Metallic"},
}


def colour_group(c) -> str:
    for g, s in COLOUR_GROUPS.items():
        if c in s:
            return g
    return "multi_other"


def slice_table(df: pd.DataFrame, col: str, y: str, p: str, labels, seed: int) -> dict:
    """Per-slice macro-F1 averaged over the classes PRESENT in that slice (true or predicted).
    Averaging over all global classes would score absent classes as F1=0 and fake a gap for slices that
    simply don't contain, e.g., Formal items."""
    rows = {}
    for g, part in df.groupby(col):
        present = sorted(set(part[y]) | set(part[p]))
        f = lambda a, b, present=present: macro_f1(a, b, present)
        point, lo, hi = bootstrap_ci(part[y].values, part[p].values, f, n=500, seed=seed)
        rows[str(g)] = {"n": len(part), "macro_f1": point, "ci95": [lo, hi], "classes_present": present,
                        "class_counts": part[y].value_counts().to_dict(),
                        "accuracy": float((part[y] == part[p]).mean()),
                        "too_small_to_conclude": len(part) < MIN_SLICE}
    big = {k: v for k, v in rows.items() if not v["too_small_to_conclude"]}
    gap = None
    if len(big) >= 2:
        hi_k = max(big, key=lambda k: big[k]["macro_f1"])
        lo_k = min(big, key=lambda k: big[k]["macro_f1"])
        gap = {"best": hi_k, "worst": lo_k, "gap": big[hi_k]["macro_f1"] - big[lo_k]["macro_f1"],
               "cis_overlap": big[lo_k]["ci95"][1] >= big[hi_k]["ci95"][0],
               "note": "only slices with n >= 100 are compared"}
    return {"slices": rows, "largest_gap": gap}


def plot(tables: dict, path, title):
    n = len(tables)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    for ax, (name, t) in zip(axes[0], tables.items()):
        ks = list(t["slices"])
        pts = [t["slices"][k]["macro_f1"] for k in ks]
        err = np.array([[p - t["slices"][k]["ci95"][0], t["slices"][k]["ci95"][1] - p] for k, p in zip(ks, pts)]).T
        colors = ["#bbbbbb" if t["slices"][k]["too_small_to_conclude"] else "#4C72B0" for k in ks]
        ax.bar(range(len(ks)), pts, yerr=err, capsize=3, color=colors)
        ax.set_xticks(range(len(ks)), [f"{k}\n(n={t['slices'][k]['n']})" for k in ks], rotation=45, ha="right", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(name)
    axes[0][0].set_ylabel("macro-F1 (95% CI); grey = n<100")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def image_type(split: str, cfg) -> pd.DataFrame:
    from catalog_lens.embeddings.clip_embed import embed_texts
    from catalog_lens.embeddings.store import load_embeddings
    X, ids = load_embeddings(split, "image", cfg)
    names, protos = [], []
    for k, ps in PROMPTS.items():
        e = embed_texts(ps).mean(0)
        protos.append(e / np.linalg.norm(e))
        names.append(k)
    logits = 100 * X @ np.stack(protos).T
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    return pd.DataFrame({"id": ids, "p_on_model": prob[:, 0], "image_type": np.array(names)[prob.argmax(1)]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--model", default="fusion_img_txt")
    a = ap.parse_args()
    cfg = load_config()
    res, t, seed = cfg["paths"]["results"], cfg["target"], cfg["seed"]
    splits, labels = load_splits(cfg)
    df = splits[a.split].reset_index(drop=True).copy()
    df["pred"] = np.load(res / "preds" / f"{a.model}_{a.split}.npy", allow_pickle=True)
    df["colour_group"] = df["baseColour"].map(colour_group)

    out = {"model": a.model, "split": a.split, "layer1": {}}
    for col in ("gender", "masterCategory", "colour_group"):
        out["layer1"][col] = slice_table(df, col, t, "pred", labels, seed)
    plot(out["layer1"], res / f"slices_{a.model}_{a.split}_layer1.png", f"Layer 1 (exact metadata) - {a.model} on {a.split}")

    it = image_type(a.split, cfg)
    df = df.merge(it, on="id")
    out["layer2"] = {"image_type": slice_table(df, "image_type", t, "pred", labels, seed),
                     "method": "CLIP zero-shot, averaged prompt embeddings", "prompts": PROMPTS,
                     "validation": "unvalidated: see results/image_type_check.csv"}
    rng = np.random.default_rng(seed)
    chk = df.iloc[rng.choice(len(df), 100, replace=False)]
    if a.split == "test" or not (res / "image_type_check.csv").exists():
        chk[["id", "image_path", "title", "masterCategory", "p_on_model", "image_type"]].assign(human_label="").to_csv(
            res / "image_type_check.csv", index=False)

    on = df[df.image_type == "on_model"].copy()
    est = pd.DataFrame([estimate(ROOT / p) for p in on["image_path"]], index=on.index)
    on = pd.concat([on, est], axis=1)
    det = on[on.bucket != "undetermined"]
    out["layer3"] = {"apparent_skin_tone": slice_table(det, "bucket", t, "pred", labels, seed) if len(det) else None,
                     "n_on_model": len(on), "n_undetermined_excluded": int((on.bucket == "undetermined").sum()),
                     "bucket_counts": det["bucket"].value_counts().to_dict(),
                     "method": "YCrCb skin mask + ITA from median CIELAB; buckets lighter>41, medium 10..41, deeper<=10",
                     "validation": "unvalidated: see results/skin_tone_check.csv"}
    if len(det):
        if a.split == "test" or not (res / "skin_tone_check.csv").exists():
            det.sample(min(100, len(det)), random_state=seed)[["id", "image_path", "title", "skin_pixels", "ita", "bucket"]].assign(
                human_bucket="").to_csv(res / "skin_tone_check.csv", index=False)
    plot({"image type (est.)": out["layer2"]["image_type"],
          **({"apparent skin tone (est., unvalidated)": out["layer3"]["apparent_skin_tone"]} if len(det) else {})},
         res / f"slices_{a.model}_{a.split}_layers23.png", f"Layers 2-3 (estimated) - {a.model} on {a.split}")
    (res / f"slices_{a.model}_{a.split}.json").write_text(json.dumps(out, indent=2))
    for col, tbl in out["layer1"].items():
        print(col, json.dumps(tbl["largest_gap"]))
    print("image_type", json.dumps(out["layer2"]["image_type"]["slices"]))
    print("skin", json.dumps({k: v for k, v in out["layer3"].items() if k not in ("method",)}, default=str)[:900])


if __name__ == "__main__":
    main()
