"""P17 step 1: sample ~600 TRAIN images for hand-labelling in Roboflow (usability classes), copy to data/roboflow_upload/.

Composition (seed 42, deduplicated, filled in this order):
  100  listings in a P14 suspected-reused-photo pair
  100  train listings that the FROZEN P15 rule would flag (thresholds chosen on val; applied to train only for sampling)
  100  most ambiguous CLIP image-type scores (p_on_model closest to 0.5): likely collages, close-ups, odd shots
  rest stratified random by masterCategory x image_type, proportional with a floor of 10 per stratum
No out-of-sample image-model confidence exists for TRAIN (models were fit on it), so image-type ambiguity stands in
for "lowest-confidence images". Manifest: results/roboflow_sample.csv (id, reason; no labels).
Run: python scripts/sample_for_roboflow.py
"""
import json
import shutil

import numpy as np
import pandas as pd

from catalog_lens.config import ROOT, load_config
from catalog_lens.embeddings.store import load_embeddings
from catalog_lens.eval.slices import image_type
from catalog_lens.integrity.contradiction import TextBank, apply_rule, check_items, vocab_from_train

N_TOTAL, N_EACH, FLOOR, SEED = 600, 100, 10, 42


def main():
    cfg = load_config()
    res = cfg["paths"]["results"]
    rng = np.random.default_rng(SEED)
    tr = pd.read_parquet(ROOT / "data" / "train.parquet")
    X, ids = load_embeddings("train", "image", cfg)
    df = tr.set_index("id").loc[ids].reset_index()
    it = image_type("train", cfg).set_index("id").loc[ids]
    df["image_type"], df["p_on_model"] = it.image_type.to_numpy(), it.p_on_model.to_numpy()

    picked: dict[int, str] = {}

    def take(cands, n, reason):
        cands = [c for c in dict.fromkeys(cands) if c not in picked]
        for c in cands[:n]:
            picked[int(c)] = reason

    f1 = pd.read_csv(res / "flags_reused_photo.csv")
    take(rng.permutation(pd.concat([f1.id_a, f1.id_b]).unique()), N_EACH, "p14_suspected_reused_photo")

    thr = json.loads((res / "contradiction_thresholds.json").read_text())["margin_thresholds"]
    chk = check_items(df, X, vocab_from_train(tr), TextBank(), on_model=(df.image_type == "on_model").to_numpy())
    flagged = chk[apply_rule(chk, thr)].sort_values("margin", ascending=False).id.unique()
    take(flagged, N_EACH, "p15_rule_on_train")

    amb = df.assign(a=(df.p_on_model - 0.5).abs()).sort_values("a").id
    take(amb, N_EACH, "ambiguous_image_type")

    rest = N_TOTAL - len(picked)
    pool = df[~df.id.isin(picked)]
    groups = pool.groupby(["masterCategory", "image_type"])
    alloc = {k: max(FLOOR, round(rest * len(g) / len(pool))) for k, g in groups}
    scale = rest / sum(alloc.values())
    for k, g in groups:
        n = min(len(g), max(1, round(alloc[k] * scale)) if alloc[k] > FLOOR else min(FLOOR, len(g)))
        take(g.id.to_numpy()[rng.permutation(len(g))], n, f"stratified:{k[0]}|{k[1]}")

    out = ROOT / "data" / "roboflow_upload"
    out.mkdir(parents=True, exist_ok=True)
    man = pd.DataFrame({"id": list(picked), "reason": list(picked.values())}).merge(
        df[["id", "image_path", "masterCategory", "image_type"]], on="id")
    for p in man.image_path:
        shutil.copy(ROOT / p, out)
    man.drop(columns="image_path").to_csv(res / "roboflow_sample.csv", index=False)
    print(f"{len(man)} images -> {out}")
    print(man.reason.str.split(":").str[0].value_counts().to_string())
    print(man.groupby(["masterCategory", "image_type"]).size().to_string())


if __name__ == "__main__":
    main()
