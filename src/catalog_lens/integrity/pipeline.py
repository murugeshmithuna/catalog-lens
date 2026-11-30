"""One integrity pass over a catalog: stage 0 (usability, if available) -> detector 1 (reused photo) -> detector 2
(photo vs description). Shared by scripts/integrity_report.py and POST /integrity. Every flag is SUSPECTED.
"""
import json
from typing import Callable

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from catalog_lens.integrity.contradiction import TextBank, apply_rule, check_items
from catalog_lens.integrity.duplicates import all_pairs, pair_table
from catalog_lens.integrity.reused_photo import flag_pairs

REQUIRED = ["id", "title", "image_path", "gender", "masterCategory", "subCategory", "articleType", "baseColour"]
ON_MODEL_PROMPTS = {"on_model": ["a photo of a person wearing clothes", "a photo of a model wearing an outfit"],
                    "product_only": ["a product photo of clothing on a plain background",
                                     "a product photo of shoes, a bag, a watch or an accessory on a plain background"]}
RANK = {("reused_photo", "high"): 0, ("contradiction", None): 1, ("reused_photo", "medium"): 2, ("reused_photo", "low"): 3}


def load_frozen(results) -> tuple[dict, dict]:
    thr = json.loads((results / "contradiction_thresholds.json").read_text())
    assert thr["chosen_on"] == "val" and thr["frozen"], "thresholds must be chosen on val and frozen"
    return json.loads((results / "contradiction_vocab.json").read_text()), thr["margin_thresholds"]


def on_model_mask(X: np.ndarray, bank: TextBank) -> np.ndarray:
    """Same zero-shot rule as the validated image-type proxy (94% human agreement): averaged prompt embeddings."""
    protos = []
    for k in ("on_model", "product_only"):
        e = bank.get(ON_MODEL_PROMPTS[k]).mean(0)
        protos.append(e / np.linalg.norm(e))
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return (Xn @ np.stack(protos).T).argmax(1) == 0


def run_integrity(df: pd.DataFrame, X: np.ndarray, bank: TextBank, vocab: dict, thresholds: dict,
                  load_image: Callable[[object], Image.Image], stage0: pd.DataFrame | None = None) -> dict:
    """df rows align with X rows. stage0 (optional): columns id, usability, stage0_bucket, skip_colour_check."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"catalog is missing columns: {missing}")
    df = df.reset_index(drop=True)
    ids = df["id"].to_numpy()
    s0 = (df[["id"]].merge(stage0[["id", "usability", "stage0_bucket", "skip_colour_check"]], on="id", how="left")
          if stage0 is not None else None)
    skip = s0.skip_colour_check.fillna(False).astype(bool).to_numpy() if s0 is not None else None

    # detector 1
    raw = all_pairs(X)
    need = sorted({ids[i] for i, j, _ in raw} | {ids[j] for i, j, _ in raw})
    hashes = {i: imagehash.phash(load_image(i).convert("RGB")) for i in need}
    pairs = pair_table(df.set_index("id"), ids, raw, hashes)
    f1 = flag_pairs(pairs) if len(pairs) else pairs

    # detector 2
    chk = check_items(df, X, vocab, bank, on_model=on_model_mask(X, bank), skip_colour=skip)
    f2 = chk[apply_rule(chk, thresholds)] if len(chk) else chk

    meta = df.set_index("id")
    s0i = s0.set_index("id") if s0 is not None else None

    def listing(i):
        r = meta.loc[i]
        d = {"id": int(i) if str(i).lstrip("-").isdigit() else i, "title": r["title"], "image_path": r["image_path"],
             "attributes": {c: r[c] for c in REQUIRED[3:]}}
        if s0i is not None and i in s0i.index and isinstance(s0i.loc[i, "usability"], str):
            d["stage0"] = s0i.loc[i, "usability"]
        return d

    flags = []
    for _, r in f1.iterrows():
        flags.append({"detector": "reused_photo", "status": "suspected", "severity": r.severity,
                      "reason": f"Near-identical photo ({r.bucket.replace('_', ' ')}, CLIP {r.clip_cosine:.3f}, "
                                f"pHash distance {r.phash_distance}) on listings that differ in: {r.product_fields_differing.replace(',', ', ')}",
                      "listings": [listing(r.id_a), listing(r.id_b)], "_rank": RANK[("reused_photo", r.severity)],
                      "_score": float(r.clip_cosine)})
    for i, g in f2.groupby("id", sort=False):
        flags.append({"detector": "contradiction", "status": "suspected", "severity": None,
                      "reason": "; ".join(f"stated {r.field} '{r.stated}' but CLIP's top pick is '{r.clip_top}' "
                                          f"(stated value ranked {r['rank'] + 1}, margin {r.margin:.1f})" for _, r in g.iterrows()),
                      "fields": g.field.tolist(), "max_margin": round(float(g.margin.max()), 2),
                      "listings": [listing(i)], "_rank": RANK[("contradiction", None)], "_score": float(g.margin.max())})
    flags.sort(key=lambda f: (f["_rank"], -f["_score"]))
    for f in flags:
        f.pop("_rank"), f.pop("_score")

    summary = {"n_listings": len(df), "status": "all flags are suspected until a person checks them",
               "stage0": ({"ran": True, "counts": s0.usability.fillna("not_predicted").value_counts().to_dict(),
                           "colour_check_skipped": int(skip.sum())} if s0 is not None else
                          {"ran": False, "note": "no usability predictions for this catalog; colour check ran on every image"}),
               "reused_photo": {"near_identical_pairs": len(pairs), "flagged_pairs": len(f1),
                                "by_severity": f1.severity.value_counts().to_dict() if len(f1) else {}},
               "contradiction": {"checks": len(chk), "flagged_listings": int(f2.id.nunique()) if len(f2) else 0,
                                 "by_field": f2.field.value_counts().to_dict() if len(f2) else {}},
               "thresholds": thresholds}
    return {"summary": summary, "flags": flags}
