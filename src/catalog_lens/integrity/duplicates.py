"""P13: every near-duplicate image pair within TRAIN, split into identical vs similar photos, with differing fields.

Run: python -m catalog_lens.integrity.duplicates
Torch-free (NumPy + imagehash) so it never shares a process with FAISS/torch OpenMP runtimes.
"""
import json
from collections import Counter

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from catalog_lens.config import ROOT, load_config
from catalog_lens.embeddings.store import load_embeddings

THRESH = 0.98
PHASH_IDENTICAL = 4  # Hamming distance on a 64-bit pHash
FIELDS = ["gender", "masterCategory", "subCategory", "articleType", "baseColour", "season", "usage"]


def all_pairs(X: np.ndarray, thresh: float = THRESH, block: int = 2048) -> list[tuple[int, int, float]]:
    """All (i, j, cos) with i < j and cosine > thresh. Rows are L2-normalised here (no self-pairs)."""
    X = X.astype(np.float32)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    out = []
    for s in range(0, len(X), block):
        S = X[s:s + block] @ X.T
        for i, j in zip(*np.where(S > thresh)):
            a = s + int(i)
            if j > a:
                out.append((a, int(j), float(S[i, j])))
    return out


def phash(path) -> imagehash.ImageHash:
    return imagehash.phash(Image.open(path).convert("RGB"))


def phash_distance(a, b) -> int:
    return int(a - b)


def old_method_pairs(X: np.ndarray, ids: np.ndarray, thresh: float = THRESH) -> set[tuple]:
    """Re-implementation of retrieval.index.near_duplicates (1-NN per item, kept only if id_a < id_b)."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    out = set()
    for s in range(0, len(Xn), 2048):
        S = Xn[s:s + 2048] @ Xn.T
        for r in range(S.shape[0]):
            S[r, s + r] = -2  # drop self
        nb = S.argmax(1)
        sc = S[np.arange(len(nb)), nb]
        for r in np.where(sc > thresh)[0]:
            a, b = ids[s + r], ids[nb[r]]
            if a < b:
                out.add((a, b))
    return out


def reproduce_original(X: np.ndarray, ids: np.ndarray, thresh: float = THRESH) -> dict:
    """Run the exact original code path (FAISS, k=2, take neighbour 1) and count the tie effect."""
    from catalog_lens.retrieval.index import ProductIndex  # faiss only; this module never imports torch
    s, nb = ProductIndex(X, ids).search(X, 2)
    p = pd.DataFrame({"a": ids, "b": nb[:, 1], "c": s[:, 1]})
    return {"original_code_pairs": int(((p.c > thresh) & (p.a < p.b)).sum()),
            "items_whose_neighbour0_was_a_tied_twin_not_itself": int((nb[:, 0] != ids).sum()),
            "self_pairs_returned_as_neighbour1": int(((p.c > thresh) & (p.a == p.b)).sum())}


def reconcile(pairs_ids: set[tuple], old: set[tuple], ids_in_pairs: Counter) -> dict:
    return {"all_pairs_i_lt_j": len(pairs_ids), "old_method_pairs": len(old),
            "old_subset_of_all": old <= pairs_ids,
            "items_in_any_pair": len(ids_in_pairs),
            "items_with_more_than_one_twin": sum(1 for v in ids_in_pairs.values() if v > 1),
            "pairs_missed_by_old_method": len(pairs_ids - old)}


def pair_table(meta: pd.DataFrame, ids, raw, hashes: dict) -> pd.DataFrame:
    """One row per pair: CLIP cosine, pHash distance + bucket, which metadata fields differ. `meta` is indexed by id."""
    sim = {(min(ids[i], ids[j]), max(ids[i], ids[j])): c for i, j, c in raw}
    rows = []
    for (a, b), c in sorted(sim.items(), key=lambda kv: -kv[1]):
        A, B = meta.loc[a], meta.loc[b]
        d = phash_distance(hashes[a], hashes[b])
        diffs = [f for f in FIELDS if f in meta.columns and A[f] != B[f]]
        rows.append({"id_a": a, "id_b": b, "clip_cosine": round(c, 4), "phash_distance": d,
                     "bucket": "identical_photo" if d <= PHASH_IDENTICAL else "similar_photo",
                     "differing_fields": ",".join(diffs), "n_differing": len(diffs),
                     "same_title": A["title"] == B["title"], "title_a": A["title"], "title_b": B["title"],
                     **{f"{f}_a": A.get(f) for f in FIELDS}, **{f"{f}_b": B.get(f) for f in FIELDS},
                     "image_a": A["image_path"], "image_b": B["image_path"]})
    cols = ["id_a", "id_b", "clip_cosine", "phash_distance", "bucket", "differing_fields", "n_differing", "same_title"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def main():
    cfg = load_config()
    res = cfg["paths"]["results"]
    tr = pd.read_parquet(ROOT / "data" / "train.parquet").set_index("id")
    X, ids = load_embeddings("train", "image", cfg)
    raw = all_pairs(X)
    norm_note = {"embeddings_already_unit_norm": bool(np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-3))}

    pair_ids = {(min(ids[i], ids[j]), max(ids[i], ids[j])) for i, j, _ in raw}
    old = old_method_pairs(X.astype(np.float32), ids)
    deg = Counter([a for a, _ in pair_ids] + [b for _, b in pair_ids])
    rec = reconcile(pair_ids, old, deg) | norm_note | reproduce_original(X, ids)
    # how many missed pairs are explained by "item's single nearest neighbour was someone else"
    rec["explanation"] = ("Two effects in retrieval.index.near_duplicates. (1) It keeps only each item's single nearest "
                          "neighbour (search k=2, assumes neighbour 0 is the item itself) and keeps the pair only if "
                          "id_a < id_b, so groups of 3+ near-identical photos collapse and non-mutual pairs can drop: "
                          "403 -> 275. (2) For pixel-identical photos the twin ties the item at cosine 1.0 and FAISS can "
                          "return the twin as neighbour 0 and the item itself as neighbour 1; that self-pair fails "
                          "id_a < id_b and is dropped: 275 -> 222. Threshold, normalisation and split are identical.")

    hashes = {}
    need = sorted({x for p in pair_ids for x in p})
    for i in need:
        hashes[i] = phash(ROOT / tr.loc[i, "image_path"])

    df = pair_table(tr, ids, raw, hashes)
    df.to_csv(res / "integrity_pairs.csv", index=False)

    def by_field(sub):
        return {f: int(sub.differing_fields.str.split(",").apply(lambda L: f in L).sum()) for f in FIELDS}

    summary = {"threshold_clip_cosine": THRESH, "phash_identical_max_distance": PHASH_IDENTICAL,
               "n_pairs": len(df), "reconciliation": rec,
               "buckets": {b: {"n_pairs": int((df.bucket == b).sum()),
                               "n_with_any_field_differing": int(((df.bucket == b) & (df.n_differing > 0)).sum()),
                               "by_differing_field": by_field(df[df.bucket == b])}
                           for b in ("identical_photo", "similar_photo")},
               "any_field_differing": int((df.n_differing > 0).sum()),
               "by_differing_field": by_field(df), "same_title": int(df.same_title.sum())}
    (res / "integrity_pairs_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    cols = ["clip_cosine", "phash_distance", "differing_fields", "title_a", "title_b"]
    for b in ("identical_photo", "similar_photo"):
        print(f"\n== {b} (10 examples) ==")
        print(df[df.bucket == b][cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
