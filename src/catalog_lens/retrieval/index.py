"""FAISS similar-product retrieval over CLIP embeddings.

Run: python -m catalog_lens.retrieval.index
"""
import json
import time

import numpy as np
import pandas as pd

from catalog_lens.config import load_config
from catalog_lens.data.load import load_splits
from catalog_lens.embeddings.store import load_embeddings

KINDS = ("image", "text", "combined")


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def combine(img: np.ndarray, txt: np.ndarray) -> np.ndarray:
    return normalize((img + txt) / 2)


class ProductIndex:
    """Exact inner-product index; with unit vectors, inner product == cosine similarity.

    backend="faiss": FAISS IndexFlatIP (offline build/eval).
    backend="numpy": brute-force matrix product with identical results. Used by the API because on macOS the
    faiss-cpu and torch wheels each bundle libomp, and loading both in one process aborts (OMP Error #15).
    """

    def __init__(self, vectors: np.ndarray, ids: np.ndarray, backend: str = "faiss"):
        self.vectors = normalize(vectors)
        self.ids = np.asarray(ids)
        self.backend = backend
        if backend == "faiss":
            import faiss
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)

    def search(self, queries: np.ndarray, k: int):
        q = normalize(np.atleast_2d(queries))
        if self.backend == "faiss":
            scores, idx = self.index.search(q, k)
        else:
            sims = q @ self.vectors.T
            idx = np.argpartition(-sims, kth=min(k, sims.shape[1] - 1), axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sims, idx, 1), axis=1)
            idx = np.take_along_axis(idx, order, 1)
            scores = np.take_along_axis(sims, idx, 1)
        return scores, self.ids[idx]

    def query(self, vector: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        s, i = self.search(vector, k)
        return [(int(a), float(b)) for a, b in zip(i[0], s[0])]

    def save(self, path):
        np.save(str(path) + "_vectors.npy", self.vectors)
        np.save(str(path) + "_ids.npy", self.ids)
        if self.backend == "faiss":
            import faiss
            faiss.write_index(self.index, str(path) + ".faiss")

    @classmethod
    def load(cls, path, backend: str = "numpy"):
        return cls(np.load(str(path) + "_vectors.npy"), np.load(str(path) + "_ids.npy"), backend=backend)


def vectors(split: str, kind: str, cfg):
    if kind == "combined":
        img, ids = load_embeddings(split, "image", cfg)
        txt, _ = load_embeddings(split, "text", cfg)
        return combine(img, txt), ids
    return load_embeddings(split, kind, cfg)


def retrieval_metrics(rel: np.ndarray) -> dict:
    """rel: (n_queries, k) boolean, True if the k-th result is relevant.
    recall@k here = share of queries with at least one relevant item in the top k (hit rate),
    the standard definition when each query has many relevant items."""
    first = np.where(rel.any(1), rel.argmax(1) + 1, np.inf)
    return {"recall@5": float(rel[:, :5].any(1).mean()), "recall@10": float(rel[:, :10].any(1).mean()),
            "precision@10": float(rel[:, :10].mean()), "mrr@10": float((1 / first).mean())}


def main():
    cfg = load_config()
    art, res = cfg["paths"]["artifacts"], cfg["paths"]["results"]
    splits, _ = load_splits(cfg)
    tr, va = splits["train"].set_index("id"), splits["val"].set_index("id")
    (art / "index").mkdir(parents=True, exist_ok=True)
    out = {}
    for kind in KINDS:
        Xtr, tr_ids = vectors("train", kind, cfg)
        Xva, va_ids = vectors("val", kind, cfg)
        idx = ProductIndex(Xtr, tr_ids)
        idx.save(art / "index" / kind)
        t0 = time.perf_counter()
        _, got = idx.search(Xva, 10)
        batch_ms = (time.perf_counter() - t0) * 1000
        lat = []
        for q in Xva[:500]:
            t0 = time.perf_counter()
            idx.search(q, 10)
            lat.append((time.perf_counter() - t0) * 1000)
        q_at, r_at = va.loc[va_ids, "articleType"].to_numpy(dtype=object), tr.loc[got.ravel(), "articleType"].to_numpy(dtype=object).reshape(got.shape)
        q_col, r_col = va.loc[va_ids, "baseColour"].to_numpy(dtype=object), tr.loc[got.ravel(), "baseColour"].to_numpy(dtype=object).reshape(got.shape)
        rel = r_at == q_at[:, None]
        strict = rel & (r_col == q_col[:, None])
        out[kind] = {"same_articleType": retrieval_metrics(rel), "same_articleType_and_colour": retrieval_metrics(strict),
                     "latency_ms_single_query": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))},
                     "batch_search_ms_all_val": round(batch_ms, 1), "n_queries": len(va_ids), "index_size": len(tr_ids)}
        m = out[kind]["same_articleType"]
        print(f"{kind:<9} R@5={m['recall@5']:.4f} R@10={m['recall@10']:.4f} MRR={m['mrr@10']:.4f} "
              f"strict R@10={out[kind]['same_articleType_and_colour']['recall@10']:.4f} "
              f"p95={out[kind]['latency_ms_single_query']['p95']:.2f}ms")
    (res / "retrieval_val.json").write_text(json.dumps(out, indent=2))
    near_duplicates(cfg, splits)


def near_duplicates(cfg, splits, thresh=0.98, top=20):
    """Most similar image pairs within train, plus how many val/test items have a >thresh twin in train."""
    res = cfg["paths"]["results"]
    Xtr, ids = load_embeddings("train", "image", cfg)
    idx = ProductIndex(Xtr, ids)
    s, nb = idx.search(Xtr, 2)  # neighbour 0 is the item itself
    pairs = pd.DataFrame({"id_a": ids, "id_b": nb[:, 1], "cosine": s[:, 1]})
    pairs = pairs[(pairs.cosine > thresh) & (pairs.id_a < pairs.id_b)].sort_values("cosine", ascending=False)
    tr = splits["train"].set_index("id")
    n_pairs = len(pairs)
    top_pairs = pairs.head(top).copy()
    for c in ("title", "articleType", "baseColour", "usage"):
        top_pairs[f"{c}_a"] = tr.loc[top_pairs.id_a, c].values
        top_pairs[f"{c}_b"] = tr.loc[top_pairs.id_b, c].values
    top_pairs["same_title"] = top_pairs.title_a == top_pairs.title_b
    top_pairs["same_usage"] = top_pairs.usage_a == top_pairs.usage_b
    top_pairs["human_verdict"] = ""
    top_pairs.to_csv(res / "near_duplicates.csv", index=False)

    leak = {}
    for split in ("val", "test"):
        X, sid = load_embeddings(split, "image", cfg)
        sc, nb = idx.search(X, 1)
        df = splits[split].set_index("id").loc[sid]
        twin = tr.loc[nb[:, 0]]
        mask = sc[:, 0] > thresh
        leak[split] = {"n": len(sid), f"image_cosine_gt_{thresh}": int(mask.sum()),
                       "share": float(mask.mean()),
                       "same_title_in_train": int(df["title"].isin(set(tr["title"])).sum()),
                       "twin_has_same_usage": float((twin["usage"].values[mask] == df["usage"].values[mask]).mean()) if mask.any() else None}
    summary = {"train_pairs_above_thresh": n_pairs, "threshold": thresh, "cross_split": leak}
    (res / "near_duplicates_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(top_pairs[["cosine", "title_a", "title_b", "same_usage"]].head(10).to_string())


if __name__ == "__main__":
    main()
