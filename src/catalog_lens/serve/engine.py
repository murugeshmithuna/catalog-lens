"""Inference engine behind the API: embeds an image + title, classifies usage, and searches similar products.

The engine is an object with a small interface so tests can use a tiny fixture engine (no 600 MB CLIP download).
"""
import datetime as dt
import subprocess
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from PIL import Image

from catalog_lens.config import ROOT
from catalog_lens.models.fusion_mlp import FusionMLP
from catalog_lens.retrieval.index import ProductIndex, combine


def model_version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=5).stdout.strip() or "nogit"
    except Exception:
        sha = "nogit"
    return f"{sha}-{dt.date.today().isoformat()}"


@dataclass
class Engine:
    embed_image: Callable[[Image.Image], np.ndarray]
    embed_text: Callable[[str], np.ndarray]
    classifier: torch.nn.Module
    labels: list[str]
    indexes: dict[str, ProductIndex]   # "image" | "text" | "combined"
    titles: dict[int, str]
    version: str

    def predict(self, image: Image.Image, title: str) -> list[tuple[str, float]]:
        x = np.concatenate([self.embed_image(image), self.embed_text(title)]).astype(np.float32)[None]
        with torch.no_grad():
            p = torch.softmax(self.classifier(torch.from_numpy(x)), 1).numpy()[0]
        order = np.argsort(-p)
        return [(self.labels[i], float(p[i])) for i in order]

    def similar(self, image: Image.Image | None, text: str | None, k: int) -> list[dict]:
        if image is not None and text:
            q, kind = combine(self.embed_image(image)[None], self.embed_text(text)[None])[0], "combined"
        elif image is not None:
            q, kind = self.embed_image(image), "image"
        else:
            q, kind = self.embed_text(text), "text"
        hits = self.indexes[kind].query(q, k)
        return [{"id": i, "title": self.titles.get(i, ""), "score": round(s, 4)} for i, s in hits]


def load_engine(cfg) -> Engine:
    """Production engine: frozen CLIP + the image+text fusion MLP + NumPy-backed indexes over train."""
    import pandas as pd

    from catalog_lens.embeddings.clip_embed import embed_images, embed_texts
    art = cfg["paths"]["artifacts"]
    ck = torch.load(art / "fusion_img_txt.pt", map_location="cpu")
    clf = FusionMLP(ck["in_dim"], len(ck["labels"]))
    clf.load_state_dict(ck["state_dict"])
    clf.eval()
    idx = {k: ProductIndex.load(art / "index" / k, backend="numpy") for k in ("image", "text", "combined")}
    train = pd.read_parquet(cfg["paths"]["data"] / "train.parquet", columns=["id", "title"])
    return Engine(embed_image=lambda im: embed_images([im])[0], embed_text=lambda t: embed_texts([t])[0],
                  classifier=clf, labels=ck["labels"], indexes=idx,
                  titles=dict(zip(train["id"].astype(int), train["title"])), version=model_version())


def fixture_engine(seed: int = 0, n_items: int = 20, dim: int = 512) -> Engine:
    """Tiny deterministic engine for tests/CI: pixel- and hash-based embeddings, random-init classifier."""
    rng = np.random.default_rng(seed)
    proj_img = rng.normal(size=(3 * 8 * 8, dim)).astype(np.float32)

    def emb_img(im: Image.Image) -> np.ndarray:
        v = np.asarray(im.convert("RGB").resize((8, 8)), dtype=np.float32).ravel() / 255.0 @ proj_img
        return v / (np.linalg.norm(v) + 1e-12)

    def emb_txt(t: str) -> np.ndarray:
        r = np.random.default_rng(abs(hash(t.lower())) % (2 ** 32))
        v = r.normal(size=dim).astype(np.float32)
        return v / np.linalg.norm(v)

    labels = ["Casual", "Ethnic", "Formal", "Smart Casual", "Sports"]
    torch.manual_seed(seed)
    clf = FusionMLP(2 * dim, len(labels)).eval()
    vec = rng.normal(size=(n_items, dim)).astype(np.float32)
    ids = np.arange(1000, 1000 + n_items)
    idx = {k: ProductIndex(vec, ids, backend="numpy") for k in ("image", "text", "combined")}
    return Engine(emb_img, emb_txt, clf, labels, idx, {int(i): f"Fixture product {i}" for i in ids}, "fixture-0")
