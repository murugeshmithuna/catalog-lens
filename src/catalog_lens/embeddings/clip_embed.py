"""Frozen pre-trained CLIP image + text embeddings, cached to disk.

Run: python -m catalog_lens.embeddings.clip_embed          (embed all splits)
     python -m catalog_lens.embeddings.clip_embed --sanity (nearest-neighbour eyeball check)
"""
import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

from catalog_lens.config import ROOT, load_config
from catalog_lens.data.load import load_splits
from catalog_lens.utils import get_device, set_seed

MODEL_NAME, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"


@lru_cache(maxsize=1)
def load_clip(device: str | None = None):
    device = device or str(get_device())
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model.eval().to(device)
    return model, preprocess, open_clip.get_tokenizer(MODEL_NAME), device


@torch.no_grad()
def embed_images(images: list[Image.Image], batch_size: int = 128) -> np.ndarray:
    model, preprocess, _, device = load_clip()
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.stack([preprocess(im.convert("RGB")) for im in images[i:i + batch_size]]).to(device)
        out.append(torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def embed_texts(texts: list[str], batch_size: int = 256) -> np.ndarray:
    model, _, tokenizer, device = load_clip()
    out = []
    for i in range(0, len(texts), batch_size):
        tok = tokenizer(list(texts[i:i + batch_size])).to(device)
        out.append(torch.nn.functional.normalize(model.encode_text(tok).float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def emb_dir(cfg) -> Path:
    return cfg["paths"]["artifacts"] / "embeddings"


def load_embeddings(split: str, kind: str, cfg=None) -> tuple[np.ndarray, np.ndarray]:
    d = emb_dir(cfg or load_config())
    return np.load(d / f"{split}_{kind}.npy"), np.load(d / f"{split}_ids.npy")


def run(cfg) -> None:
    set_seed(cfg["seed"])
    splits, _ = load_splits(cfg)
    d = emb_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    _, _, _, device = load_clip()
    stats = {"model": f"{MODEL_NAME}/{PRETRAINED}", "device": device, "splits": {}}
    for name, df in splits.items():
        chunk, img_parts = 2048, []
        t0 = time.perf_counter()
        for i in tqdm(range(0, len(df), chunk), desc=f"{name} images"):
            imgs = [Image.open(ROOT / p) for p in df["image_path"].iloc[i:i + chunk]]
            img_parts.append(embed_images(imgs))
        img = np.concatenate(img_parts)
        t_img = time.perf_counter() - t0
        t0 = time.perf_counter()
        txt = embed_texts(df["title"].tolist())
        t_txt = time.perf_counter() - t0
        np.save(d / f"{name}_image.npy", img.astype(np.float32))
        np.save(d / f"{name}_text.npy", txt.astype(np.float32))
        np.save(d / f"{name}_ids.npy", df["id"].values)
        stats["splits"][name] = {"n": len(df), "image_items_per_sec": round(len(df) / t_img, 1),
                                 "text_items_per_sec": round(len(df) / t_txt, 1)}
        print(name, stats["splits"][name])
    stats["dim"] = int(img.shape[1])
    (cfg["paths"]["results"] / "embedding_run.json").write_text(json.dumps(stats, indent=2))


def sanity(cfg, k: int = 3, n: int = 5) -> None:
    splits, _ = load_splits(cfg)
    tr_e, tr_ids = load_embeddings("train", "image", cfg)
    va_e, va_ids = load_embeddings("val", "image", cfg)
    title = {**dict(zip(splits["train"]["id"], splits["train"]["title"])),
             **dict(zip(splits["val"]["id"], splits["val"]["title"]))}
    rng = np.random.default_rng(cfg["seed"])
    for qi in rng.choice(len(va_ids), n, replace=False):
        sims = tr_e @ va_e[qi]
        top = np.argsort(-sims)[:k]
        print(f"\nQUERY  {title[va_ids[qi]]}")
        for j in top:
            print(f"  {sims[j]:.3f}  {title[tr_ids[j]]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    sanity(cfg) if a.sanity else run(cfg)
