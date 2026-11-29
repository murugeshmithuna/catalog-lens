"""Download, clean, filter and split the fashion dataset.

Run: python -m catalog_lens.data.prepare
"""
import hashlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset, load_dataset_builder
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from catalog_lens.config import load_config
from catalog_lens.utils import set_seed

TEXT_COLS = ["title", "gender", "masterCategory", "subCategory", "articleType", "baseColour", "season", "usage"]

LICENSE_NOTE = (
    "The Hugging Face mirror ashraq/fashion-product-images-small has no license in its dataset card. "
    "It is a resized copy of the Kaggle 'Fashion Product Images (Small)' dataset by Param Aggarwal "
    "(https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), "
    "originally scraped from Myntra product listings. The license must be confirmed on the Kaggle page "
    "before redistribution; this repo does not redistribute images."
)


def write_data_card(cfg: dict, results: Path) -> None:
    info = load_dataset_builder(cfg["dataset"]).info
    card = {
        "dataset": cfg["dataset"],
        "hf_license_field": info.license or None,
        "hf_citation_field": info.citation or None,
        "license_to_cite": LICENSE_NOTE,
        "source": "https://huggingface.co/datasets/" + cfg["dataset"],
    }
    (results / "data_card.json").write_text(json.dumps(card, indent=2))
    print("license field on HF card:", repr(info.license))


def build_table(ds, img_dir: Path) -> pd.DataFrame:
    """Save images to disk and return the metadata table. Images are kept at native resolution
    (60x80 in this dataset); resizing to cfg.image_size happens at load time (see docs/DECISIONS.md)."""
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ex in tqdm(ds, desc="saving images"):
        img = ex["image"].convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        data = buf.getvalue()
        path = img_dir / f"{ex['id']}.jpg"
        if not path.exists():
            path.write_bytes(data)
        rows.append({
            "id": int(ex["id"]),
            "image_path": str(path.relative_to(img_dir.parent.parent)),
            "image_md5": hashlib.md5(img.tobytes()).hexdigest(),
            "title": ex["productDisplayName"],
            **{c: ex[c] for c in TEXT_COLS if c != "title"},
        })
    return pd.DataFrame(rows)


def clean(df: pd.DataFrame, target: str, min_count: int) -> tuple[pd.DataFrame, dict]:
    log = {"raw_rows": len(df)}
    for c in TEXT_COLS:
        df[c] = df[c].where(df[c].notna(), None)
        df[c] = df[c].map(lambda s: " ".join(str(s).split()) if s is not None else None)
        df[c] = df[c].replace({"": None, "NA": None, "nan": None})

    n = len(df)
    df = df.dropna(subset=[target, "title"])
    log["dropped_missing_target_or_title"] = n - len(df)

    n = len(df)
    df = df.drop_duplicates(subset=["title", "image_md5"])
    log["dropped_exact_duplicate_title_and_image"] = n - len(df)

    counts = df[target].value_counts()
    rare = counts[counts < min_count]
    n = len(df)
    df = df[~df[target].isin(rare.index)]
    log["dropped_rare_class_rows"] = n - len(df)
    log["dropped_classes"] = {k: int(v) for k, v in rare.items()}
    log["min_class_count"] = min_count

    kept = df[target].value_counts()
    log["final_rows"] = len(df)
    log["final_classes"] = {k: int(v) for k, v in kept.items()}
    log["imbalance_ratio_largest_over_smallest"] = round(kept.max() / kept.min(), 2)
    return df.reset_index(drop=True), log


def split(df: pd.DataFrame, target: str, fracs: dict, seed: int) -> dict[str, pd.DataFrame]:
    train, rest = train_test_split(df, train_size=fracs["train"], stratify=df[target], random_state=seed)
    val_share = fracs["val"] / (fracs["val"] + fracs["test"])
    val, test = train_test_split(rest, train_size=val_share, stratify=rest[target], random_state=seed)
    return {"train": train, "val": val, "test": test}


def main(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path)
    set_seed(cfg["seed"])
    data, results = cfg["paths"]["data"], cfg["paths"]["results"]
    data.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    target = cfg["target"]

    write_data_card(cfg, results)
    ds = load_dataset(cfg["dataset"], split="train")
    print("columns:", ds.column_names, "| rows:", ds.num_rows)

    df = build_table(ds, data / "images")
    df, log = clean(df, target, cfg["min_class_count"])

    if cfg.get("subset_size"):
        df, _ = train_test_split(df, train_size=cfg["subset_size"], stratify=df[target], random_state=cfg["seed"])
        log["subset_size"] = len(df)

    splits = split(df, target, cfg["split"], cfg["seed"])
    dist = {}
    for name, part in splits.items():
        part.drop(columns=["image_md5"]).to_parquet(data / f"{name}.parquet", index=False)
        dist[name] = {k: int(v) for k, v in part[target].value_counts().items()}
        log[f"{name}_rows"] = len(part)

    (results / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    (results / "class_distribution.json").write_text(json.dumps(dist, indent=2))

    classes = list(log["final_classes"])
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.27
    for i, name in enumerate(splits):
        ax.bar([j + (i - 1) * w for j in range(len(classes))], [dist[name].get(c, 0) for c in classes], w, label=name)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yscale("log")
    ax.set_ylabel("count (log scale)")
    ax.set_title(f"Class distribution of '{target}' per split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "class_distribution.png", dpi=120)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
