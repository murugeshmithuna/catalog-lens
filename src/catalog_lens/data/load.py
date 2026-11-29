"""Load the prepared splits."""
import pandas as pd

from catalog_lens.config import load_config


def load_splits(cfg: dict | None = None) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Return ({'train','val','test'} -> DataFrame, sorted class labels)."""
    cfg = cfg or load_config()
    data = cfg["paths"]["data"]
    splits = {n: pd.read_parquet(data / f"{n}.parquet") for n in ("train", "val", "test")}
    labels = sorted(splits["train"][cfg["target"]].unique())
    return splits, labels
