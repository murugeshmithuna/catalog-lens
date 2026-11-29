"""Split integrity tests. Skipped if `python -m catalog_lens.data.prepare` hasn't been run."""
import pandas as pd
import pytest

from catalog_lens.config import load_config

CFG = load_config()
DATA = CFG["paths"]["data"]
TARGET = CFG["target"]
NAMES = ["train", "val", "test"]

pytestmark = pytest.mark.skipif(not (DATA / "test.parquet").exists(), reason="data not prepared")


@pytest.fixture(scope="module")
def splits():
    return {n: pd.read_parquet(DATA / f"{n}.parquet") for n in NAMES}


def test_no_id_overlap(splits):
    ids = [set(splits[n]["id"]) for n in NAMES]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_every_split_has_every_class(splits):
    classes = set(pd.concat(splits.values())[TARGET])
    for n in NAMES:
        assert set(splits[n][TARGET]) == classes, n


def test_class_proportions_match(splits):
    props = {n: splits[n][TARGET].value_counts(normalize=True) for n in NAMES}
    for c in props["train"].index:
        vals = [props[n].get(c, 0.0) for n in NAMES]
        assert max(vals) - min(vals) < 0.02, (c, vals)


def test_no_rare_classes(splits):
    counts = pd.concat(splits.values())[TARGET].value_counts()
    assert counts.min() >= CFG["min_class_count"]
