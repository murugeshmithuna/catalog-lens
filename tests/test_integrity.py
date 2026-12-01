"""Listing-integrity tests (P13-P15). The real-CLIP colour test is marked slow (downloads weights)."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from catalog_lens.config import ROOT
from catalog_lens.integrity.contradiction import (TextBank, apply_rule, check_items, choose_thresholds, same_family,
                                                  stated_rank_and_margin)
from catalog_lens.integrity.duplicates import all_pairs, phash, phash_distance
from catalog_lens.integrity.reused_photo import flag_pairs, severity


def test_phash_self_distance_zero(tmp_path):
    rng = np.random.default_rng(0)
    p = tmp_path / "x.png"
    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(p)
    assert phash_distance(phash(p), phash(p)) == 0


def test_phash_separates_different_images(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    for seed, path in ((1, a), (2, b)):
        Image.fromarray(np.random.default_rng(seed).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(path)
    assert phash_distance(phash(a), phash(b)) > 4


def test_all_pairs_toy_matrix():
    X = np.array([[1, 0, 0], [0.999, 0.01, 0], [0, 1, 0], [0, 0.999, 0.02], [0, 0, 1]], dtype=np.float32)
    got = {(i, j) for i, j, _ in all_pairs(X, thresh=0.98, block=2)}
    assert got == {(0, 1), (2, 3)}  # i<j only, no self-pairs, normalisation applied


def test_all_pairs_counts_every_pair_in_a_group():
    X = np.ones((4, 3), dtype=np.float32)  # 4 identical vectors -> 4*3/2 pairs (the old 1-NN method undercounts)
    assert len(all_pairs(X)) == 6


@pytest.mark.parametrize("diff,want", [({"articleType"}, "high"), ({"subCategory", "baseColour"}, "high"),
                                       ({"gender", "baseColour"}, "medium"), ({"baseColour"}, "low"), ({"season"}, None), (set(), None)])
def test_severity_rules(diff, want):
    assert severity(diff) == want


def test_flag_pairs_sorts_and_filters():
    rows = pd.DataFrame({"differing_fields": ["baseColour", "articleType,subCategory", "season", "gender", None],
                         "clip_cosine": [1.0, 0.99, 1.0, 1.0, 1.0]})
    f = flag_pairs(rows)
    assert list(f.severity) == ["high", "medium", "low"]
    assert (f.status == "suspected_reused_photo").all() and (f.human_verdict == "").all()


def test_rank_and_margin_with_families():
    s = np.array([5.0, 9.0, 1.0])
    assert stated_rank_and_margin(s, ["Blue", "Navy Blue", "Red"], "Blue") == (1, 4.0, "Navy Blue")
    assert stated_rank_and_margin(s, ["Blue", "Navy Blue", "Red"], "Blue", same_family) == (0, 0.0, "Navy Blue")


def test_threshold_choice_hits_target_and_rule_respects_topk():
    rng = np.random.default_rng(0)
    n = 1000
    chk = pd.DataFrame({"id": np.arange(n), "field": "colour", "rank": rng.integers(0, 10, n), "margin": rng.random(n) * 20})
    thr = choose_thresholds(chk, n, target=0.02)
    rate = chk[apply_rule(chk, thr)].id.nunique() / n
    assert abs(rate - 0.02) < 0.005
    top = chk.assign(rank=0, margin=100.0)
    assert not apply_rule(top, thr).any()  # in the top-k -> never flagged, whatever the margin


def _fake_encoder(prompts):
    """Toy 'CLIP': a prompt's embedding is a one-hot on the colour word it contains."""
    words = ["red", "blue", "green", "black"]
    return np.array([[float(w in p.split()) for w in words] + [0.01] for p in prompts])


def test_check_items_flags_red_labelled_blue_with_fake_encoder():
    df = pd.DataFrame([{"id": 1, "baseColour": "Blue", "articleType": "Tshirts", "masterCategory": "Apparel", "gender": "Men"}])
    X = np.array([[1.0, 0, 0, 0, 0.01]])  # image "is" red
    vocab = {"colours": ["Red", "Blue", "Green", "Black"], "types": {}}
    chk = check_items(df, X, vocab, TextBank(_fake_encoder))
    r = chk.iloc[0]
    assert (r.field, r.clip_top) == ("colour", "Red") and r["rank"] >= 1 and r.margin > 0
    assert apply_rule(chk.assign(rank=5), {"colour": 0.0, "articleType": 1e9, "gender": 1e9}).all()


COLOURS_SEEN_50X_IN_TRAIN = ["Black", "White", "Blue", "Brown", "Grey", "Red", "Green", "Pink", "Navy Blue", "Purple", "Silver",
                             "Yellow", "Beige", "Gold", "Maroon", "Orange", "Olive", "Cream", "Steel", "Charcoal", "Peach",
                             "Off White", "Skin", "Lavender", "Grey Melange", "Khaki", "Magenta", "Teal", "Tan", "Mustard",
                             "Bronze", "Copper", "Rust"]


@pytest.mark.slow
def test_real_clip_flags_solid_red_image_labelled_blue():
    from catalog_lens.embeddings.clip_embed import embed_images
    X = embed_images([Image.new("RGB", (128, 128), (220, 20, 20))])
    df = pd.DataFrame([{"id": 1, "baseColour": "Blue", "articleType": "Tshirts", "masterCategory": "Apparel", "gender": "Men"}])
    vocab = {"colours": COLOURS_SEEN_50X_IN_TRAIN, "types": {}}
    chk = check_items(df, X, vocab, TextBank())
    frozen = json.loads((ROOT / "results" / "contradiction_thresholds.json").read_text())["margin_thresholds"]
    assert chk.iloc[0].clip_top == "Red"
    assert apply_rule(chk, frozen).all()


def test_wilson_and_scoring_on_synthetic_review():
    import importlib.util
    from catalog_lens.config import ROOT as _R
    spec = importlib.util.spec_from_file_location("score_review", _R / "scripts" / "score_review.py")
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    p, lo, hi = sr.wilson(8, 10)
    assert p == 0.8 and 0.49 < lo < 0.5 and 0.94 < hi < 0.95  # textbook Wilson interval for 8/10
    key = pd.DataFrame({"review_id": range(1, 9), "detector": ["contradiction"] * 4 + ["reused_photo"] * 4,
                        "flagged": [True, True, False, False, True, True, False, False],
                        "stratum": ["flagged", "flagged", "random_nonflagged", "random_nonflagged", "high", "low",
                                    "random_nonflagged", "random_nonflagged"]})
    sheet = pd.DataFrame({"review_id": range(1, 9),
                          "human_verdict": ["real_error", "legit", "legit", "unsure", "real_error", "legit", "legit", "legit"]})
    pops = {"contradiction": {"split": "test", "n_listings": 100, "n_flagged_listings": 10, "n_nonflagged_listings": 90},
            "reused_photo": {"split": "train", "n_listings": 100, "n_flagged_pairs": 10, "flagged_by_stratum": {"high": 2, "low": 8},
                             "n_nonflagged_listings": 80}}
    out = sr.score(sheet, key, pops)
    assert out["contradiction"]["precision"]["rate"] == 0.5 and out["contradiction"]["random_nonflagged_miss_rate"]["unsure"] == 1
    assert out["contradiction"]["affected_estimate"]["estimate"] == 5.0
    assert abs(out["reused_photo"]["precision"]["rate"] - 0.2) < 1e-9  # 2/10 weight on a 100% stratum, 8/10 on 0%


def test_stage0_routing_and_missing_key():
    from catalog_lens.integrity.usability import RoboflowConfigError, parse_prediction, predict, read_config, route
    with pytest.raises(RoboflowConfigError, match="ROBOFLOW_API_KEY"):
        read_config({"ROBOFLOW_MODEL_ID": "catalog-usability/1"})
    with pytest.raises(RoboflowConfigError) as e:
        read_config({"ROBOFLOW_API_KEY": "secret-value-123"})
    assert "secret-value-123" not in str(e.value)  # the key never appears in errors

    class FakeClient:  # mocked Roboflow API
        answers = {"a.jpg": {"top": "unusable", "confidence": 0.91},
                   "b.jpg": {"predictions": [{"class": "on_model", "confidence": 0.8}, {"class": "detail_or_text", "confidence": 0.2}]},
                   "c.jpg": {"predictions": {"detail_or_text": {"confidence": 0.7}, "product_only": {"confidence": 0.3}}}}

        def infer(self, path, model_id):
            if path == "boom.jpg":
                raise TimeoutError
            return self.answers[path]

    out = route(predict(["a.jpg", "b.jpg", "c.jpg", "boom.jpg"], FakeClient(), "catalog-usability/1"))
    assert list(out.usability) == ["unusable", "on_model", "detail_or_text", ""]
    assert list(out.stage0_bucket) == ["stage0_unusable", "usable", "stage0_detail_or_text", "usable"]  # failures fail open
    assert list(out.skip_colour_check) == [True, False, True, False] and out.error.iloc[3] == "TimeoutError"
    assert parse_prediction([{"top": "product_only", "confidence": 0.5}]) == ("product_only", 0.5)


def test_stage0_skips_colour_check():
    df = pd.DataFrame([{"id": 1, "baseColour": "Blue", "articleType": "Tshirts", "masterCategory": "Apparel", "gender": "Men"}] * 2)
    X = np.array([[1.0, 0, 0, 0, 0.01]] * 2)
    chk = check_items(df.assign(id=[1, 2]), X, {"colours": ["Red", "Blue", "Green", "Black"], "types": {}},
                      TextBank(_fake_encoder), skip_colour=np.array([True, False]))
    assert list(chk.id) == [2]


def test_usability_local_split_keeps_rare_classes_in_train():
    import pandas as pd
    from catalog_lens.integrity.usability_local import split_labels
    lab = pd.DataFrame({"id": range(42), "label": ["product_only"] * 20 + ["on_model"] * 20 + ["unusable"] * 2,
                        "labeler": "ai:test"})
    s = split_labels(lab)
    assert len(s) == 42 and set(s.split) == {"train", "valid", "test"}
    assert set(s[s.label == "unusable"].split) == {"train"}
