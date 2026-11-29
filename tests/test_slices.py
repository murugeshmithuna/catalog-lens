import numpy as np
import pandas as pd
import pytest

from catalog_lens.eval.skin_tone_proxy import estimate, ita_bucket, ita_degrees, srgb_to_lab
from catalog_lens.eval.slices import slice_table


def test_slice_metrics_match_hand_calc():
    # group A: perfect (macro-F1 1.0); group B: true a,a,b,b pred a,b,b,b ->
    # a: P=1 R=.5 F1=2/3 ; b: P=2/3 R=1 F1=.8 ; macro=(2/3+.8)/2
    df = pd.DataFrame({"g": ["A"] * 4 + ["B"] * 4, "y": list("abab") + list("aabb"), "p": list("abab") + list("abbb")})
    t = slice_table(df, "g", "y", "p", ["a", "b"], seed=0)
    assert t["slices"]["A"]["macro_f1"] == pytest.approx(1.0)
    assert t["slices"]["B"]["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert t["slices"]["B"]["too_small_to_conclude"] and t["largest_gap"] is None


def test_absent_class_does_not_penalize_slice():
    # slice C only contains class a and is predicted perfectly -> 1.0, not 0.5
    df = pd.DataFrame({"g": ["C"] * 3, "y": list("aaa"), "p": list("aaa")})
    assert slice_table(df, "g", "y", "p", ["a", "b"], seed=0)["slices"]["C"]["macro_f1"] == pytest.approx(1.0)


def test_lab_reference_values():
    white = srgb_to_lab(np.array([255, 255, 255], dtype=np.uint8))
    assert white[0] == pytest.approx(100, abs=0.01) and abs(white[1]) < 0.01 and abs(white[2]) < 0.01
    # sRGB (255,0,0) -> Lab ~ (53.24, 80.09, 67.20)
    red = srgb_to_lab(np.array([255, 0, 0], dtype=np.uint8))
    assert red == pytest.approx([53.24, 80.09, 67.20], abs=0.05)


def test_ita_reference():
    assert ita_degrees(60, 10) == pytest.approx(45.0)   # arctan(10/10)
    assert ita_degrees(50, 15) == pytest.approx(0.0)
    assert ita_bucket(45) == "lighter" and ita_bucket(25) == "medium" and ita_bucket(0) == "deeper"


def test_undetermined_when_no_skin(tmp_path):
    from PIL import Image
    p = tmp_path / "blue.jpg"
    Image.new("RGB", (60, 80), (20, 40, 200)).save(p)
    assert estimate(p)["bucket"] == "undetermined" and estimate(p)["ita"] is None
