"""Estimated APPARENT skin tone from pixels (research-only proxy; see docs/MODEL_CARD.md caveats).

Method: YCrCb skin mask (Chai & Ngan 1999 thresholds: 133<=Cr<=173, 77<=Cb<=127) on the whole image,
then the Individual Typology Angle (ITA = arctan((L* - 50) / b*) in degrees) from the median CIELAB of skin
pixels. ITA buckets (coarsened from Chardon et al. 1991): lighter > 41, medium 10..41, deeper <= 10.
Images with too few skin pixels are 'undetermined' and excluded. This is NOT identity, race, or ethnicity.
"""
import numpy as np
from PIL import Image

MIN_SKIN_PIXELS = 150
MIN_SKIN_FRACTION = 0.03
BUCKETS = ("lighter", "medium", "deeper")


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb uint8 (..., 3) -> CIELAB (D65), standard sRGB formulas."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    e, k = 216 / 24389, 24389 / 27
    f = np.where(xyz > e, np.cbrt(xyz), (k * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ita_degrees(L: float, b: float) -> float:
    return float(np.degrees(np.arctan2(L - 50, b)))


def ita_bucket(ita: float) -> str:
    if ita > 41:
        return "lighter"
    if ita > 10:
        return "medium"
    return "deeper"


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    ycrcb = np.asarray(Image.fromarray(rgb).convert("YCbCr"), dtype=np.int32)
    cb, cr = ycrcb[..., 1], ycrcb[..., 2]
    return (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)


def estimate(path) -> dict:
    rgb = np.asarray(Image.open(path).convert("RGB"))
    m = skin_mask(rgb)
    n, frac = int(m.sum()), float(m.mean())
    if n < MIN_SKIN_PIXELS or frac < MIN_SKIN_FRACTION:
        return {"skin_pixels": n, "skin_fraction": frac, "ita": None, "bucket": "undetermined"}
    L, _, b = np.median(srgb_to_lab(rgb[m]), axis=0)
    ita = ita_degrees(L, b)
    return {"skin_pixels": n, "skin_fraction": frac, "ita": ita, "bucket": ita_bucket(ita)}
