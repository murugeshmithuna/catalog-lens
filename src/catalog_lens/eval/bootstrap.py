"""Bootstrap confidence intervals for a metric, and paired differences between two models."""
from typing import Callable

import numpy as np


def _indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_ci(y_true, y_pred, metric_fn: Callable, n: int = 1000, seed: int = 42, alpha: float = 0.05):
    """Return (point, low, high): point estimate and the percentile (1-alpha) CI from resampling rows."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    point = metric_fn(y_true, y_pred)
    stats = np.array([metric_fn(y_true[i], y_pred[i]) for i in _indices(len(y_true), n, seed)])
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(point), float(low), float(high)


def paired_bootstrap_diff(y_true, pred_a, pred_b, metric_fn: Callable, n: int = 1000, seed: int = 42,
                          alpha: float = 0.05):
    """CI of metric(A) - metric(B) using the SAME resampled rows for both models.
    Returns (point_diff, low, high, p_a_not_better) where the last is the share of resamples with diff <= 0."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    point = metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b)
    diffs = np.array([metric_fn(y_true[i], pred_a[i]) - metric_fn(y_true[i], pred_b[i])
                      for i in _indices(len(y_true), n, seed)])
    low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(point), float(low), float(high), float((diffs <= 0).mean())
