import numpy as np

from catalog_lens.retrieval.index import ProductIndex, combine, retrieval_metrics


def test_self_is_top1():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 32)).astype(np.float32)
    idx = ProductIndex(X, np.arange(1000, 1100))
    top = idx.query(X[17], k=3)
    assert top[0][0] == 1017 and abs(top[0][1] - 1.0) < 1e-5


def test_combined_is_unit_norm():
    rng = np.random.default_rng(1)
    c = combine(rng.normal(size=(5, 8)), rng.normal(size=(5, 8)))
    assert np.allclose(np.linalg.norm(c, axis=1), 1, atol=1e-5)


def test_retrieval_metrics_by_hand():
    rel = np.zeros((2, 10), bool)
    rel[0, 2] = True   # first hit at rank 3 -> RR 1/3
    rel[1, 7] = True   # first hit at rank 8 -> outside @5
    m = retrieval_metrics(rel)
    assert m["recall@5"] == 0.5 and m["recall@10"] == 1.0
    assert abs(m["mrr@10"] - (1 / 3 + 1 / 8) / 2) < 1e-9


PARITY = """
import numpy as np
from catalog_lens.retrieval.index import ProductIndex
rng = np.random.default_rng(2)
X, Q = rng.normal(size=(500, 16)), rng.normal(size=(20, 16))
s1, i1 = ProductIndex(X, np.arange(500), "faiss").search(Q, 10)
s2, i2 = ProductIndex(X, np.arange(500), "numpy").search(Q, 10)
assert (i1 == i2).all() and np.allclose(s1, s2, atol=1e-5)
q = ProductIndex(X, np.arange(500), "faiss").query(X[3], 1)
assert q[0][0] == 3 and abs(q[0][1] - 1) < 1e-5
print("ok")
"""


def test_numpy_backend_matches_faiss():
    # Runs in a fresh process: faiss-cpu and torch bundle different OpenMP runtimes and segfault when loaded
    # in one process on macOS, and other test modules import torch.
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c", PARITY], capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]
