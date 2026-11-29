"""Send 200 /predict and 200 /similar requests to the real engine on CPU; write results/api_latency.json.

Run: CATALOG_LENS_DEVICE=cpu python scripts/bench_api.py
"""
import json
import os
import platform
import time

os.environ.setdefault("CATALOG_LENS_DEVICE", "cpu")

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from catalog_lens.config import ROOT, load_config
from catalog_lens.serve.api import app

N = 200
cfg = load_config()
va = pd.read_parquet(cfg["paths"]["data"] / "val.parquet").sample(N, random_state=cfg["seed"])


def pct(xs):
    return {"p50": float(np.percentile(xs, 50)), "p95": float(np.percentile(xs, 95)), "mean": float(np.mean(xs))}


with TestClient(app) as c:
    for r in va.head(5).itertuples():  # warm-up, not measured
        c.post("/predict", files={"image": ("a.jpg", (ROOT / r.image_path).read_bytes(), "image/jpeg")}, data={"title": r.title})
    wall, server = [], []
    for r in va.itertuples():
        t0 = time.perf_counter()
        resp = c.post("/predict", files={"image": ("a.jpg", (ROOT / r.image_path).read_bytes(), "image/jpeg")},
                      data={"title": r.title})
        wall.append((time.perf_counter() - t0) * 1000)
        assert resp.status_code == 200, resp.text
        server.append(resp.json()["latency_ms"])
    sim_wall = []
    for r in va.itertuples():
        t0 = time.perf_counter()
        resp = c.post("/similar", files={"image": ("a.jpg", (ROOT / r.image_path).read_bytes(), "image/jpeg")},
                      data={"text": r.title, "k": "10"})
        sim_wall.append((time.perf_counter() - t0) * 1000)
        assert resp.status_code == 200
    out = {"device": os.environ["CATALOG_LENS_DEVICE"], "machine": f"{platform.system()} {platform.machine()}",
           "n_requests": N, "client": "FastAPI TestClient (in-process, no network)",
           "predict_ms_roundtrip": pct(wall), "predict_ms_server": pct(server), "similar_ms_roundtrip": pct(sim_wall)}
(cfg["paths"]["results"] / "api_latency.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
