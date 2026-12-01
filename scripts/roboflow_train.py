"""Create the Roboflow classification project, upload the labelled usability set, generate a version and train it.

Reads ROBOFLOW_API_KEY from .env (never printed). Input: data/roboflow_labeled/{train,valid,test}/<class>/*.jpg
(written by `python -m catalog_lens.integrity.usability_local`). Writes results/roboflow_training.json (project, version,
model id; no key). Run from the Roboflow venv:  .venv-roboflow/bin/python scripts/roboflow_train.py [--upload] [--train]
"""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "roboflow_labeled"
OUT = ROOT / "results" / "roboflow_training.json"
PROJECT = "catalog-usability"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY missing from .env")
    from roboflow import Roboflow
    ws = Roboflow(api_key=key).workspace()
    state = json.loads(OUT.read_text()) if OUT.exists() else {}
    if a.upload:
        existing = [p for p in ws.projects() if p.split("/")[-1].startswith(PROJECT)]
        if not existing:
            ws.create_project(PROJECT, "single-label-classification", "MIT", "usability")
        ws.upload_dataset(str(DATA), PROJECT, project_type="single-label-classification", num_workers=8)
        state.update({"workspace": ws.url, "project": PROJECT})
    if a.train:
        project = ws.project(PROJECT)
        if "version" not in state:  # generate once; re-runs reuse it instead of minting new versions
            v = project.generate_version({"preprocessing": {"auto-orient": True,
                                                            "resize": {"width": 224, "height": 224, "format": "Stretch to"}},
                                          "augmentation": {}})
            state.update({"version": int(v), "model_id": f"{PROJECT}/{int(v)}"})
        # create_training (not train): train() in roboflow 1.7.4 crashes when model_type is None. One fast run only.
        project.version(state["version"]).create_training(speed="fast")
        state["status"] = "training_started"
    OUT.write_text(json.dumps(state, indent=2))
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
