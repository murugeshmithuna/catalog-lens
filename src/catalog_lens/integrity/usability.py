"""P17 stage 0: image usability from a Roboflow-hosted classifier (trained in Roboflow on hand labels).

Classes (labels in results/usability_labels.csv; labeler recorded per row): product_only, on_model, detail_or_text, multi_or_collage, unusable.
Stage-0 routing: `unusable` and `detail_or_text` images are reported separately and skipped by the colour check
(a size chart or a blank image has no garment colour to compare, so it only produces false alarms).

Environment: inference-sdk pins numpy < 2.3, which conflicts with this project's numpy pin, so Roboflow calls run in
their own small venv (requirements-roboflow.txt) and write results/usability_{split}.csv; the main pipeline only
reads that CSV. This module imports inference_sdk lazily, so it is importable (and testable) without it.

  python3.11 -m venv .venv-roboflow && .venv-roboflow/bin/pip install -r requirements-roboflow.txt
  .venv-roboflow/bin/python -m catalog_lens.integrity.usability --predict val test
  .venv-roboflow/bin/python -m catalog_lens.integrity.usability --eval path/to/roboflow_export   (folder export)

.env needs ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID (e.g. catalog-usability/1). The key is never printed or logged.
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

CLASSES = ["product_only", "on_model", "detail_or_text", "multi_or_collage", "unusable"]
EXCLUDED = {"unusable": "stage0_unusable", "detail_or_text": "stage0_detail_or_text"}
SKIP_COLOUR_CHECK = set(EXCLUDED)
API_URL = "https://serverless.roboflow.com"


class RoboflowConfigError(RuntimeError):
    pass


def read_config(env: dict | None = None) -> tuple[str, str]:
    if env is None:
        from dotenv import load_dotenv
        load_dotenv()
        env = os.environ
    key, model = env.get("ROBOFLOW_API_KEY", "").strip(), env.get("ROBOFLOW_MODEL_ID", "").strip()
    missing = [n for n, v in (("ROBOFLOW_API_KEY", key), ("ROBOFLOW_MODEL_ID", model)) if not v]
    if missing:
        raise RoboflowConfigError(f"Missing {', '.join(missing)} in .env. Add them there (never in code or git); "
                                  "the model id looks like 'catalog-usability/1'.")
    return key, model


def make_client(api_key: str):
    from inference_sdk import InferenceConfiguration, InferenceHTTPClient
    return InferenceHTTPClient(api_url=API_URL, api_key=api_key).configure(
        InferenceConfiguration(api_key_transport="header"))


def parse_prediction(resp: dict) -> tuple[str, float]:
    """Single-label classification response -> (class, confidence). Handles the 'top' form and the list/dict forms."""
    if isinstance(resp, list):
        resp = resp[0]
    if "top" in resp:
        return resp["top"], float(resp.get("confidence", 0.0))
    preds = resp.get("predictions", [])
    if isinstance(preds, dict):
        preds = [{"class": k, "confidence": v["confidence"] if isinstance(v, dict) else v} for k, v in preds.items()]
    if not preds:
        raise ValueError("Roboflow response has no predictions")
    best = max(preds, key=lambda p: p["confidence"])
    return best["class"], float(best["confidence"])


def predict(paths: list[str], client, model_id: str) -> pd.DataFrame:
    rows = []
    for p in paths:
        try:
            c, conf = parse_prediction(client.infer(str(p), model_id=model_id))
            rows.append({"image_path": str(p), "usability": c, "confidence": conf, "error": ""})
        except Exception as e:  # keep going; record the failure (never includes the key: header transport)
            rows.append({"image_path": str(p), "usability": "", "confidence": float("nan"), "error": type(e).__name__})
    return pd.DataFrame(rows)


def route(df: pd.DataFrame) -> pd.DataFrame:
    """Add stage0_bucket ('usable' or an excluded bucket) and skip_colour_check. Unknown/missing -> usable (fail open)."""
    u = df["usability"].fillna("")
    return df.assign(stage0_bucket=u.map(lambda c: EXCLUDED.get(c, "usable")),
                     skip_colour_check=u.isin(SKIP_COLOUR_CHECK))


def load_stage0(split: str, results: Path) -> pd.DataFrame | None:
    p = results / f"usability_{split}.csv"
    return route(pd.read_csv(p)) if p.exists() else None


def evaluate(export_dir: Path, client, model_id: str, out_dir: Path) -> dict:
    """Per-class precision/recall on the Roboflow TEST split you labelled (folder export: test/<class>/*.jpg)."""
    from sklearn.metrics import classification_report, confusion_matrix
    files = [(str(f), f.parent.name) for f in sorted((export_dir / "test").glob("*/*")) if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not files:
        raise FileNotFoundError(f"No images under {export_dir / 'test'}/<class>/ (export the dataset in 'folder' format)")
    pred = predict([f for f, _ in files], client, model_id)
    y, p = [c for _, c in files], pred.usability.tolist()
    labels = [c for c in CLASSES if c in set(y) | set(p)]
    rep = classification_report(y, p, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, p, labels=labels)
    _plot_cm(cm, labels, out_dir / "usability_test_cm_roboflow.png")
    out = {"backend": "roboflow", "model_id": model_id, "n_test_images": len(files), "n_api_errors": int((pred.error != "").sum()),
           "accuracy": rep["accuracy"], "macro_f1": rep["macro avg"]["f1-score"],
           "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in labels},
           "confusion_matrix": {"labels": labels, "matrix": cm.tolist()}}
    (out_dir / "usability_eval_roboflow.json").write_text(json.dumps(out, indent=2))
    return out


def _plot_cm(cm, labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("label")
    ax.set_title("Usability classifier, test split")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    from catalog_lens.config import ROOT, load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", nargs="*", choices=["val", "test"])
    ap.add_argument("--eval", type=Path)
    a = ap.parse_args()
    key, model_id = read_config()
    client = make_client(key)
    res = load_config()["paths"]["results"]
    for split in a.predict or []:
        df = pd.read_parquet(ROOT / "data" / f"{split}.parquet")[["id", "image_path"]]
        pred = predict([str(ROOT / p) for p in df.image_path], client, model_id)
        out = df.assign(usability=pred.usability.values, confidence=pred.confidence.values, error=pred.error.values)
        out.to_csv(res / f"usability_{split}.csv", index=False)
        print(split, out.usability.value_counts(dropna=False).to_dict())
    if a.eval:
        print(json.dumps(evaluate(a.eval, client, model_id, res), indent=2))


if __name__ == "__main__":
    main()
