"""Stage 0, local backend: a 5-class usability classifier as a linear probe on the CLIP image embeddings we already have.

Why this exists: the intended stage 0 is a Roboflow-trained model (usability.py). Until that is trained, this gives the
pipeline a working, measured stage 0 from the same 602 labelled images, and writes predictions in the same format
(results/usability_{split}.csv), so the report and API don't care which backend produced them.

Labels: results/usability_labels.csv (id, label, labeler). If labeler is an AI, every metric here is agreement with
AI labels, not with a human; the eval JSON says so.

Run: python -m catalog_lens.integrity.usability_local
  -> results/usability_eval.json, results/usability_test_cm.png, results/usability_{val,test}.csv,
     data/roboflow_labeled/{train,valid,test}/<class>/*.jpg  (Roboflow "folder structure" upload, git-ignored)
"""
import json
import shutil

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from catalog_lens.integrity.usability import CLASSES, _plot_cm

SEED = 0
C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]


def load_embeddings(emb_dir) -> dict[int, np.ndarray]:
    out = {}
    for s in ("train", "val", "test"):
        ids, X = np.load(emb_dir / f"{s}_ids.npy"), np.load(emb_dir / f"{s}_image.npy")
        out.update(zip(ids.tolist(), X))
    return out


def split_labels(lab: pd.DataFrame) -> pd.DataFrame:
    """70/15/15 stratified; classes with < 3 images go to train only (can't be stratified)."""
    counts = lab.label.value_counts()
    rare = lab[lab.label.map(counts) < 3]
    rest = lab[lab.label.map(counts) >= 3]
    tr, tmp = train_test_split(rest, test_size=0.30, stratify=rest.label, random_state=SEED)
    tmp_counts = tmp.label.value_counts()
    strat = tmp.label if tmp_counts.min() >= 2 else None
    va, te = train_test_split(tmp, test_size=0.50, stratify=strat, random_state=SEED)
    return pd.concat([tr.assign(split="train"), rare.assign(split="train"), va.assign(split="valid"),
                      te.assign(split="test")])


def fit(Xtr, ytr, Xva, yva) -> tuple[LogisticRegression, float, dict]:
    scores = {}
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(Xtr, ytr)
        scores[c] = f1_score(yva, m.predict(Xva), average="macro", zero_division=0)
    best = max(scores, key=scores.get)  # ties -> smallest C (dict order)
    return LogisticRegression(C=best, max_iter=5000, class_weight="balanced").fit(
        np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])), best, scores


def export_folder(df: pd.DataFrame, src_dir, out_dir):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for r in df.itertuples():
        d = out_dir / r.split / r.label
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(src_dir / f"{r.id}.jpg", d / f"{r.id}.jpg")


def main():
    from catalog_lens.config import ROOT, load_config
    res = load_config()["paths"]["results"]
    lab = pd.read_csv(res / "usability_labels.csv")
    labeler = sorted(lab.labeler.unique())
    df = split_labels(lab)
    emb = load_embeddings(ROOT / "artifacts" / "embeddings")
    df = df[df.id.isin(emb)]
    X = {s: np.stack([emb[i] for i in df[df.split == s].id]) for s in ("train", "valid", "test")}
    y = {s: df[df.split == s].label.to_numpy() for s in ("train", "valid", "test")}
    model, best_c, c_scores = fit(X["train"], y["train"], X["valid"], y["valid"])

    p = model.predict(X["test"])
    labels = [c for c in CLASSES if c in set(y["test"]) | set(p)]
    rep = classification_report(y["test"], p, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y["test"], p, labels=labels)
    _plot_cm(cm, labels, res / "usability_test_cm.png")
    out = {"backend": "local: logistic-regression probe on CLIP ViT-B/32 image embeddings (Roboflow model pending)",
           "labeler": labeler, "label_counts": lab.label.value_counts().to_dict(),
           "split_counts": df.groupby("split").size().to_dict(), "C_selected_on_valid": best_c,
           "valid_macro_f1_by_C": {str(k): v for k, v in c_scores.items()},
           "n_test_images": int(len(p)), "accuracy": rep["accuracy"], "macro_f1": rep["macro avg"]["f1-score"],
           "macro_f1_note": "macro over classes present in the test split",
           "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in labels},
           "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
           "caveat": ("labels are AI (Claude vision) labels, not human; metrics are agreement with those labels"
                      if any(l.startswith("ai") for l in labeler) else "")}
    # The test split is small (one multi_or_collage image), so also report 5-fold CV over all labelled images.
    Xall, yall = np.stack([emb[i] for i in df.id]), df.label.to_numpy()
    cvp = cross_val_predict(LogisticRegression(C=best_c, max_iter=5000, class_weight="balanced"), Xall, yall,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    cl = [c for c in CLASSES if c in set(yall)]
    cvr = classification_report(yall, cvp, labels=cl, output_dict=True, zero_division=0)
    out["cv5"] = {"n": int(len(yall)), "accuracy": cvr["accuracy"], "macro_f1": cvr["macro avg"]["f1-score"],
                  "per_class": {c: {k: cvr[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in cl},
                  "confusion_matrix": {"labels": cl, "matrix": confusion_matrix(yall, cvp, labels=cl).tolist()}}
    (res / "usability_eval.json").write_text(json.dumps(out, indent=2))
    print("cv5", json.dumps(out["cv5"], indent=1))
    print(json.dumps({k: out[k] for k in ("label_counts", "split_counts", "accuracy", "macro_f1")}, indent=2))

    for split in ("val", "test"):
        meta = pd.read_parquet(ROOT / "data" / f"{split}.parquet")[["id", "image_path"]]
        Xs = np.stack([emb[i] for i in meta.id])
        pr = model.predict_proba(Xs)
        meta = meta.assign(usability=model.classes_[pr.argmax(1)], confidence=pr.max(1), error="")
        meta.to_csv(res / f"usability_{split}.csv", index=False)
        print(split, meta.usability.value_counts().to_dict())

    df[["id", "label", "labeler", "split"]].sort_values("id").to_csv(res / "usability_labels.csv", index=False)
    export_folder(df, ROOT / "data" / "roboflow_upload", ROOT / "data" / "roboflow_labeled")
    print("Roboflow folder-structure dataset -> data/roboflow_labeled/")


if __name__ == "__main__":
    main()
