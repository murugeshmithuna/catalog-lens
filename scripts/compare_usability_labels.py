"""Compare YOUR usability labels with the AI (Claude vision) labels on the same images.

Run: python scripts/compare_usability_labels.py ~/Downloads/usability_labels_human.csv
Writes results/usability_labels_human.csv and results/usability_agreement.json. Does not change the AI labels or any
model; rows you left blank are ignored. Sampling: all 7 AI multi_or_collage images + 93 random others, so overall
agreement slightly over-weights the rare class (per-class numbers are reported too).
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
CLASSES = ["product_only", "on_model", "detail_or_text", "multi_or_collage", "unusable"]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    hum = pd.read_csv(Path(sys.argv[1]).expanduser(), dtype={"label": str}).fillna("")
    hum = hum[hum.label != ""]
    bad = sorted(set(hum.label) - set(CLASSES))
    if bad:
        sys.exit(f"Unknown labels: {bad}")
    if hum.empty:
        sys.exit("No labels in that file yet.")
    ai = pd.read_csv(R / "usability_labels.csv")[["id", "label"]].rename(columns={"label": "ai"})
    df = hum.rename(columns={"label": "human"}).merge(ai, on="id")
    labels = [c for c in CLASSES if c in set(df.human) | set(df.ai)]
    per = {c: {"ai_said": int((df.ai == c).sum()), "human_said": int((df.human == c).sum()),
               "both": int(((df.ai == c) & (df.human == c)).sum())} for c in labels}
    out = {"n": len(df), "labeler_a": "human", "labeler_b": "ai:claude-vision",
           "agreement": float((df.human == df.ai).mean()),
           "cohen_kappa": float(cohen_kappa_score(df.human, df.ai)) if df.human.nunique() > 1 else None,
           "per_class": per,
           "confusion_matrix": {"rows": "human", "cols": "ai", "labels": labels,
                                "matrix": confusion_matrix(df.human, df.ai, labels=labels).tolist()},
           "disagreements": df[df.human != df.ai][["id", "human", "ai"]].to_dict("records"),
           "sampling": "all AI multi_or_collage images + random others, shuffled; page never showed AI labels"}
    df[["id", "human"]].rename(columns={"human": "label"}).assign(labeler="human").to_csv(
        R / "usability_labels_human.csv", index=False)
    (R / "usability_agreement.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n", "agreement", "cohen_kappa", "per_class")}, indent=2))
    print(f"{len(out['disagreements'])} disagreements listed in results/usability_agreement.json")


if __name__ == "__main__":
    main()
