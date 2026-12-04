"""Compare YOUR blind integrity review (any number of items) with the Claude vision review of the same items.

Run: python scripts/compare_review.py ~/Downloads/review_labels.csv
Writes results/review_labels_human.csv and results/review_agreement.json. It does NOT touch results/review_sheet.csv
or results/integrity_scores.json, so a partial review is safe. Items you left blank are ignored.

Because the page order is a random shuffle, reviewing items 1..N in order is a random subset of the 400: the human
precision on that subset is an unbiased (if wider) estimate. Once all 400 are done, also run
  python scripts/score_review.py ~/Downloads/review_labels.csv --reviewer human
to replace the headline numbers with yours.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_review import VALID, rate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
ORDER = ["real_error", "legit", "label_inconsistency", "unsure"]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    hum = pd.read_csv(Path(sys.argv[1]).expanduser(), dtype={"human_verdict": str, "note": str}).fillna("")
    hum = hum[hum.human_verdict != ""]
    bad = sorted(set(hum.human_verdict) - VALID)
    if bad:
        sys.exit(f"Unknown verdicts: {bad}")
    if hum.empty:
        sys.exit("No verdicts in that file yet.")
    ai = pd.read_csv(R / "review_labels_ai.csv")[["review_id", "human_verdict"]].rename(columns={"human_verdict": "ai"})
    key = pd.read_csv(R / "review_key.csv")
    df = hum.rename(columns={"human_verdict": "human"}).merge(ai, on="review_id").merge(key, on="review_id")
    labels = [c for c in ORDER if c in set(df.human) | set(df.ai)]
    out = {"n_reviewed_by_human": len(df), "of": len(key),
           "agreement": float((df.human == df.ai).mean()),
           "cohen_kappa": float(cohen_kappa_score(df.human, df.ai)) if df.human.nunique() > 1 else None,
           "confusion_matrix": {"rows": "human", "cols": "ai", "labels": labels,
                                "matrix": confusion_matrix(df.human, df.ai, labels=labels).tolist()}}
    for det in ("reused_photo", "contradiction"):
        d = df[df.detector == det]
        fl = d[d.flagged]
        out[det] = {"n_reviewed": len(d), "n_flagged_reviewed": len(fl),
                    "agreement": float((d.human == d.ai).mean()) if len(d) else None,
                    "precision_human_on_subset": rate(fl.assign(human_verdict=fl.human)),
                    "precision_ai_on_same_subset": rate(fl.assign(human_verdict=fl.ai)),
                    "note": "pooled over the reviewed flagged items (not stratum-weighted)"}
    out["disagreements"] = df[df.human != df.ai][["review_id", "detector", "flagged", "human", "ai", "note"]].to_dict(
        "records")
    hum.to_csv(R / "review_labels_human.csv", index=False)
    (R / "review_agreement.json").write_text(json.dumps(out, indent=2, default=bool))
    show = {k: out[k] for k in ("n_reviewed_by_human", "agreement", "cohen_kappa")}
    show |= {d: {k: out[d][k] for k in ("n_flagged_reviewed", "precision_human_on_subset", "precision_ai_on_same_subset")}
             for d in ("reused_photo", "contradiction")}
    print(json.dumps(show, indent=2, default=bool))
    print(f"{len(out['disagreements'])} disagreements listed in results/review_agreement.json")
    if len(df) == len(key):
        print("All items reviewed: now run  python scripts/score_review.py <this csv> --reviewer human")


if __name__ == "__main__":
    main()
