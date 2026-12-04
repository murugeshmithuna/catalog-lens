"""P16 scoring: precision, miss rate and affected-listing estimates from YOUR blind review. Refuses to run on a partial sheet.

Run: python scripts/score_review.py ~/Downloads/review_labels.csv   (merges your labels, then scores)
     python scripts/score_review.py labels.csv --reviewer ai:claude-vision   (records who reviewed; default 'human')
     python scripts/score_review.py                                  (scores results/review_sheet.csv as is)

Definitions (per detector):
  precision  = real_error / (real_error + legit) among FLAGGED rows; 'unsure' and 'label_inconsistency' excluded and
               reported separately. Wilson 95% CI. Detector 1 is sampled by severity stratum, so its overall precision
               is the stratum-size-weighted mean with a normal-approximation CI on the weighted estimate.
  miss rate  = real_error / (real_error + legit) among RANDOM NON-FLAGGED rows (Wilson 95% CI).
  affected   = N_flagged * precision + N_nonflagged * miss_rate, interval from the same formula at the CI bounds
               (conservative: both bounds moved together). Detector 1 units are flagged PAIRS (each real-error pair has
               at least one wrong listing) plus non-flagged LISTINGS; detector 2 units are listings.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
VALID = {"real_error", "legit", "unsure", "label_inconsistency"}
Z = 1.959964


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def rate(df: pd.DataFrame) -> dict:
    v = df.human_verdict.value_counts().to_dict()
    k, n = v.get("real_error", 0), v.get("real_error", 0) + v.get("legit", 0)
    p, lo, hi = wilson(k, n)
    return {"real_error": k, "legit": v.get("legit", 0), "unsure": v.get("unsure", 0),
            "label_inconsistency": v.get("label_inconsistency", 0), "n_decided": n, "rate": p, "ci95": [lo, hi]}


def weighted(strata: dict, sizes: dict) -> dict:
    N = sum(sizes[s] for s in strata)
    p = sum(sizes[s] / N * strata[s]["rate"] for s in strata if strata[s]["n_decided"])
    var = sum((sizes[s] / N) ** 2 * strata[s]["rate"] * (1 - strata[s]["rate"]) / strata[s]["n_decided"]
              for s in strata if strata[s]["n_decided"])
    h = Z * math.sqrt(var)
    return {"rate": p, "ci95": [max(0.0, p - h), min(1.0, p + h)], "method": "stratum-weighted, normal approximation"}


def merge(labels_path: str) -> pd.DataFrame:
    sheet = pd.read_csv(R / "review_sheet.csv")
    lab = pd.read_csv(labels_path, dtype={"note": str}).fillna("")
    sheet = sheet.drop(columns=["human_verdict", "note"]).merge(lab, on="review_id", how="left")
    if (sheet.human_verdict.astype("string").fillna("") == "").any():  # never overwrite the sheet with a partial review
        sys.exit("That file has blank verdicts. For a partial review run: python scripts/compare_review.py <file>")
    sheet.to_csv(R / "review_sheet.csv", index=False)
    return sheet


def score(sheet: pd.DataFrame, key: pd.DataFrame, pops: dict) -> dict:
    df = sheet[["review_id", "human_verdict"]].merge(key, on="review_id")
    out = {"n_reviewed": len(df), "verdict_counts": df.human_verdict.value_counts().to_dict()}
    for det, pop in pops.items():
        d = df[df.detector == det]
        fl, rnd = d[d.flagged], d[~d.flagged]
        res = {"split": pop["split"], "random_nonflagged_miss_rate": rate(rnd)}
        if det == "reused_photo":
            strata = {s: rate(fl[fl.stratum == s]) for s in sorted(fl.stratum.unique())}
            res["precision_by_severity"] = strata
            res["precision"] = weighted(strata, pop["flagged_by_stratum"]) | {"pooled_unweighted": rate(fl)}
            n_flag, unit = pop["n_flagged_pairs"], "pairs"
        else:
            res["precision"] = rate(fl)
            n_flag, unit = pop["n_flagged_listings"], "listings"
        p, m = res["precision"], res["random_nonflagged_miss_rate"]
        n_non = pop["n_nonflagged_listings"]
        est = n_flag * p["rate"] + n_non * m["rate"]
        lo = n_flag * p["ci95"][0] + n_non * m["ci95"][0]
        hi = n_flag * p["ci95"][1] + n_non * m["ci95"][1]
        res["affected_estimate"] = {"estimate": est, "interval": [lo, hi], "share_of_split": est / pop["n_listings"],
                                    "share_interval": [lo / pop["n_listings"], hi / pop["n_listings"]],
                                    "formula": f"N_flagged_{unit} x precision + N_nonflagged_listings x miss_rate",
                                    "N_flagged": n_flag, "N_nonflagged_listings": n_non, "n_listings": pop["n_listings"]}
        out[det] = res
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="?")
    ap.add_argument("--reviewer", default="human", help="who gave the verdicts, e.g. 'human' or 'ai:claude-vision'")
    a = ap.parse_args()
    sheet = merge(a.labels) if a.labels else pd.read_csv(R / "review_sheet.csv")
    v = sheet.human_verdict.astype("string").fillna("")
    missing, bad = int((v == "").sum()), sorted(set(v) - VALID - {""})
    if bad:
        sys.exit(f"Unknown verdicts: {bad}")
    if missing:
        sys.exit(f"{missing} of {len(sheet)} rows have no verdict yet. Nothing computed (by design).")
    out = {"reviewer": a.reviewer} | score(sheet, pd.read_csv(R / "review_key.csv"),
                                          json.loads((R / "review_populations.json").read_text()))
    (R / "integrity_scores.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print("Now run: python scripts/build_readme.py  (adds these to README / docs/RESULTS_LOG.md)")


if __name__ == "__main__":
    main()
