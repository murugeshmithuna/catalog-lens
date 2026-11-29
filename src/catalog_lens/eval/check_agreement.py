"""After filling human_label / human_bucket in the check CSVs, run: python -m catalog_lens.eval.check_agreement"""
import json

import pandas as pd

from catalog_lens.config import load_config


def agreement(path, pred_col, human_col):
    df = pd.read_csv(path)
    labeled = df[df[human_col].notna() & (df[human_col].astype(str).str.strip() != "")]
    unsure = labeled[labeled[human_col].astype(str).str.strip() == "unsure"]
    done = labeled.drop(unsure.index)  # "unsure" = human couldn't tell; excluded from agreement, reported
    if done.empty:
        return {"checked": len(labeled), "unsure": len(unsure), "total": len(df), "agreement": None}
    h, p = done[human_col].astype(str).str.strip(), done[pred_col].astype(str).str.strip()
    out = {"checked": len(labeled), "unsure": len(unsure), "compared": len(done), "total": len(df),
           "agreement": float((h == p).mean()), "confusion_human_rows_model_cols": pd.crosstab(h, p).to_dict(orient="index")}
    out["human_label_counts"] = labeled[human_col].astype(str).str.strip().value_counts().to_dict()
    out["per_model_label"] = {m: {"human_labeled": int((p == m).sum()), "human_agreed": int(((p == m) & (h == m)).sum())}
                              for m in sorted(set(p))}
    order = {"lighter": 0, "medium": 1, "deeper": 2}
    if set(h) | set(p) <= set(order):  # ordinal buckets: also report off-by-more-than-one
        out["off_by_two_buckets"] = float((abs(h.map(order) - p.map(order)) == 2).mean())
    return out


def main():
    res = load_config()["paths"]["results"]
    out = {"image_type": agreement(res / "image_type_check.csv", "image_type", "human_label"),
           "skin_tone": agreement(res / "skin_tone_check.csv", "bucket", "human_bucket")}
    (res / "check_agreement.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
