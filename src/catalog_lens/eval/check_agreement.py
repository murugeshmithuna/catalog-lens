"""After filling human_label / human_bucket in the check CSVs, run: python -m catalog_lens.eval.check_agreement"""
import json

import pandas as pd

from catalog_lens.config import load_config


def agreement(path, pred_col, human_col):
    df = pd.read_csv(path)
    done = df[df[human_col].notna() & (df[human_col].astype(str).str.strip() != "")]
    if done.empty:
        return {"checked": 0, "total": len(df), "agreement": None}
    agree = (done[pred_col].astype(str).str.strip() == done[human_col].astype(str).str.strip()).mean()
    return {"checked": len(done), "total": len(df), "agreement": float(agree),
            "confusion": pd.crosstab(done[human_col], done[pred_col]).to_dict()}


def main():
    res = load_config()["paths"]["results"]
    out = {"image_type": agreement(res / "image_type_check.csv", "image_type", "human_label"),
           "skin_tone": agreement(res / "skin_tone_check.csv", "bucket", "human_bucket")}
    (res / "check_agreement.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
