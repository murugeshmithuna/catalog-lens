"""Merge labels from the blind check page into the check CSVs and compute agreement.

Run: python scripts/merge_checks.py ~/Downloads/image_type_labels.csv ~/Downloads/skin_tone_labels.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for arg in sys.argv[1:]:
    lab = pd.read_csv(Path(arg).expanduser())
    col = [c for c in lab.columns if c != "id"][0]
    target = ROOT / "results" / ("image_type_check.csv" if col == "human_label" else "skin_tone_check.csv")
    df = pd.read_csv(target)
    df[col] = df["id"].map(dict(zip(lab["id"], lab[col].fillna("")))).fillna("")
    df.to_csv(target, index=False)
    print(f"{target.name}: {(df[col].astype(str).str.strip() != '').sum()} labeled")
