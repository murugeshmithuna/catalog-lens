"""Merge the CSV downloaded from the review page back into results/error_sheet.csv.

Run: python scripts/merge_review.py ~/Downloads/error_sheet_reviewed.csv
Rows you changed get tagged_by = "claude-code, corrected by human"; reviewed rows unchanged keep "claude-code".
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sheet_p = ROOT / "results" / "error_sheet.csv"
sheet = pd.read_csv(sheet_p)
if "original_ai_tag" not in sheet:
    sheet["original_ai_tag"] = None
rev = pd.read_csv(Path(sys.argv[1]).expanduser()).set_index("row")
changed = 0
for i, r in sheet.iterrows():
    v = rev.loc[r["row"]]
    if v["reviewed_by_human"] == "yes":
        if v["cause_tag"] != r["cause_tag"]:
            changed += 1
            sheet.at[i, "tagged_by"] = "claude-code, corrected by human"
            sheet.at[i, "original_ai_tag"] = r["cause_tag"]
        sheet.at[i, "cause_tag"] = v["cause_tag"]
        sheet.at[i, "note"] = v["note"]
    sheet.at[i, "reviewed_by_human"] = v["reviewed_by_human"]
sheet.to_csv(sheet_p, index=False)
n_rev = int((sheet.reviewed_by_human == "yes").sum())
out = {"counts": sheet.cause_tag.value_counts().to_dict(),
       "by_selection": pd.crosstab(sheet.cause_tag, sheet.selection).to_dict(),
       "reviewed_by_human": n_rev, "n": len(sheet), "human_changed_tags": changed,
       "ai_human_agreement_on_reviewed": (1 - changed / n_rev) if n_rev else None,
       "tagged_by": "claude-code first pass; human review"}
(ROOT / "results" / "error_tags.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
