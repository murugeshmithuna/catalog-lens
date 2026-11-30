"""P14 Detector 1: the same (or near-identical) photo used for different products. Every flag is SUSPECTED.

Run: python -m catalog_lens.integrity.reused_photo   (needs results/integrity_pairs.csv from P13)
"""
import html
import json

import pandas as pd

from catalog_lens.config import load_config

PRODUCT_FIELDS = ["articleType", "subCategory", "gender", "baseColour"]
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def severity(differing: set[str]) -> str | None:
    """high = different kind of product; medium = different gender; low = colour only (may be a legit shade variant)."""
    if {"articleType", "subCategory"} & differing:
        return "high"
    if "gender" in differing:
        return "medium"
    if "baseColour" in differing:
        return "low"
    return None


def flag_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Rows of P13 pairs (both photo buckets) where a product-defining field differs, with a severity."""
    diffs = pairs["differing_fields"].fillna("").map(lambda s: {f for f in s.split(",") if f})
    sev = diffs.map(lambda d: severity(d & set(PRODUCT_FIELDS)))
    out = pairs.assign(severity=sev, product_fields_differing=diffs.map(
        lambda d: ",".join(f for f in PRODUCT_FIELDS if f in d)))
    out = out[out.severity.notna()].copy()
    out["status"] = "suspected_reused_photo"
    out["_o"] = out.severity.map(SEVERITY_ORDER)
    out = out.sort_values(["_o", "clip_cosine"], ascending=[True, False]).drop(columns="_o")
    out["human_verdict"], out["note"] = "", ""
    return out


def gallery(flags: pd.DataFrame, img_prefix: str = "../") -> str:
    def side(r, s):
        cells = []
        for f in PRODUCT_FIELDS:
            v = html.escape(str(r[f"{f}_{s}"]))
            cells.append(f'<b class="diff">{f}: {v}</b>' if f in r.product_fields_differing.split(",") else f"{f}: {v}")
        return (f'<div class="side"><img src="{img_prefix}{html.escape(r[f"image_{s}"])}" loading="lazy">'
                f'<div class="t">{html.escape(str(r[f"title_{s}"]))}</div><div class="id">id {r[f"id_{s}"]}</div>'
                f'<div class="f">{"<br>".join(cells)}</div></div>')
    cards = "".join(
        f'<div class="card {r.severity}"><div class="h"><span class="sev">{r.severity}</span> suspected reused photo · '
        f'{r.bucket.replace("_", " ")} · CLIP {r.clip_cosine:.3f} · pHash dist {r.phash_distance}</div>'
        f'<div class="pair">{side(r, "a")}{side(r, "b")}</div></div>' for _, r in flags.iterrows())
    counts = flags.severity.value_counts().to_dict()
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Suspected reused photos</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e4e2dc;--high:#b3261e;--medium:#a35c00;--low:#5b6b7a}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ecebe6;--mut:#9a9992;--card:#1f1f1d;--line:#33322f}}}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}}
.wrap{{max-width:980px;margin:auto}} h1{{font-size:20px;margin:0 0 4px}} p{{color:var(--mut);margin:0 0 16px}}
.card{{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--low);border-radius:8px;margin:0 0 12px;padding:10px}}
.card.high{{border-left-color:var(--high)}} .card.medium{{border-left-color:var(--medium)}}
.h{{color:var(--mut);font-size:12px;margin-bottom:8px}} .sev{{font-weight:600;text-transform:uppercase;color:var(--fg)}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}} .side img{{width:120px;height:160px;object-fit:contain;background:#fff;border-radius:4px}}
.t{{font-weight:600;margin:4px 0}} .id{{color:var(--mut);font-size:12px}} .f{{font-size:12px;margin-top:4px}} .diff{{color:var(--high)}}
</style></head><body><div class="wrap"><h1>Suspected reused photos (train split)</h1>
<p>{len(flags)} pairs flagged · high {counts.get("high", 0)} · medium {counts.get("medium", 0)} · low {counts.get("low", 0)}.
Every pair is <b>suspected</b> until a person checks it. Colour-only differences can be legitimate shade variants.
Images load from the local data/ folder (not in git).</p>{cards}</div></body></html>"""


def main():
    cfg = load_config()
    res = cfg["paths"]["results"]
    pairs = pd.read_csv(res / "integrity_pairs.csv")
    flags = flag_pairs(pairs)
    cols = ["id_a", "id_b", "status", "bucket", "severity", "product_fields_differing", "differing_fields", "clip_cosine",
            "phash_distance", "title_a", "title_b", "image_a", "image_b", "human_verdict", "note"]
    flags[cols].to_csv(res / "flags_reused_photo.csv", index=False)
    (res / "flags_reused_photo_gallery.html").write_text(gallery(flags))
    summary = {"status": "suspected (not human-verified)", "n_pairs_considered": len(pairs), "n_flagged": len(flags),
               "by_severity": flags.severity.value_counts().to_dict(),
               "by_bucket": flags.bucket.value_counts().to_dict(),
               "by_severity_and_bucket": {f"{s}|{b}": int(n) for (s, b), n in flags.groupby(["severity", "bucket"]).size().items()},
               "n_listings_involved": int(pd.concat([flags.id_a, flags.id_b]).nunique())}
    (res / "flags_reused_photo_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(flags[flags.severity != "low"][["severity", "product_fields_differing", "title_a", "title_b"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
