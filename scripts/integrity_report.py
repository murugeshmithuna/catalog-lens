"""P18: one ranked HTML integrity report for a catalog (stage 0 -> detector 1 -> detector 2). Flags are SUSPECTED.

Run: python scripts/integrity_report.py --split test --publish        -> docs/report/ (GitHub Pages)
     python scripts/integrity_report.py --catalog my.csv --out out/   (CSV: id,title,image_path,gender,masterCategory,
                                                                        subCategory,articleType,baseColour[,...])
--split uses the cached CLIP embeddings; --catalog embeds the images with CLIP (torch).
"""
import argparse
import html
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catalog_lens.config import load_config  # noqa: E402
from catalog_lens.integrity.contradiction import TextBank  # noqa: E402
from catalog_lens.integrity.pipeline import load_frozen, run_integrity  # noqa: E402
from catalog_lens.integrity.usability import load_stage0  # noqa: E402


def measured_box(scores: dict | None) -> str:
    if not scores:
        return ("<b>Not yet measured.</b> Precision and the share of listings affected come from a blind hand review "
                "(400 items, in progress). Until then every flag here is a <i>suspected</i> error, not a confirmed one.")
    def p(d):
        x = d["precision"]
        return f"{x['rate']:.0%} [{x['ci95'][0]:.0%}, {x['ci95'][1]:.0%}]"
    def a(d):
        x = d["affected_estimate"]
        return f"{x['share_of_split']:.1%} [{x['share_interval'][0]:.1%}, {x['share_interval'][1]:.1%}]"
    ai = scores.get("reviewer", "human").startswith("ai")
    who = ("items</b> (blind review by Claude vision models; human review pending; 95% intervals): " if ai
           else "hand-checked items</b> (blind review, 95% intervals): ")
    return (f"<b>Measured on {scores['n_reviewed']} {who}"
            f"reused-photo precision {p(scores['reused_photo'])}; photo-vs-description precision {p(scores['contradiction'])}. "
            f"Estimated share of listings affected: {a(scores['contradiction'])} (photo vs description, test split).")


def render(report: dict, title: str, scores: dict | None) -> str:
    s = report["summary"]

    def card(f):
        sides = "".join(
            f'<div class="side"><img src="img/{html.escape(str(l["id"]))}.jpg" alt="" loading="lazy">'
            f'<div><div class="t">{html.escape(l["title"])}</div><div class="m">id {html.escape(str(l["id"]))}'
            f'{" · stage 0: " + html.escape(l["stage0"]) if l.get("stage0") else ""}</div>'
            f'<div class="m">{" · ".join(f"{k}: <b>{html.escape(str(v))}</b>" for k, v in l["attributes"].items())}</div></div></div>'
            for l in f["listings"])
        tag = f'{f["detector"].replace("_", " ")}{" · " + f["severity"] if f["severity"] else ""}'
        sev = f["severity"] or "contra"
        return f'<div class="card {sev}"><div class="h"><span class="tag">{html.escape(tag)}</span> suspected</div><p class="r">{html.escape(f["reason"])}</p><div class="sides">{sides}</div></div>'

    st0 = s["stage0"]
    st0_txt = (f"ran: {', '.join(f'{k} {v}' for k, v in st0['counts'].items())}; colour check skipped for {st0['colour_check_skipped']}"
               if st0["ran"] else "not run for this catalog (usability classifier still being trained)")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Listing Integrity Report</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e4e2dc;--high:#b3261e;--medium:#a35c00;--low:#5b6b7a;--contra:#3b5bdb;--box:#f1efe8}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ecebe6;--mut:#9a9992;--card:#1f1f1d;--line:#33322f;--box:#262522;--high:#ff8a80;--medium:#ffb74d;--low:#9fb0c0;--contra:#91a7ff}}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,sans-serif}}
.w{{max-width:1000px;margin:auto;padding:24px 16px 64px}} h1{{font-size:26px;margin:0 0 6px}} .lede{{color:var(--mut);margin:0 0 18px;max-width:70ch}}
.box{{background:var(--box);border-radius:10px;padding:14px 16px;margin:0 0 12px}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin:0 0 22px}}
.stat{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}} .stat b{{display:block;font-size:24px}} .stat span{{color:var(--mut);font-size:13px}}
.card{{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--low);border-radius:10px;padding:12px;margin:0 0 12px}}
.card.high{{border-left-color:var(--high)}} .card.medium{{border-left-color:var(--medium)}} .card.contra{{border-left-color:var(--contra)}}
.h{{font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}} .tag{{font-weight:700;color:var(--fg)}} .r{{margin:6px 0 10px}}
.sides{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}} .side{{display:flex;gap:10px}}
.side img{{width:90px;height:120px;object-fit:contain;background:#fff;border-radius:6px;flex:none}} .t{{font-weight:600}} .m{{color:var(--mut);font-size:13px}}
footer{{color:var(--mut);font-size:13px;margin-top:28px}} a{{color:var(--contra)}}
</style></head><body><div class="w">
<h1>{html.escape(title)}</h1>
<p class="lede">Listings where the photo may be selling the wrong product: one photo reused across different products, or a photo that contradicts its own description. Built with CLIP, perceptual hashing and a usability classifier (also trained in Roboflow) as part of <a href="https://github.com/murugeshmithuna/catalog-lens">Catalog Lens</a>.</p>
<div class="box">{measured_box(scores)}</div>
<div class="stats"><div class="stat"><b>{s['n_listings']:,}</b><span>listings checked</span></div>
<div class="stat"><b>{s['reused_photo']['flagged_pairs']}</b><span>suspected reused-photo pairs (of {s['reused_photo']['near_identical_pairs']} near-identical)</span></div>
<div class="stat"><b>{s['contradiction']['flagged_listings']}</b><span>suspected photo/description contradictions</span></div></div>
<p class="m">Stage 0 (usability): {html.escape(st0_txt)}. Ranking: different-product reused photos first, then contradictions by margin, then gender and colour-only reused photos. Colour-only pairs are often legitimate shade variants in identical packaging.</p>
{''.join(card(f) for f in report['flags'])}
<footer>Images: Fashion Product Images (Small), Param Aggarwal, Kaggle (MIT). No returns or revenue data was used; this measures risk, not cost.</footer>
</div></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", choices=["val", "test"])
    g.add_argument("--catalog", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--publish", action="store_true", help="write to docs/report/ for GitHub Pages")
    a = ap.parse_args()
    cfg = load_config()
    res = cfg["paths"]["results"]
    vocab, thr = load_frozen(res)
    if a.split:
        from catalog_lens.embeddings.store import load_embeddings
        X, ids = load_embeddings(a.split, "image", cfg)
        df = pd.read_parquet(ROOT / "data" / f"{a.split}.parquet").set_index("id").loc[ids].reset_index()
        stage0 = load_stage0(a.split, res)
        name = a.split
    else:
        from catalog_lens.embeddings.clip_embed import embed_images
        df = pd.read_csv(a.catalog)
        base = a.catalog.parent
        df["image_path"] = [str(p if Path(p).is_absolute() else base / p) for p in df.image_path]
        X = embed_images([Image.open(p) for p in df.image_path])
        stage0, name = None, a.catalog.stem
    root = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p  # noqa: E731
    paths = dict(zip(df.id, df.image_path))
    report = run_integrity(df, X, TextBank(), vocab, thr, lambda i: Image.open(root(paths[i])), stage0)
    out = ROOT / "docs" / "report" if a.publish else (a.out or res / f"integrity_report_{name}")
    (out / "img").mkdir(parents=True, exist_ok=True)
    for f in report["flags"]:
        for l in f["listings"]:
            shutil.copy(root(paths[l["id"]]), out / "img" / f"{l['id']}.jpg")
    scores_p = res / "integrity_scores.json"
    scores = json.loads(scores_p.read_text()) if scores_p.exists() else None
    (out / "index.html").write_text(render(report, f"Listing Integrity Report: {name} split" if a.split else "Listing Integrity Report", scores))
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report["summary"], indent=2, default=str))
    if a.split and stage0 is None:  # parity: same frozen rule as P15 -> same flagged listings
        prev = pd.read_csv(res / f"flags_contradiction_{a.split}.csv").id
        now = {l["id"] for f in report["flags"] if f["detector"] == "contradiction" for l in f["listings"]}
        print("parity with P15 flags:", set(prev) == now, f"({len(now)} listings)")
    print("->", out / "index.html")


if __name__ == "__main__":
    main()
