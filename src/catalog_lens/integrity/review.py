"""P16: BLIND hand-review sheet for both integrity detectors, plus a one-item-at-a-time local review page.

Per detector: 100 flagged + 100 random NON-flagged from the same split, shuffled together. The sheet never shows
which detector produced a row or whether it was flagged; that lives in results/review_key.csv (don't open it
while reviewing). Every row asks the same question: can each photo actually be the product its listing describes?

Detector 1 (reused photo, train) rows are PAIRS. Its random non-flagged rows are also pairs: a random train listing
not in any flagged pair, shown with its nearest train neighbour, so pair-vs-single doesn't reveal the flag.
Detector 2 (contradiction, test) rows are single listings.

Run: python -m catalog_lens.integrity.review  -> results/review_sheet.csv, results/review_key.csv,
                                                artifacts/integrity_review.html (local only: embeds images)
"""
import base64
import json

import numpy as np
import pandas as pd

from catalog_lens.config import ROOT, load_config

N_FLAGGED, N_RANDOM, SEED = 100, 100, 42
SHOW = ["gender", "articleType", "baseColour", "usage"]
VERDICTS = [("real_error", "Real error: a photo can't be the listed product"),
            ("legit", "Legit: the photo(s) can be the listed product(s)"),
            ("unsure", "Unsure / can't tell"),
            ("label_inconsistency", "Same product, conflicting labels (pairs only)")]


def stratified_flagged(flags: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Keep every high/medium flag (they're rare), fill the rest with low; record stratum sizes for weighting."""
    rng = np.random.default_rng(seed)
    keep = [flags[flags.severity.isin(["high", "medium"])]]
    low = flags[flags.severity == "low"]
    k = max(0, n - len(keep[0]))
    keep.append(low.iloc[rng.choice(len(low), size=min(k, len(low)), replace=False)])
    return pd.concat(keep)


def nearest_neighbours(X: np.ndarray) -> np.ndarray:
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    nb = np.empty(len(Xn), dtype=int)
    for s in range(0, len(Xn), 2048):
        S = Xn[s:s + 2048] @ Xn.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -2
        nb[s:s + S.shape[0]] = S.argmax(1)
    return nb


def build(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    from catalog_lens.embeddings.store import load_embeddings
    res = cfg["paths"]["results"]
    rng = np.random.default_rng(SEED)
    tr = pd.read_parquet(ROOT / "data" / "train.parquet").set_index("id")
    te = pd.read_parquet(ROOT / "data" / "test.parquet").set_index("id")
    rows, key = [], []

    def listing(df, i, s):
        r = df.loc[i]
        return {f"id_{s}": int(i), f"title_{s}": r["title"], f"image_{s}": r["image_path"], **{f"{f}_{s}": r[f] for f in SHOW}}

    # Detector 1: reused photo (train, pairs)
    f1 = pd.read_csv(res / "flags_reused_photo.csv")
    for _, r in stratified_flagged(f1, N_FLAGGED, SEED).iterrows():
        rows.append(listing(tr, r.id_a, "a") | listing(tr, r.id_b, "b"))
        key.append({"detector": "reused_photo", "flagged": True, "severity": r.severity, "stratum": r.severity})
    in_flag = set(f1.id_a) | set(f1.id_b)
    X, ids = load_embeddings("train", "image", cfg)
    nb = nearest_neighbours(X)
    pool = [k for k, i in enumerate(ids) if i not in in_flag]
    for k in rng.choice(pool, size=N_RANDOM, replace=False):
        rows.append(listing(tr, ids[k], "a") | listing(tr, ids[nb[k]], "b"))
        key.append({"detector": "reused_photo", "flagged": False, "severity": "", "stratum": "random_nonflagged"})

    # Detector 2: contradiction (test, singles)
    f2 = pd.read_csv(res / "flags_contradiction_test.csv")
    flagged_ids = f2.id.unique()
    for i in rng.choice(flagged_ids, size=min(N_FLAGGED, len(flagged_ids)), replace=False):
        rows.append(listing(te, i, "a"))
        key.append({"detector": "contradiction", "flagged": True, "severity": "", "stratum": "flagged"})
    pool = np.setdiff1d(te.index.to_numpy(), flagged_ids)
    for i in rng.choice(pool, size=N_RANDOM, replace=False):
        rows.append(listing(te, i, "a"))
        key.append({"detector": "contradiction", "flagged": False, "severity": "", "stratum": "random_nonflagged"})

    sheet, key = pd.DataFrame(rows), pd.DataFrame(key)
    order = rng.permutation(len(sheet))
    sheet, key = sheet.iloc[order].reset_index(drop=True), key.iloc[order].reset_index(drop=True)
    sheet.insert(0, "review_id", np.arange(1, len(sheet) + 1))
    key.insert(0, "review_id", sheet.review_id)
    sheet["human_verdict"], sheet["note"] = "", ""
    # population sizes for weighting / scaling (used by scripts/score_review.py)
    pops = {"reused_photo": {"split": "train", "n_listings": len(tr), "n_flagged_pairs": len(f1),
                             "flagged_by_stratum": f1.severity.value_counts().to_dict(),
                             "n_nonflagged_listings": len(tr) - len(in_flag)},
            "contradiction": {"split": "test", "n_listings": len(te), "n_flagged_listings": int(len(flagged_ids)),
                              "n_nonflagged_listings": int(len(te) - len(flagged_ids))}}
    (res / "review_populations.json").write_text(json.dumps(pops, indent=2))
    return sheet, key


def page(sheet: pd.DataFrame) -> str:
    def img(p):
        return "data:image/jpeg;base64," + base64.b64encode((ROOT / p).read_bytes()).decode() if isinstance(p, str) else None
    items = []
    for r in sheet.to_dict("records"):
        sides = [{"title": r[f"title_{s}"], "img": img(r[f"image_{s}"]), "fields": {f: r[f"{f}_{s}"] for f in SHOW}}
                 for s in ("a", "b") if isinstance(r.get(f"title_{s}"), str)]
        items.append({"id": int(r["review_id"]), "sides": sides})
    return PAGE.replace("__ITEMS__", json.dumps(items)).replace("__VERDICTS__", json.dumps(VERDICTS))


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Integrity review</title><style>
:root{--bg:#fafaf8;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e4e2dc;--acc:#2563eb;--ok:#15803d}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1f1f1d;--ink:#ecebe6;--mute:#9a9992;--line:#33322f;--acc:#60a5fa;--ok:#4ade80}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
main{max-width:980px;margin:auto;padding:16px}
.q{color:var(--mute);margin:0 0 12px}.sides{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
.side{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.side img{width:100%;max-height:360px;object-fit:contain;background:#fff;border-radius:6px}
.t{font-weight:600;margin:8px 0 4px}.f{font-size:13px;color:var(--mute)}
.opts{display:grid;gap:8px;margin:16px 0}.opts button{font:inherit;text-align:left;padding:10px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.opts button.on{border-color:var(--ok);outline:2px solid var(--ok)}kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:12px}
textarea{width:100%;box-sizing:border-box;font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
.nav button,.dl{font:inherit;padding:8px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.dl{background:var(--acc);border-color:var(--acc);color:#fff}.prog{color:var(--mute)}
</style></head><body>
<header><b>Integrity review</b><span class="prog" id="prog"></span><span class="nav"><button onclick="go(-1)">← prev</button> <button onclick="go(1)">next →</button> <button onclick="nextEmpty()">next unreviewed</button></span><button class="dl" onclick="dl()">Download review_labels.csv</button></header>
<main><p class="q">Can each photo actually be the product its listing describes? Be strict: <b>real error</b> only when a photo clearly cannot be the listed product. Keys: <kbd>1</kbd>–<kbd>4</kbd> choose, <kbd>←</kbd>/<kbd>→</kbd> move. Progress saves in this browser.</p>
<div id="item"></div></main>
<script>
const ITEMS=__ITEMS__, V=__VERDICTS__, KEY="catalog-lens-integrity-review";
let S={};try{S=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=0;const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function render(){const it=ITEMS[i],s=S[it.id]||{};const done=ITEMS.filter(x=>(S[x.id]||{}).v).length;
document.getElementById("prog").textContent=`item ${i+1}/${ITEMS.length} · reviewed ${done}`;
document.getElementById("item").innerHTML=`<div class="sides">${it.sides.map(d=>`<div class="side"><img src="${d.img}" alt=""><div class="t">${esc(d.title)}</div><div class="f">${Object.entries(d.fields).map(([k,v])=>`${k}: <b>${esc(v)}</b>`).join(" · ")}</div></div>`).join("")}</div>
<div class="opts">${V.map(([v,t],k)=>(v==="label_inconsistency"&&it.sides.length<2)?"":`<button class="${s.v===v?"on":""}" onclick="pick('${v}')"><kbd>${k+1}</kbd> ${t}</button>`).join("")}</div>
<textarea id="note" rows="2" placeholder="note (optional)">${esc(s.note||"")}</textarea>`;
document.getElementById("note").oninput=e=>{(S[it.id]=S[it.id]||{}).note=e.target.value;save()}}
function pick(v){const it=ITEMS[i];(S[it.id]=S[it.id]||{}).v=v;save();if(i<ITEMS.length-1)i++;render()}
function go(d){i=Math.max(0,Math.min(ITEMS.length-1,i+d));render()}
function nextEmpty(){const k=ITEMS.findIndex(x=>!(S[x.id]||{}).v);if(k>=0){i=k;render()}}
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA")return;const n=+e.key;
if(n>=1&&n<=V.length){if(V[n-1][0]==="label_inconsistency"&&ITEMS[i].sides.length<2)return;pick(V[n-1][0])}
if(e.key==="ArrowRight")go(1);if(e.key==="ArrowLeft")go(-1)});
function dl(){const q=s=>'"'+String(s||"").replace(/"/g,'""')+'"';const L=["review_id,human_verdict,note"].concat(ITEMS.map(x=>[x.id,(S[x.id]||{}).v||"",q((S[x.id]||{}).note)].join(",")));
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([L.join("\n")],{type:"text/csv"}));a.download="review_labels.csv";a.click()}
nextEmpty();render();
</script></body></html>"""


def main():
    cfg = load_config()
    res = cfg["paths"]["results"]
    sheet, key = build(cfg)
    sheet.to_csv(res / "review_sheet.csv", index=False)
    key.to_csv(res / "review_key.csv", index=False)
    out = cfg["paths"]["artifacts"] / "integrity_review.html"
    out.write_text(page(sheet))
    print(f"{len(sheet)} rows -> {res / 'review_sheet.csv'}\nkey -> {res / 'review_key.csv'} (don't open while reviewing)\npage -> {out}")
    print(key.groupby(["detector", "stratum"]).size())


if __name__ == "__main__":
    main()
