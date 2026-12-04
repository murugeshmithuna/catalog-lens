"""Build a blind labelling page for YOUR usability labels (step 2 of the human checks).

100 images from the 602 labelled set: all 7 that the AI called multi_or_collage (so the rare class gets checked)
plus 93 random others, shuffled. The page never shows the AI label. Progress saves in the browser.

Run: python scripts/make_usability_label_page.py   -> artifacts/usability_label.html (git-ignored: embeds images)
Then: python scripts/compare_usability_labels.py ~/Downloads/usability_labels_human.csv
"""
import base64
import json
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED, N = 7, 100
CLASSES = [
    ("product_only", "Product only: the item alone (flat lay, mannequin, packshot), no person"),
    ("on_model", "On model: a person is wearing or holding the item"),
    ("detail_or_text", "Detail / text: close-up of fabric, label, size chart, or mostly text"),
    ("multi_or_collage", "Multi / collage: several products or several views in one image"),
    ("unusable", "Unusable: blank, broken, placeholder, or you can't tell what the product is"),
]


def sample() -> pd.DataFrame:
    lab = pd.read_csv(ROOT / "results" / "usability_labels.csv")
    rare = lab[lab.label == "multi_or_collage"]
    rest = lab[lab.label != "multi_or_collage"].sample(N - len(rare), random_state=SEED)
    picked = pd.concat([rare, rest]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return picked[["id"]]


def main():
    ids = sample()
    items = [{"id": int(i), "img": "data:image/jpeg;base64," + base64.b64encode(
        (ROOT / "data" / "roboflow_upload" / f"{i}.jpg").read_bytes()).decode()} for i in ids.id]
    out = ROOT / "artifacts" / "usability_label.html"
    out.write_text(PAGE.replace("__ITEMS__", json.dumps(items)).replace("__CLASSES__", json.dumps(CLASSES)))
    print(out)
    webbrowser.open(out.as_uri())


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Usability labels</title><style>
:root{--bg:#fafaf8;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e4e2dc;--acc:#2563eb;--ok:#15803d}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1f1f1d;--ink:#ecebe6;--mute:#9a9992;--line:#33322f;--acc:#60a5fa;--ok:#4ade80}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
main{max-width:720px;margin:auto;padding:16px}.q{color:var(--mute)}
img{display:block;margin:auto;width:270px;max-width:100%;height:auto;background:#fff;border-radius:8px}
.opts{display:grid;gap:8px;margin:16px 0}.opts button{font:inherit;text-align:left;padding:10px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.opts button.on{border-color:var(--ok);outline:2px solid var(--ok)}kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:12px}
.nav button,.dl{font:inherit;padding:8px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.dl{background:var(--acc);border-color:var(--acc);color:#fff}.prog{color:var(--mute)}
</style></head><body>
<header><b>Usability labels</b><span class="prog" id="prog"></span><span class="nav"><button onclick="go(-1)">← prev</button> <button onclick="go(1)">next →</button></span><button class="dl" onclick="dl()">Download usability_labels_human.csv</button></header>
<main><p class="q">What kind of image is this? Pick by what you see, not the product. Keys <kbd>1</kbd>–<kbd>5</kbd>, <kbd>←</kbd>/<kbd>→</kbd>. Progress saves in this browser.</p><div id="item"></div></main>
<script>
const ITEMS=__ITEMS__, C=__CLASSES__, KEY="catalog-lens-usability-labels";
let S={};try{S=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=0;function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function render(){const it=ITEMS[i];const done=ITEMS.filter(x=>S[x.id]).length;
document.getElementById("prog").textContent=`image ${i+1}/${ITEMS.length} · labelled ${done}`;
document.getElementById("item").innerHTML=`<img src="${it.img}" alt=""><div class="opts">${C.map(([v,t],k)=>`<button class="${S[it.id]===v?"on":""}" onclick="pick('${v}')"><kbd>${k+1}</kbd> ${t}</button>`).join("")}</div>`}
function pick(v){S[ITEMS[i].id]=v;save();if(i<ITEMS.length-1)i++;render()}
function go(d){i=Math.max(0,Math.min(ITEMS.length-1,i+d));render()}
document.addEventListener("keydown",e=>{const n=+e.key;if(n>=1&&n<=C.length)pick(C[n-1][0]);if(e.key==="ArrowRight")go(1);if(e.key==="ArrowLeft")go(-1)});
function dl(){const L=["id,label"].concat(ITEMS.map(x=>x.id+","+(S[x.id]||"")));
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([L.join("\n")],{type:"text/csv"}));a.download="usability_labels_human.csv";a.click()}
render();
</script></body></html>"""

if __name__ == "__main__":
    main()
