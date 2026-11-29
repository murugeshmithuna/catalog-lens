"""Local BLIND labeling page for the two proxy-validation files (image type, apparent skin tone).

The model's estimate is NOT shown, so the human label isn't anchored on it.
Run: python scripts/make_check_page.py  -> artifacts/check_review.html (not committed: contains images)
Then: python scripts/merge_checks.py ~/Downloads/image_type_labels.csv ~/Downloads/skin_tone_labels.csv
"""
import base64
import json
import webbrowser
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    df = pd.read_csv(ROOT / "results" / name, dtype={"title": str})
    return [{"id": int(r["id"]), "title": r["title"],
             "img": "data:image/jpeg;base64," + base64.b64encode((ROOT / r["image_path"]).read_bytes()).decode()}
            for r in df.to_dict("records")]


SETS = {
    "image_type": {"title": "1. Is a person visible?", "file": "image_type_labels.csv", "col": "human_label",
                   "rows": load("image_type_check.csv"),
                   "options": [["on_model", "Person visible (wearing / holding it)"], ["product_only", "Product only, no person"],
                               ["unsure", "Can't tell"]],
                   "help": "Pick <b>Person visible</b> if any part of a person (face, body, hands, legs) appears in the photo; otherwise <b>Product only</b>."},
    "skin_tone": {"title": "2. Apparent skin tone in the photo", "file": "skin_tone_labels.csv", "col": "human_bucket",
                  "rows": load("skin_tone_check.csv"),
                  "options": [["lighter", "Lighter"], ["medium", "Medium"], ["deeper", "Deeper"], ["unsure", "Can't tell / no skin visible"]],
                  "help": "Judge only how light or deep the <b>visible skin looks in this photo</b> (lighting included). This is about pixels, not about the person's identity or ethnicity. If little or no skin is visible, or lighting makes it impossible, pick <b>Can't tell</b>."},
}

page = r"""<!doctype html><html><head><meta charset="utf-8"><title>Proxy check</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fafafa;--card:#fff;--ink:#1a1a1a;--mute:#666;--line:#e3e3e3;--acc:#2563eb;--ok:#15803d}
@media (prefers-color-scheme:dark){:root{--bg:#111;--card:#1b1b1b;--ink:#eee;--mute:#aaa;--line:#333;--acc:#60a5fa;--ok:#4ade80}}
body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;z-index:2;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.tab{padding:8px 14px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);cursor:pointer;font:inherit}
.tab.on{border-color:var(--acc);color:var(--acc);font-weight:600}
button.dl{font:inherit;padding:8px 14px;border-radius:8px;border:1px solid var(--acc);background:var(--acc);color:#fff;cursor:pointer}
.help{padding:10px 16px;color:var(--mute);max-width:1100px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;padding:0 16px 40px;max-width:1300px}
.card{background:var(--card);border:2px solid var(--line);border-radius:10px;padding:10px}
.card.done{border-color:var(--ok)}
.card img{width:100%;max-width:240px;display:block;margin:0 auto 8px;border-radius:6px;background:#fff}
.t{font-size:12px;color:var(--mute);margin-bottom:6px;min-height:32px}
.opt{display:block;margin:3px 0;font-size:14px;cursor:pointer}
</style></head><body>
<header><button class="tab" data-set="image_type"></button><button class="tab" data-set="skin_tone"></button>
<button class="dl" onclick="dl()">Download CSV for this section</button></header>
<p class="help" id="help"></p><div class="grid" id="grid"></div>
<script>
const SETS=__SETS__, KEY="catalog-lens-proxy-check";
let saved={};try{saved=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let cur="image_type";
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function lab(set,id){return (saved[set]||{})[id]||""}
function tabs(){document.querySelectorAll(".tab").forEach(b=>{const s=SETS[b.dataset.set];const n=s.rows.filter(r=>lab(b.dataset.set,r.id)).length;
b.textContent=s.title+" ("+n+"/"+s.rows.length+")";b.classList.toggle("on",b.dataset.set===cur)})}
function render(){const S=SETS[cur];document.getElementById("help").innerHTML=S.help+" Progress is saved in this browser. When all are done, click Download CSV for this section, then do the other tab.";
document.getElementById("grid").innerHTML=S.rows.map(r=>{const v=lab(cur,r.id);return `<div class="card${v?" done":""}" id="c${r.id}"><img src="${r.img}" alt=""><div class="t">${esc(r.title)}</div>`+
S.options.map(([val,txt])=>`<label class="opt"><input type="radio" name="r${r.id}" value="${val}" data-id="${r.id}"${v===val?" checked":""}> ${txt}</label>`).join("")+`</div>`}).join("");tabs()}
document.addEventListener("change",e=>{const id=e.target.dataset.id;if(!id)return;(saved[cur]=saved[cur]||{})[id]=e.target.value;
try{localStorage.setItem(KEY,JSON.stringify(saved))}catch(x){}document.getElementById("c"+id).classList.add("done");tabs()});
document.querySelectorAll(".tab").forEach(b=>b.onclick=()=>{cur=b.dataset.set;render();scrollTo(0,0)});
function dl(){const S=SETS[cur];const lines=["id,"+S.col].concat(S.rows.map(r=>r.id+","+lab(cur,r.id)));
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([lines.join("\n")],{type:"text/csv"}));a.download=S.file;a.click()}
render();
</script></body></html>"""
out = ROOT / "artifacts" / "check_review.html"
out.write_text(page.replace("__SETS__", json.dumps(SETS)))
print(out)
webbrowser.open(out.as_uri())
