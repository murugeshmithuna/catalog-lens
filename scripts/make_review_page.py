"""Build a local HTML page for human review of results/error_sheet.csv (images embedded, CSV export).

Run: python scripts/make_review_page.py  -> opens artifacts/error_review.html (not committed: contains images)
After reviewing, click "Download CSV" and run: python scripts/merge_review.py ~/Downloads/error_sheet_reviewed.csv
"""
import base64
import html
import json
import webbrowser
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAGS = ["label_noise", "ambiguous_classes", "title_misleading", "image_unclear", "model_error"]
df = pd.read_csv(ROOT / "results" / "error_sheet.csv").fillna("")
rows = []
for r in df.to_dict("records"):
    r["img"] = "data:image/jpeg;base64," + base64.b64encode((ROOT / r["image_path"]).read_bytes()).decode()
    rows.append(r)

page = """<!doctype html><html><head><meta charset="utf-8"><title>Error review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fafafa;--card:#fff;--ink:#1a1a1a;--mute:#666;--line:#e3e3e3;--acc:#2563eb;--ok:#15803d}
@media (prefers-color-scheme:dark){:root{--bg:#111;--card:#1b1b1b;--ink:#eee;--mute:#aaa;--line:#333;--acc:#60a5fa;--ok:#4ade80}}
body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;z-index:2;background:var(--card);border-bottom:1px solid var(--line);padding:12px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
h1{font-size:17px;margin:0}#count{color:var(--mute)}
button{font:inherit;padding:8px 14px;border-radius:8px;border:1px solid var(--acc);background:var(--acc);color:#fff;cursor:pointer}
.help{padding:10px 16px;color:var(--mute);max-width:1000px}
.card{display:grid;grid-template-columns:200px 1fr;gap:16px;background:var(--card);border:1px solid var(--line);border-radius:10px;margin:12px 16px;padding:14px;max-width:1000px}
.card.done{border-color:var(--ok)}
.card img{width:200px;height:auto;image-rendering:auto;border-radius:6px;background:#fff}
.t{font-weight:600;font-size:16px}.meta{color:var(--mute);font-size:13px;margin:4px 0 10px}
.lab b{color:var(--acc)}select,input[type=text]{font:inherit;padding:6px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--ink)}
input[type=text]{width:100%;box-sizing:border-box}.row{margin:8px 0}label.chk{display:inline-flex;gap:8px;align-items:center;font-weight:600}
@media (max-width:600px){.card{grid-template-columns:1fr}.card img{width:100%}}
</style></head><body>
<header><h1>Error review: 100 misclassified products</h1><span id="count"></span><button onclick="dl()">Download CSV</button></header>
<p class="help">For each product: look at the photo and title, decide if my <b>cause tag</b> is right (change it if not), edit the note if you like, then tick <b>Reviewed</b>. Tags: <b>label_noise</b> = the given label looks wrong · <b>ambiguous_classes</b> = both labels defensible · <b>title_misleading</b> · <b>image_unclear</b> · <b>model_error</b> = clear signal the model missed. Your progress is saved in this browser. Review at least 30, then click Download CSV.</p>
<div id="list"></div>
<script>
const TAGS=__TAGS__, ROWS=__ROWS__, KEY="catalog-lens-error-review";
let saved={};try{saved=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function st(r){return saved[r.row]||{cause_tag:r.cause_tag,note:r.note,reviewed:r.reviewed_by_human==="yes"}}
function save(){try{localStorage.setItem(KEY,JSON.stringify(saved))}catch(e){}count()}
function count(){document.getElementById("count").textContent=ROWS.filter(r=>st(r).reviewed).length+" of "+ROWS.length+" reviewed"}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
document.getElementById("list").innerHTML=ROWS.map(r=>{const s=st(r);return `<div class="card${s.reviewed?" done":""}" id="c${r.row}">
<img src="${r.img}" alt=""><div><div class="t">#${r.row} · ${esc(r.title)}</div>
<div class="meta">id ${r.id} · ${esc(r.gender)} · ${esc(r.articleType)} · ${esc(r.baseColour)} · ${r.selection.replace("_"," ")}</div>
<div class="lab">Given label: <b>${esc(r.true_label)}</b> &nbsp;·&nbsp; Model said: <b>${esc(r.predicted_label)}</b> (${(+r.confidence).toFixed(2)})</div>
<div class="row">Cause tag: <select data-row="${r.row}" data-f="cause_tag">${TAGS.map(t=>`<option${t===s.cause_tag?" selected":""}>${t}</option>`).join("")}</select></div>
<div class="row"><input type="text" data-row="${r.row}" data-f="note" value="${esc(s.note)}"></div>
<label class="chk"><input type="checkbox" data-row="${r.row}" data-f="reviewed"${s.reviewed?" checked":""}> Reviewed</label></div></div>`}).join("");
document.addEventListener("input",e=>{const el=e.target,row=el.dataset.row;if(!row)return;const r=ROWS.find(x=>x.row==row);
saved[row]=Object.assign(st(r),{[el.dataset.f]:el.type==="checkbox"?el.checked:el.value});
if(el.dataset.f==="reviewed"||el.type!=="checkbox")saved[row].reviewed=el.dataset.f==="reviewed"?el.checked:saved[row].reviewed;
document.getElementById("c"+row).classList.toggle("done",saved[row].reviewed);save()});
function dl(){const cols=["row","id","cause_tag","note","reviewed_by_human"];const q=v=>'"'+String(v).replace(/"/g,'""')+'"';
const lines=[cols.join(",")].concat(ROWS.map(r=>{const s=st(r);return [r.row,r.id,s.cause_tag,s.note,s.reviewed?"yes":"no"].map(q).join(",")}));
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([lines.join("\\n")],{type:"text/csv"}));a.download="error_sheet_reviewed.csv";a.click()}
count();
</script></body></html>"""
page = page.replace("__TAGS__", json.dumps(TAGS)).replace("__ROWS__", json.dumps(rows))
out = ROOT / "artifacts" / "error_review.html"
out.write_text(page)
print(out)
webbrowser.open(out.as_uri())
