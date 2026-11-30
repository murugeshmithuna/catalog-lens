"""P15 Detector 2: the photo contradicts its own description (CLIP zero-shot). Every flag is SUSPECTED.

For each product, score its cached CLIP image embedding against text prompts for every candidate value of a field
and record the stated value's rank and the margin (top score - stated score, in CLIP logit units = 100 * cosine).
Flag when the stated value is outside the top-k AND the margin exceeds a per-field threshold chosen on VAL
(so ~2% of VAL products are flagged in total), then frozen in results/contradiction_thresholds.json for TEST.

Run: python -m catalog_lens.integrity.contradiction --tune   (VAL: choose + freeze thresholds)
     python -m catalog_lens.integrity.contradiction --test   (TEST: apply frozen thresholds, report)
"""
import argparse
import html
import json

import numpy as np
import pandas as pd

from catalog_lens.config import ROOT, load_config

MIN_COLOUR_COUNT = 50
MIN_TYPE_COUNT = 20
TARGET_FLAG_RATE = 0.02
TOP_K = {"colour": 3, "articleType": 3, "gender": 1}
SKIP_COLOURS = {"Multi"}  # "a photo of a multi shirt" is meaningless; multi-colour items are not colour-checked
# Near-synonyms count as a match: CLIP can't be expected to separate Navy Blue from Blue on a 128 px photo.
COLOUR_FAMILIES = [{"Blue", "Navy Blue", "Teal"}, {"White", "Off White", "Cream"}, {"Grey", "Grey Melange", "Charcoal", "Steel", "Silver"},
                   {"Brown", "Tan", "Bronze", "Copper", "Rust", "Khaki"}, {"Beige", "Skin", "Cream", "Peach"},
                   {"Red", "Maroon"}, {"Pink", "Magenta", "Peach"}, {"Purple", "Lavender", "Magenta"},
                   {"Green", "Olive"}, {"Yellow", "Mustard", "Gold"}, {"Orange", "Rust", "Peach"}]
GENDER_WORDS = {"Men": "a man", "Women": "a woman", "Boys": "a boy", "Girls": "a girl"}


def same_family(a: str, b: str) -> bool:
    return a == b or any(a in f and b in f for f in COLOUR_FAMILIES)


def colour_prompt(colour: str, article: str) -> str:
    return f"a photo of a {colour.lower()} {article.lower()}"


def type_prompt(article: str) -> str:
    return f"a photo of a {article.lower()}"


def gender_prompt(g: str, article: str) -> str:
    return f"a photo of {GENDER_WORDS[g]} wearing a {article.lower()}"


def stated_rank_and_margin(scores: np.ndarray, cands: list[str], stated: str, match=lambda a, b: a == b):
    """Rank (0 = top) of the best candidate matching `stated`, and margin = top score - that candidate's score."""
    order = np.argsort(-scores)
    ranked = [cands[i] for i in order]
    r = next(i for i, c in enumerate(ranked) if match(c, stated))
    return r, float(scores[order[0]] - scores[order[r]]), ranked[0]


class TextBank:
    """Caches prompt embeddings (loads CLIP lazily; tests can inject a fake encoder)."""
    def __init__(self, encode=None):
        if encode is None:
            from catalog_lens.embeddings.clip_embed import embed_texts
            encode = embed_texts
        self.encode, self.cache = encode, {}

    def get(self, prompts: list[str]) -> np.ndarray:
        missing = [p for p in dict.fromkeys(prompts) if p not in self.cache]
        if missing:
            for p, e in zip(missing, self.encode(missing)):
                self.cache[p] = e / np.linalg.norm(e)
        return np.stack([self.cache[p] for p in prompts])


def check_items(df: pd.DataFrame, X: np.ndarray, vocab: dict, bank: TextBank, on_model: np.ndarray | None = None,
                skip_colour: np.ndarray | None = None) -> pd.DataFrame:
    """One row per (product, field) that could be checked. X rows align with df rows (unit-norm image embeddings).
    skip_colour: stage-0 mask (unusable / detail_or_text images have no garment colour to compare)."""
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        x = X[i] / np.linalg.norm(X[i])
        # colour
        if (skip_colour is None or not skip_colour[i]) and r.baseColour not in SKIP_COLOURS and r.baseColour in vocab["colours"]:
            cands = vocab["colours"]
            s = 100 * bank.get([colour_prompt(c, r.articleType) for c in cands]) @ x
            rk, m, top = stated_rank_and_margin(s, cands, r.baseColour, same_family)
            rows.append(dict(id=r.id, field="colour", stated=r.baseColour, clip_top=top, rank=rk, margin=m))
        # article type within masterCategory
        cands = vocab["types"].get(r.masterCategory, [])
        if r.articleType in cands and len(cands) > 1:
            s = 100 * bank.get([type_prompt(c) for c in cands]) @ x
            rk, m, top = stated_rank_and_margin(s, cands, r.articleType)
            rows.append(dict(id=r.id, field="articleType", stated=r.articleType, clip_top=top, rank=rk, margin=m))
        # gender, only for on-model photos and gendered listings
        if on_model is not None and on_model[i] and r.gender in GENDER_WORDS:
            cands = list(GENDER_WORDS)
            s = 100 * bank.get([gender_prompt(g, r.articleType) for g in cands]) @ x
            rk, m, top = stated_rank_and_margin(s, cands, r.gender)
            rows.append(dict(id=r.id, field="gender", stated=r.gender, clip_top=top, rank=rk, margin=m))
    return pd.DataFrame(rows)


def apply_rule(chk: pd.DataFrame, thresholds: dict) -> pd.Series:
    k = chk.field.map(TOP_K)
    t = chk.field.map(thresholds)
    return (chk["rank"] >= k) & (chk.margin > t)


def choose_thresholds(chk: pd.DataFrame, n_products: int, target: float = TARGET_FLAG_RATE) -> dict:
    """Same flag rate q among each field's out-of-top-k candidates (largest margins first); bisect q so the union of
    flagged PRODUCTS is ~target of the split. Equal-q keeps one field from swallowing the whole budget."""
    def thr(q):
        out = {}
        for f, k in TOP_K.items():
            m = chk[(chk.field == f) & (chk["rank"] >= k)].margin
            out[f] = float(np.quantile(m, 1 - q)) if len(m) else float("inf")
        return out

    lo, hi = 0.0, 1.0
    for _ in range(40):
        q = (lo + hi) / 2
        rate = chk[apply_rule(chk, thr(q))].id.nunique() / n_products
        lo, hi = (q, hi) if rate < target else (lo, q)
    return thr((lo + hi) / 2)


def vocab_from_train(tr: pd.DataFrame) -> dict:
    cc = tr.baseColour.value_counts()
    colours = [c for c in cc[cc >= MIN_COLOUR_COUNT].index if c not in SKIP_COLOURS]
    types = {}
    for mc, g in tr.groupby("masterCategory"):
        tc = g.articleType.value_counts()
        types[mc] = list(tc[tc >= MIN_TYPE_COUNT].index)
    return {"colours": colours, "types": types}


def gallery(flags: pd.DataFrame, title: str) -> str:
    cards = "".join(
        f'<div class="c"><img src="../{html.escape(r.image_path)}" loading="lazy"><div><div class="t">{html.escape(r.title)}</div>'
        f'<div class="m">id {r.id} · {r.field}</div><div>stated <b>{html.escape(str(r.stated))}</b> · CLIP top '
        f'<b class="x">{html.escape(str(r.clip_top))}</b></div><div class="m">rank {r["rank"]} · margin {r.margin:.2f}</div></div></div>'
        for _, r in flags.iterrows())
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Suspected contradictions</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e4e2dc;--x:#b3261e}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ecebe6;--mut:#9a9992;--card:#1f1f1d;--line:#33322f;--x:#ff8a80}}}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}}
.w{{max-width:980px;margin:auto}} h1{{font-size:20px}} p{{color:var(--mut)}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:10px}}
.c{{display:flex;gap:10px;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}}
.c img{{width:90px;height:120px;object-fit:contain;background:#fff;border-radius:4px}} .t{{font-weight:600}} .m{{color:var(--mut);font-size:12px}} .x{{color:var(--x)}}
</style></head><body><div class="w"><h1>{html.escape(title)}</h1><p>{len(flags)} suspected contradictions, sorted by margin.
CLIP's top pick is not proof: a person has to check each one. Images load from the local data/ folder (not in git).</p>
<div class="g">{cards}</div></div></body></html>"""


def run(split: str, cfg, tune: bool):
    from catalog_lens.embeddings.store import load_embeddings
    from catalog_lens.eval.slices import image_type
    res = cfg["paths"]["results"]
    tr = pd.read_parquet(ROOT / "data" / "train.parquet")
    df = pd.read_parquet(ROOT / "data" / f"{split}.parquet").set_index("id")
    X, ids = load_embeddings(split, "image", cfg)
    df = df.loc[ids].reset_index()
    it = image_type(split, cfg).set_index("id").loc[ids]
    vocab = vocab_from_train(tr)
    chk = check_items(df, X, vocab, TextBank(), on_model=(it.image_type == "on_model").to_numpy())
    thr_path = res / "contradiction_thresholds.json"
    (res / "contradiction_vocab.json").write_text(json.dumps(vocab, indent=2))  # lets the API run without train data
    if tune:
        thresholds = choose_thresholds(chk, len(df))
        thr_path.write_text(json.dumps({"chosen_on": split, "target_flag_rate": TARGET_FLAG_RATE, "top_k": TOP_K,
                                        "margin_thresholds": thresholds, "frozen": True}, indent=2))
    else:
        frozen = json.loads(thr_path.read_text())
        assert frozen["chosen_on"] == "val", "thresholds must be chosen on val"
        thresholds = frozen["margin_thresholds"]
    chk["flag"] = apply_rule(chk, thresholds)
    meta = df.set_index("id")[["title", "image_path"]]
    chk = chk.join(meta, on="id")
    flags = chk[chk.flag].sort_values("margin", ascending=False).copy()
    flags["status"], flags["human_verdict"], flags["note"] = "suspected_contradiction", "", ""
    flags[["id", "title", "field", "stated", "clip_top", "rank", "margin", "image_path", "status", "human_verdict", "note"]].to_csv(
        res / f"flags_contradiction_{split}.csv", index=False)
    chk.drop(columns=["title", "image_path"]).to_csv(res / f"contradiction_scores_{split}.csv", index=False)
    (res / f"flags_contradiction_{split}_gallery.html").write_text(gallery(flags, f"Suspected photo/description contradictions ({split})"))
    summary = {"split": split, "status": "suspected (not human-verified)", "n_products": len(df),
               "n_products_flagged": int(flags.id.nunique()), "flag_rate": flags.id.nunique() / len(df),
               "checked_by_field": chk.field.value_counts().to_dict(), "flagged_by_field": flags.field.value_counts().to_dict(),
               "thresholds": thresholds, "top_k": TOP_K,
               "top_confusions": {f: {f"{a} -> {b}": int(n) for (a, b), n in flags[flags.field == f].groupby(["stated", "clip_top"])
                                      .size().sort_values(ascending=False).head(8).items()} for f in TOP_K}}
    (res / f"flags_contradiction_{split}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(flags[["field", "stated", "clip_top", "margin", "title"]].head(25).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tune", action="store_true")
    g.add_argument("--test", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    run("val" if a.tune else "test", cfg, tune=a.tune)


if __name__ == "__main__":
    main()
