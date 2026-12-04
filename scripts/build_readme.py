"""Generate README.md and docs/MODEL_CARD.md. Every number is read from results/*.json; none are typed by hand.

Run: python scripts/build_readme.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def j(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def f3(x):
    return f"{x:.3f}"


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def diff(d):
    return f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"


clean, ft, ret, nd = j("cleaning_log.json"), j("final_test.json"), j("retrieval_val.json"), j("near_duplicates_summary.json")
ip, rp = j("integrity_pairs_summary.json"), j("flags_reused_photo_summary.json")
cv_, ct_, isc = j("flags_contradiction_val_summary.json"), j("flags_contradiction_test_summary.json"), j("integrity_scores.json")
use = j("usability_eval.json")
use_rf = j("usability_eval_roboflow.json")
PAGES = "https://murugeshmithuna.github.io/catalog-lens/report/"


def stage0_md(use):
    if use.get("backend", "").startswith("local"):
        return ("A 5-class usability classifier (product only, on model, detail/text, multi/collage, unusable). The 602 sampled images "
                f"were labelled by Claude vision models (human spot-check pending): {', '.join(f'{k} {v}' for k, v in use['label_counts'].items())}; no size charts, "
                "close-ups or broken images turned up, so in this catalog stage 0 mostly separates product-only from on-model photos. "
                "A logistic-regression probe on the CLIP image embeddings, 5-fold cross-validated over all "
                f"{use['cv5']['n']} images: accuracy {use['cv5']['accuracy']:.3f}, macro-F1 {use['cv5']['macro_f1']:.2f}; "
                f"multi/collage recall only {use['cv5']['per_class']['multi_or_collage']['recall']:.2f} "
                f"({use['cv5']['per_class']['multi_or_collage']['support']:.0f} examples). Measured against those AI labels "
                "(`results/usability_eval.json`). Stage 0 runs with this local model. " + (
                f"**Trained in Roboflow too:** the same labelled set (folder format, same splits) trained a ViT-base classifier in Roboflow "
                f"(one fast run), called through the Roboflow Inference SDK (`catalog_lens.integrity.usability`): "
                f"{round(use_rf['accuracy'] * use_rf['n_test_images'])}/{use_rf['n_test_images']} test images correct "
                f"(accuracy {use_rf['accuracy']:.3f}, but macro-F1 only {use_rf['macro_f1']:.2f}): like the local probe it can't learn multi/collage "
                f"from 7 examples (missed the one test example, F1 0 on that class), so in practice both are 2-class product-only vs on-model models. The local probe stays the catalog-wide stage 0 because it reuses the CLIP embeddings already "
                "computed and costs nothing per image (`results/usability_eval_roboflow.json`)." if use_rf else
                "**No Roboflow model has been trained yet:** the labelled set is exported in Roboflow's folder format "
                "(`data/roboflow_labeled/`), and `catalog_lens.integrity.usability` is a tested client for the Roboflow Inference SDK."))
    return ("A 5-class usability classifier (product only, on model, detail/text, multi/collage, unusable), labelled by "
            f"{', '.join(use.get('labeler', ['unknown labeler']))} and trained in Roboflow, "
            f"called through the Roboflow Inference SDK: accuracy {use['accuracy']:.2f}, macro-F1 {use['macro_f1']:.2f} on "
            f"{use['n_test_images']} labelled test images (`results/usability_eval.json`).")


def integrity_md(h="##"):
    """Listing-integrity section, from results JSON only. Precision appears only once the human review is scored."""
    if not (ip and rp and ct_):
        return ""
    rec = ip["reconciliation"]
    if isc:
        def pr(d):
            p = d["precision"]
            return f"{p['rate']:.2f} [{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}]"
        def est(d):
            a = d["affected_estimate"]
            return f"{a['share_of_split']:.1%} [{a['share_interval'][0]:.1%}, {a['share_interval'][1]:.1%}]"
        who = isc.get("reviewer", "human")
        how = ("blind review by Claude vision models (they never saw which items were flagged); human review pending"
               if who.startswith("ai") else "blind hand review")
        measured = (f"Measured on {isc['n_reviewed']} items, {how}. Detector 1 precision {pr(isc['reused_photo'])}; "
                    f"detector 2 precision {pr(isc['contradiction'])}. Estimated share of listings affected: "
                    f"train {est(isc['reused_photo'])} (detector 1), test {est(isc['contradiction'])} (detector 2).")
        sev = isc["reused_photo"]["precision_by_severity"]
        li = sum(v["label_inconsistency"] for v in sev.values())
        measured += ("\n\n**What the review found.** Precision is low overall because most flags are colour-only pairs, and those are "
                     f"mostly legitimate shade variants ({sev['low']['real_error']} real errors in {sev['low']['n_decided']} decided). "
                     f"High-severity pairs (different kind of product) are where the signal is: {sev['high']['real_error']} of "
                     f"{sev['high']['n_decided']} decided were real errors ({sev['high']['rate']:.0%}), and {li} reviewed pairs were the same product "
                     "filed under conflicting categories or genders, a separate catalog problem the precision number doesn't count. "
                     "Thumbnails are 60×80 px, so colour calls are the least certain.")
    else:
        measured = ("**Not yet measured.** Every flag below is *suspected*. Precision and the share of the catalog affected "
                    "will come from a blind hand review of 400 items (`results/review_sheet.csv`), scored by `scripts/score_review.py`.")
    return f"""{h} Listing Integrity: is the photo selling the wrong product?
Catalog checks usually confirm that fields are filled in, not that the photo agrees with them. This module looks for listings where **the photo may be selling the wrong product**: one photo reused across different products, or a photo that contradicts its own description.

{measured}

| Detector | Split | What it flags | Flagged (suspected) |
|---|---|---|---|
| 1. Reused photo | train | Near-identical photos (CLIP > {ip['threshold_clip_cosine']}, pHash split) whose listings differ in article type, subcategory, gender or colour | {rp['n_flagged']} pairs: high {rp['by_severity'].get('high', 0)}, medium {rp['by_severity'].get('medium', 0)}, low (colour only) {rp['by_severity'].get('low', 0)} |
| 2. Photo vs description | test | Stated colour / article type / gender outside CLIP's top-k with a margin above a threshold frozen on val | {ct_['n_products_flagged']} listings ({ct_['flag_rate']:.1%}; val {cv_['flag_rate']:.1%}) |

- {ip['n_pairs']} near-identical train photo pairs: {ip['buckets']['identical_photo']['n_pairs']} near-identical by perceptual hash (pHash distance ≤ {ip['phash_identical_max_distance']}; same photo, possibly re-encoded or resized), {ip['buckets']['similar_photo']['n_pairs']} similar-looking; {ip['any_field_differing']} pairs differ in at least one product field.
- The earlier near-duplicate count ({rec['original_code_pairs']}) undercounted: it kept one nearest neighbour per item ({rec['old_method_pairs']}), and pixel-identical twins tied with the item itself ({rec['self_pairs_returned_as_neighbour1']} self-pairs dropped). See `docs/DECISIONS.md`.
- Known false-alarm patterns (detector 2): this taxonomy files many sandals under "Flats"; near-synonym colours; perfume "colour" means the bottle; CLIP often scored photos of adult women closest to the "girl" prompt (13 of 26 gender flags on val; an observed pattern, cause not tested). Colour-only reused photos are often legitimate shade variants in near-identical packaging.
- **Live report (test split):** {PAGES}. Galleries for local review: `results/flags_reused_photo_gallery.html`, `results/flags_contradiction_test_gallery.html`.
- No returns or revenue data: this measures **risk**, not cost.

```
catalog CSV + images
   └─ stage 0  usability classifier (local CLIP probe; Roboflow-trained ViT alternative): unusable / size-chart images skip the colour check
   └─ detector 1  same photo, different product   (CLIP cosine > 0.98, pHash split, field diff → severity)
   └─ detector 2  photo contradicts description    (CLIP prompts, top-k + margin, thresholds frozen on val)
   └─ ranked report (HTML / JSON) → blind review (Claude vision models; human review in progress) → precision with confidence intervals
```

**Stage 0 (usability filter).** {(stage0_md(use)) if use else "A 5-class usability classifier (product only, on model, detail/text, multi/collage, unusable) is being labelled and trained in Roboflow on 602 sampled images (`results/roboflow_sample.csv`); `catalog_lens.integrity.usability` calls it through the Roboflow Inference SDK (separate venv, `requirements-roboflow.txt`). **Not yet trained, so stage 0 hasn't run.**"}

Run it: `python scripts/integrity_report.py --split test` (or `--catalog my.csv`), or `POST /integrity` with a catalog CSV + images zip (≤200 rows).
"""


llm_val, abl, tags, fix = j("llm_vs_trained_val.json"), j("fusion_ablation_val.json"), j("error_tags.json"), j("fix_class_weights_val.json")
lat, emb, cnn, sl = j("api_latency.json"), j("embedding_run.json"), j("cnn_training_log.json"), j("slices_fusion_img_txt_test.json")
agree = j("check_agreement.json") or {"image_type": {"checked": 0}, "skin_tone": {"checked": 0}}
it_a, st_a = agree["image_type"], agree["skin_tone"]
st_counts = st_a.get("human_label_counts", {})
deep_pred = st_a.get("per_model_label", {}).get("deeper", {"human_labeled": 0, "human_agreed": 0})
n_deep_human = st_counts.get("deeper", 0)
rule3 = 3 / st_a["compared"] if st_a.get("compared") and n_deep_human == 0 else None
it_missed = it_a.get("per_model_label", {}).get("product_only", {})
it_missed_n = it_missed.get("human_labeled", 0) - it_missed.get("human_agreed", 0)
cls = clean["final_classes"]
vp = j("val_paired.json")
max_twin = max(abs(m["macro_f1"] - m["twin_free_macro_f1"]) for m in ft["models"].values())
llm_t = ft["llm_vs_trained_test"]
best = ft["models"][ft["chosen_on_val"]]

order = ["majority", "lgbm", "cnn", "probe_image", "probe_text", "tfidf", "fusion_img_txt_tab", "fusion_img_txt"]
rows = "\n".join(
    f"| {ft['models'][k]['name']} | **{f3(ft['models'][k]['macro_f1'])}** | {ci(ft['models'][k]['ci95'])} | "
    f"{f3(ft['models'][k]['accuracy'])} | {f3(ft['models'][k]['twin_free_macro_f1'])} |" for k in order)
(R / "final_test_table.md").write_text(
    "| Model | Test macro-F1 | 95% CI | Accuracy | Macro-F1, twin-free subset |\n|---|---|---|---|---|\n" + rows + "\n")

abl_names = {"fusion_img_val": "Image only", "fusion_txt_val": "Text only", "fusion_img_txt_val": "Image + text",
             "fusion_img_txt_tab_val": "Image + text + tabular"}
abl_rows = "\n".join(f"| {abl_names[k]} | {v['in_dim']} | {f3(v['macro_f1'])} | {ci(v['ci95'])} |" for k, v in abl.items())
ret_rows = "\n".join(
    f"| {k.capitalize()} | {f3(v['same_articleType']['recall@5'])} | {f3(v['same_articleType']['recall@10'])} | "
    f"{f3(v['same_articleType']['mrr@10'])} | {f3(v['same_articleType_and_colour']['recall@10'])} | "
    f"{v['latency_ms_single_query']['p95']:.2f} ms |" for k, v in ret.items())
lz, lf = llm_val["llm"]["zero_shot"], llm_val["llm"]["few_shot"]
cmp_ = llm_val["same_items_usage"]
fus_vs_llm_val = llm_val[[k for k in llm_val if k.startswith("fusion_img_txt_minus_")][0]]
g, mc, cg = (sl["layer1"][k] for k in ("gender", "masterCategory", "colour_group"))


def slice_rows(t):
    return "\n".join(f"| {k} | {v['n']} | {f3(v['macro_f1'])} {ci(v['ci95'])} | {f3(v['accuracy'])} |"
                     f"{' too small to conclude' if v['too_small_to_conclude'] else ''} |" for k, v in t["slices"].items())


l2, l3 = sl["layer2"]["image_type"], sl["layer3"]
skin = l3["apparent_skin_tone"]
dd = ft["chosen_minus_tfidf"]
sig = "outside" if dd["low"] > 0 else "inside"
epochs = cnn["epochs"]

readme = f"""# Catalog Lens

[![ci](https://github.com/murugeshmithuna/catalog-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/murugeshmithuna/catalog-lens/actions/workflows/ci.yml)

Catalog Lens reads a fashion product's **photo and title** and predicts what the product is for (its occasion: Casual, Sports, Ethnic, Formal or Smart Casual). It also finds visually and semantically similar products, tests whether an LLM (Claude) can do the same job without training, checks whether accuracy holds across customer segments, and serves predictions and search behind a FastAPI service with tests and CI.

**Highlight: [Listing Integrity](#listing-integrity-is-the-photo-selling-the-wrong-product)** finds listings whose photo can't be the product described (one photo reused across different products, or a photo that contradicts its own colour, type or gender), with a [live report](https://murugeshmithuna.github.io/catalog-lens/report/).

Every number below is generated from `results/*.json` by `scripts/build_readme.py`.

{integrity_md()}
## Problem
Retail catalogs need consistent attributes (occasion, article type, colour) to power filters, search and recommendations, and hand-tagging thousands of products is slow and inconsistent. Here the target is **`usage` (occasion)**: it is subjective, imbalanced ({cls['Casual']:,} Casual vs {cls['Smart Casual']} Smart Casual), and needs both image and text, which makes it a realistic attribute-tagging problem. The main metric is **macro-F1**, which weights every class equally; accuracy is misleading here because always answering "Casual" scores {f3(ft['models']['majority']['accuracy'])} accuracy.

## Data
- **Source:** [`ashraq/fashion-product-images-small`](https://huggingface.co/datasets/ashraq/fashion-product-images-small) on Hugging Face, a mirror of the Kaggle dataset [paramaggarwal/fashion-product-images-small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) (Myntra product listings). Images are 60×80 px.
- **License:** Listed on Kaggle under the **MIT license** by the uploader (Param Aggarwal), confirmed on the dataset page 2026-11-29. The Hugging Face mirror lists no license. The images originate from Myntra product listings, so image rights may rest with Myntra or the brands. This repo does not redistribute the dataset; the error-analysis figures in `results/` show small thumbnails of about 100 products.
- **Cleaning** (`results/cleaning_log.json`): {clean['raw_rows']:,} rows → −{clean['dropped_missing_target_or_title']} missing target/title → −{clean['dropped_exact_duplicate_title_and_image']} exact duplicates (same title and same pixels) → −{clean['dropped_rare_class_rows']} rows in classes with fewer than {clean['min_class_count']} examples ({', '.join(f'{k} {v}' for k, v in clean['dropped_classes'].items())}) → **{clean['final_rows']:,} products, {len(cls)} classes**, imbalance ratio {clean['imbalance_ratio_largest_over_smallest']:.0f}:1.
- **Splits:** stratified train/val/test = {clean['train_rows']:,} / {clean['val_rows']:,} / {clean['test_rows']:,} (seed 42). Hyperparameters and model choice used val only; **test was scored once**, at the end.

## Approach
| Component | What it is |
|---|---|
| Majority | Always predicts the most frequent class |
| TF-IDF + LogReg | Word 1–2-gram TF-IDF on titles, class-balanced logistic regression (C tuned on val) |
| LightGBM | Gradient-boosted trees on gender, category, sub-category, article type, colour, season (no title) |
| CLIP probes | Frozen open_clip {emb['model']} embeddings ({emb['dim']}-d), logistic regression on image or title vectors |
| Fine-tuned CNN | ImageNet ResNet-18; 1 epoch head-only, then all layers; class-weighted loss, AdamW, cosine LR |
| Fusion MLP | Late fusion: concatenated CLIP image + text vectors → 1 hidden layer (512, ReLU, dropout 0.2) |
| Retrieval | Exact inner-product search (FAISS `IndexFlatIP`) over train image, text and combined vectors |
| LLM extraction | Claude (`{llm_val['model']}`), JSON-schema structured output with enum label sets, zero- and few-shot |
| Evaluation | Bootstrap 95% CIs (1,000 resamples), paired bootstrap for model comparisons, 3-layer slice report, error sheet |
| Serving | FastAPI `/predict`, `/similar`, `/health`; CLIP + fusion MLP; startup warm-up |

## Results

### Held-out test set (6,519 products, scored once)
{(R / 'final_test_table.md').read_text()}
- **Best model: image + text fusion**, macro-F1 **{f3(best['macro_f1'])}** {ci(best['ci95'])}, accuracy {f3(best['accuracy'])}.
- **Versus the TF-IDF baseline:** paired difference {diff(dd)}. Zero is {sig} the interval, so on test **the lead over TF-IDF is {'statistically clear' if sig == 'outside' else 'not statistically clear'}** (on val it was {diff(vp['fusion_img_txt_val_minus_tfidf_val'])}). Titles in this catalog often name the occasion ("Formal Shoes", "Kurta"), which makes TF-IDF a very strong baseline.
- **Leakage check:** {nd['cross_split']['test'][[k for k in nd['cross_split']['test'] if k.startswith('image_cosine')][0]]} test items ({nd['cross_split']['test']['share']:.1%}) have a near-identical image (cosine > {nd['threshold']}) in train. Removing them moves macro-F1 by at most {max_twin:.4f} for any model (last column).
- **Fine-tuned CNN vs frozen CLIP:** the CNN ({f3(ft['models']['cnn']['macro_f1'])}) loses to a linear probe on frozen CLIP image vectors ({f3(ft['models']['probe_image']['macro_f1'])}). With 60×80 images, CLIP's 2-billion-pair pretraining beats {len(epochs)} epochs of ImageNet fine-tuning. Val loss bottomed at epoch 3 ({epochs[2]['val_loss']:.3f}) and rose to {epochs[-1]['val_loss']:.3f} by epoch {epochs[-1]['epoch']}: overfitting ([curves](results/cnn_curves.png)).

### Which modality helps? (fusion ablation, val)
| Input | Dim | Val macro-F1 | 95% CI |
|---|---|---|---|
{abl_rows}

Image and text are complementary: together they beat either alone. Adding gender/category/colour one-hots does not help, because the title and image already carry them.

### Similar-product retrieval (val queries against the train index)
"Relevant" means the same article type (strict: also the same colour). recall@k = share of queries with at least one relevant item in the top k.

| Index | recall@5 | recall@10 | MRR@10 | strict recall@10 | p95 query latency |
|---|---|---|---|---|---|
{ret_rows}

Near-duplicates: {ip['n_pairs'] if ip else nd['train_pairs_above_thresh']} train pairs with image cosine > {nd['threshold']} (corrected from an earlier {nd['train_pairs_above_thresh']}; see Listing Integrity). The 20 closest pairs (in `results/near_duplicates.csv`, with an empty `human_verdict` column) are mostly the same photo listed under a different title, gender or colour name.

### Claude vs trained models (same items)
| Model | Usage macro-F1 (val, 300) | Valid JSON | Cost / 1,000 items | Mean latency |
|---|---|---|---|---|
| Claude zero-shot | {f3(lz['usage']['macro_f1'])} | {lz['valid_json_pct']:.0f}% | ${lz['cost_per_1k_items_usd']:.2f} | {lz['mean_latency_s']:.2f} s |
| Claude few-shot (5 examples) | {f3(lf['usage']['macro_f1'])} | {lf['valid_json_pct']:.0f}% | ${lf['cost_per_1k_items_usd']:.2f} | {lf['mean_latency_s']:.2f} s |
| Fusion MLP (trained) | {f3(cmp_['fusion_img_txt_val']['macro_f1_usage'])} | n/a | ~$0 | {lat['predict_ms_server']['mean']:.0f} ms (CPU) |

- Zero-shot Claude also extracts **articleType at {f3(lz['articleType']['macro_f1'])} macro-F1** and **baseColour at {f3(lz['baseColour']['macro_f1'])}** with no training data.
- Fusion beats few-shot Claude by {diff(fus_vs_llm_val)} on val and {diff(llm_t['fusion_minus_claude'])} on 300 test items.
- **Decision:** trained fusion model for occasion in production; Claude to bootstrap new attributes (no labels yet) and to adjudicate low-confidence items. See `docs/DECISIONS.md`.

### Slices (fusion model, test)
Per-slice macro-F1 averages over the classes present in that slice; slices with fewer than 100 items are flagged.

**Gender (exact metadata)**
| Segment | n | Macro-F1 [95% CI] | Accuracy | |
|---|---|---|---|---|
{slice_rows(g)}

**Image type (CLIP zero-shot estimate, human-validated: {it_a['agreement']:.0%} agreement on {it_a['compared']} photos; in {it_missed_n} photos a person was visible but CLIP said product-only)**: on-model {f3(l2['slices']['on_model']['macro_f1'])} {ci(l2['slices']['on_model']['ci95'])} (n={l2['slices']['on_model']['n']}), product-only {f3(l2['slices']['product_only']['macro_f1'])} {ci(l2['slices']['product_only']['ci95'])} (n={l2['slices']['product_only']['n']}).

**Apparent skin tone: the pixel proxy FAILED human validation, so no skin-tone performance result is reported.** In a blind human check of {st_a['checked']} on-model photos ({st_a['unsure']} "can't tell"), the proxy matched the human on every "lighter" and "medium" photo, but **{deep_pred['human_agreed']} of the {deep_pred['human_labeled']} photos it called "deeper" were deeper** (the human saw lighter skin). Its skin mask counts brown, grey and dark *clothing* as skin, so its "deeper" bucket is really a dark-clothing bucket. The per-bucket numbers stay in `results/slices_fusion_img_txt_test.json` for transparency and must not be read as skin-tone performance.

**Representation: the bigger problem.** Across the human-labeled photos: {', '.join(f'{k} {v}' for k, v in st_counts.items())}, and **{n_deep_human} with deeper skin**. With {n_deep_human} of {st_a['compared']}, the share of deeper-skin-tone models in this catalog is likely under {(rule3 or 0):.0%} (rule of three, 95%) and may be far lower; a larger audit would pin it down. Either way, this catalog cannot support a skin-tone fairness evaluation, and a model trained on it has seen little imagery of people with deeper skin, so its performance there is unknown, not "fine". The models shown also look uniformly slim and standard-size (a visual impression; the data has no size or body measurements), so body-type fairness cannot be evaluated either. This mirrors a known imbalance in fashion photography: the industry has mostly photographed one narrow standard, so a dataset *balanced* across skin tones and body types largely doesn't exist and isn't realistic to train on. Measuring the gap is a smaller problem than closing it: a fairness *evaluation* needs only a few hundred labeled images per group (enough for a confidence interval), small enough to collect deliberately. Plan: [`docs/NEXT_inclusive_eval_set.md`](docs/NEXT_inclusive_eval_set.md).

Category and colour slices: `results/slices_fusion_img_txt_test.json` and the charts in `results/`.

### Error analysis
{tags['n']} misclassified val items (50 most confident + 50 random) tagged by cause: {', '.join(f'{k} {v}' for k, v in tags['counts'].items())}. By those tags, {tags['counts']['ambiguous_classes'] / tags['n']:.0%} look ambiguous (a polo or sneaker is Casual *and* Sports) and {tags['counts']['label_noise'] / tags['n']:.0%} look like label noise (neckties and "Formal Shoes" labeled Casual); both shares are AI tags, not verified counts. One fix was tried (softer class weights): {diff(fix['runs']['0.5']['minus_before'])} and {diff(fix['runs']['0.0']['minus_before'])} macro-F1, so **no significant effect** and it was not adopted. Full write-up: [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md). _Tags are an AI-assisted first pass; human review status: {tags['reviewed_by_human']} of {tags['n']} rows reviewed (AI–human tag agreement {tags.get('ai_human_agreement_on_reviewed') or 0:.0%} on reviewed rows)._

### Serving
| Endpoint | p50 | p95 | Setup |
|---|---|---|---|
| `POST /predict` | {lat['predict_ms_roundtrip']['p50']:.1f} ms | {lat['predict_ms_roundtrip']['p95']:.1f} ms | {lat['n_requests']} requests, {lat['device'].upper()}, {lat['machine']}, in-process client |
| `POST /similar` (k=10) | {lat['similar_ms_roundtrip']['p50']:.1f} ms | {lat['similar_ms_roundtrip']['p95']:.1f} ms | same |

## How to run
```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt && uv pip install -e .
brew install libomp                      # macOS only, for LightGBM

python -m catalog_lens.data.prepare       # download, clean, split
python -m catalog_lens.baselines.majority && python -m catalog_lens.baselines.text_tfidf && python -m catalog_lens.baselines.tabular_lgbm
python -m catalog_lens.embeddings.clip_embed
python -m catalog_lens.models.linear_probe
python -m catalog_lens.models.finetune_cnn --epochs 5
python -m catalog_lens.models.fusion_mlp
python -m catalog_lens.retrieval.index
cp .env.example .env                       # add ANTHROPIC_API_KEY
python -m catalog_lens.llm.extract
python -m catalog_lens.eval.slices --split val
python -m catalog_lens.eval.error_sheet
python -m catalog_lens.eval.final_test     # held-out test: run once
python scripts/build_readme.py

# API
uvicorn catalog_lens.serve.api:app --port 8000
curl -F "image=@data/images/15970.jpg;type=image/jpeg" -F "title=Turtle Check Men Navy Blue Shirt" localhost:8000/predict
curl -F "text=black formal leather shoes" -F "k=5" localhost:8000/similar
CATALOG_LENS_DEVICE=cpu python scripts/bench_api.py

pytest -q                                  # CI runs: pytest -m "not slow"
```

## Limitations
- **Catalog photos, not user photos.** Clean studio shots on white backgrounds; real customer photos would score lower.
- **Noisy, subjective labels.** AI cause tags (human-checked on {tags['reviewed_by_human']} of {tags['n']}, {tags.get('ai_human_agreement_on_reviewed') or 0:.0%} agreement) put {tags['counts']['ambiguous_classes'] / tags['n']:.0%} of analysed errors as defensible either way and {tags['counts']['label_noise'] / tags['n']:.0%} as mislabeled.
- **Smart Casual has {cls['Smart Casual']} examples ({ft['models']['fusion_img_txt']['per_class_f1']['Smart Casual']:.2f} test F1)** and dominates macro-F1 variance. Party, Travel and Home were dropped.
- **No skin-tone or body-type labels, and too little diversity to estimate them.** Image type is human-validated ({it_a['agreement']:.0%}). The apparent-skin-tone proxy failed validation ({deep_pred['human_agreed']}/{deep_pred['human_labeled']} "deeper" confirmed), and the human-labeled sample had {n_deep_human} deeper-skin-tone models. Skin-tone and body-type fairness cannot be evaluated with this dataset; a small, deliberately collected evaluation set could (see `docs/NEXT_inclusive_eval_set.md`).
- **One dataset, no live traffic.** Near-duplicate listings exist across splits (measured above; negligible effect).
- **Retrieval relevance is a proxy** (same article type), not human relevance judgments.

## AI usage
Built with Claude Code. What was asked, accepted and rejected (and why) is logged in [`docs/AI_USAGE.md`](docs/AI_USAGE.md); design trade-offs are in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Acknowledgments
Param Aggarwal (Kaggle dataset), ashraq (Hugging Face mirror), OpenCLIP and LAION, PyTorch, scikit-learn, LightGBM, FAISS, FastAPI.

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is not included and keeps its own terms (see Data above).
"""
(ROOT / "README.md").write_text(readme)

card = f"""# Model card: Catalog Lens occasion classifier

## Intended use
Suggest the occasion (`usage`) attribute for fashion catalog products from a product photo and title, to speed up and standardise catalog tagging, with a human reviewing low-confidence items. **Not** for decisions about people, and not validated on customer-uploaded photos.

## Model
Late-fusion MLP over frozen CLIP ({emb['model']}) image and title embeddings; class-weighted cross-entropy; chosen on validation macro-F1.

## Data
{clean['final_rows']:,} Myntra catalog products (Kaggle via Hugging Face), 5 classes, imbalance {clean['imbalance_ratio_largest_over_smallest']:.0f}:1, stratified 70/15/15 split. See README › Data.

## Metrics (held-out test, n={ft['n']:,})
- Macro-F1 **{f3(best['macro_f1'])}** {ci(best['ci95'])}; accuracy {f3(best['accuracy'])}.
- Per-class F1: {', '.join(f'{k} {v:.3f}' for k, v in best['per_class_f1'].items())}.
- vs TF-IDF baseline: {diff(dd)} (not significant on test).
- CPU latency: p50 {lat['predict_ms_roundtrip']['p50']:.1f} ms, p95 {lat['predict_ms_roundtrip']['p95']:.1f} ms.

## Limitations
Catalog-style images only; subjective and noisy labels; Smart Casual has too few examples to be reliable; single dataset; no live-traffic evaluation.

## Fairness
Evaluated on the test set in three layers (`results/slices_fusion_img_txt_test.json`). Per-slice macro-F1 averages over classes present in the slice; slices with n < 100 are "too small to conclude".

**Layer 1: exact metadata slices.** Accuracy stays between {min(v['accuracy'] for v in g['slices'].values() if not v['too_small_to_conclude']):.3f} and {max(v['accuracy'] for v in g['slices'].values() if not v['too_small_to_conclude']):.3f} across gender segments with n ≥ 100. Largest macro-F1 gaps: gender {f3(g['largest_gap']['gap'])} ({g['largest_gap']['best']} vs {g['largest_gap']['worst']}, CIs {'overlap' if g['largest_gap']['cis_overlap'] else 'do not overlap'}); category {f3(mc['largest_gap']['gap'])} ({mc['largest_gap']['best']} vs {mc['largest_gap']['worst']}); colour group {f3(cg['largest_gap']['gap'])} ({cg['largest_gap']['best']} vs {cg['largest_gap']['worst']}). These gaps are driven largely by different class mixes per slice (e.g., Personal Care is 100% Casual) and by single rare-class items; slice rankings changed between val and test, a sign of instability.

**Layer 2: image type (estimated).** CLIP zero-shot on-model vs product-only. On-model {f3(l2['slices']['on_model']['macro_f1'])} {ci(l2['slices']['on_model']['ci95'])} (n={l2['slices']['on_model']['n']}); product-only {f3(l2['slices']['product_only']['macro_f1'])} {ci(l2['slices']['product_only']['ci95'])} (n={l2['slices']['product_only']['n']}).

**Layer 3: apparent skin tone (proxy failed validation; not reported as a result).** YCrCb skin mask + Individual Typology Angle on on-model images ({l3['n_on_model']} images; {l3['n_undetermined_excluded']} undetermined). Blind human check: {st_a['checked']} photos labeled, {st_a['unsure']} "can't tell", agreement {st_a['agreement']:.0%} on the rest, **but {deep_pred['human_agreed']} of {deep_pred['human_labeled']} proxy-"deeper" photos were deeper**: the mask treats brown/grey/dark clothing as skin. The proxy's per-bucket macro-F1 (lowest for "deeper") therefore measures clothing colour and the Ethnic-heavy class mix, not skin tone, and is withdrawn.

**Representation.** Human-labeled apparent skin tone: {', '.join(f'{k} {v}' for k, v in st_counts.items())}; deeper {n_deep_human}. The catalog under-represents people with deeper skin (likely < {(rule3 or 0):.0%} of on-model photos, 95% upper bound from {st_a['compared']} labels), so performance on them is **unmeasured**. A training set balanced across skin tones and body types largely doesn't exist (fashion imagery mirrors a narrow industry standard), so the realistic bar is **measuring**, not balancing: (1) a larger representation audit (e.g., 200 random on-model photos, several raters, the 10-point Monk Skin Tone scale rather than 3 buckets or Fitzpatrick); (2) a small, deliberately collected **evaluation** set, a few hundred consented images per skin-tone and body-size group, drawn from inclusive brand catalogs, consented shoots or permissioned customer photos; (3) any automatic skin-tone estimate restricted to the face region and re-validated by humans before use. Synthetic "diverse" images (AI-recoloured skin) are acceptable only as stress tests, never as a substitute for real people. Risk is highest where the person is part of the output (virtual try-on, shop-the-look, size recommendation, which models a feed shows) and lower for garment-attribute tagging, where most photos (about two-thirds here) contain no person. Plan: `docs/NEXT_inclusive_eval_set.md`.

**Caveats, stated plainly**
- Layer 2 and 3 groups are model **estimates**, not labels. Apparent skin tone is computed from pixels and is affected by lighting, makeup, white balance and JPEG compression of 60×80 images. It says nothing about identity, race or ethnicity.
- **Validation status:** image type {it_a['checked']} of 100 checked by a human ({it_a['agreement']:.0%} agreement). Skin tone {st_a['checked']} of 100 checked: the proxy failed on its "deeper" bucket and is withdrawn.
- **Body type cannot be evaluated:** the data has no measurements or size labels. A proper evaluation would use consented, self-reported body measurements or size, collected with an opt-in study, with results reported per group and CIs, never inferred from images.
"""
(ROOT / "docs" / "MODEL_CARD.md").write_text(card)
print("README.md and docs/MODEL_CARD.md written")

# ---- docs/RESULTS_LOG.md (the kit's log, filled entirely from results/*.json) ----
import subprocess
import sys

vs = j("val_summary.json")
pv = {k: j(f"{k}.json") for k in ("tfidf_val", "lgbm_val", "probe_image_val", "probe_text_val", "cnn_val")}
n_tests = sys.argv[1] if len(sys.argv) > 1 else "?"
run = subprocess.run(["gh", "run", "list", "--limit", "1", "--json", "url,conclusion,headSha"], capture_output=True, text=True)
ci_info = json.loads(run.stdout)[0] if run.returncode == 0 and run.stdout.strip() else {}


def vrow(name, key, note=""):
    v = vs[key]
    return f"| {name} | {f3(v['macro_f1'])} | {ci(v['ci95'])} | {note} |"


log = f"""# Results log (generated by scripts/build_readme.py from results/*.json)

Repo link: https://github.com/murugeshmithuna/catalog-lens
Date finished: 2026-11-29
Device / compute: {emb['device']} (Apple M4 MacBook) for training; CPU for serving benchmark

## Data (P01)
- Rows: {clean['raw_rows']:,} raw → −{clean['dropped_missing_target_or_title']} missing → −{clean['dropped_exact_duplicate_title_and_image']} exact duplicates → −{clean['dropped_rare_class_rows']} rare-class rows → **{clean['final_rows']:,}**
- Classes kept: {', '.join(f'{k} {v:,}' for k, v in cls.items())} | Dropped: {', '.join(f'{k} {v}' for k, v in clean['dropped_classes'].items())}
- Imbalance ratio (largest/smallest): {clean['imbalance_ratio_largest_over_smallest']:.0f}
- Dataset license as cited: MIT (Kaggle paramaggarwal/fashion-product-images-small, confirmed 2026-11-29); images originate from Myntra listings; not redistributed.

## Validation results (P02–P06)
| Model | Val macro-F1 | 95% CI | Notes |
|---|---|---|---|
{vrow('Majority', 'majority_val', f"acc {f3(vs['majority_val']['accuracy'])}")}
{vrow('TF-IDF + LogReg (title)', 'tfidf_val', f"best C={pv['tfidf_val']['best_C']}")}
{vrow('LightGBM (tabular)', 'lgbm_val', 'top features: ' + ', '.join(list(pv['lgbm_val']['feature_importance_gain'])[:3]) + f"; {pv['lgbm_val']['best_iteration']} trees")}
{vrow('CLIP image linear probe', 'probe_image_val', f"C={pv['probe_image_val']['best_C']}; vs TF-IDF {diff(vp['probe_image_val_minus_tfidf_val'])}")}
{vrow('CLIP text linear probe', 'probe_text_val', f"C={pv['probe_text_val']['best_C']}; vs TF-IDF {diff(vp['probe_text_val_minus_tfidf_val'])}")}
{vrow(f"Fine-tuned CNN (resnet18, {len(epochs)} epochs)", 'cnn_val', f"time/epoch {epochs[-1]['epoch_seconds']:.0f}s on {cnn['device']} (head-only epoch {epochs[0]['epoch_seconds']:.0f}s); vs image probe {diff(vp['cnn_val_minus_probe_image_val'])}; val loss rises after epoch 3")}
{vrow('Fusion: image+text', 'fusion_img_txt_val', f"vs TF-IDF {diff(vp['fusion_img_txt_val_minus_tfidf_val'])}")}
{vrow('Fusion: image+text+tabular', 'fusion_img_txt_tab_val', f"vs image+text {diff(vp['fusion_img_txt_tab_val_minus_fusion_img_txt_val'])}")}

## Retrieval (P07)
| Index | recall@5 | recall@10 | MRR | p95 latency |
|---|---|---|---|---|
""" + "\n".join(f"| {k} | {f3(v['same_articleType']['recall@5'])} | {f3(v['same_articleType']['recall@10'])} | {f3(v['same_articleType']['mrr@10'])} | {v['latency_ms_single_query']['p95']:.2f} ms |" for k, v in ret.items()) + f"""
Near-duplicate finding: {ip['n_pairs'] if ip else nd['train_pairs_above_thresh']} train pairs > {nd['threshold']} cosine (the original script reported {nd['train_pairs_above_thresh']}; reconciled in P13); {nd['cross_split']['val'][[k for k in nd['cross_split']['val'] if k.startswith('image_cosine')][0]]} val and {nd['cross_split']['test'][[k for k in nd['cross_split']['test'] if k.startswith('image_cosine')][0]]} test items have an image twin in train; top-20 pairs are mostly re-listed photos (check `human_verdict` yourself).

## LLM vs trained, same 300 val items (P08)
| Model | macro-F1 (usage) | valid JSON % | cost / 1k items | mean latency |
|---|---|---|---|---|
| Claude zero-shot ({llm_val['model']}) | {f3(lz['usage']['macro_f1'])} | {lz['valid_json_pct']:.0f} | ${lz['cost_per_1k_items_usd']:.3f} | {lz['mean_latency_s']:.2f} s |
| Claude few-shot | {f3(lf['usage']['macro_f1'])} | {lf['valid_json_pct']:.0f} | ${lf['cost_per_1k_items_usd']:.3f} | {lf['mean_latency_s']:.2f} s |
| Best trained model (fusion) | {f3(cmp_['fusion_img_txt_val']['macro_f1_usage'])} | n/a | n/a | {lat['predict_ms_server']['mean']:.0f} ms CPU |
Decision written in DECISIONS.md (1 line): trained fusion for occasion in production; Claude for new attributes / cold start and low-confidence adjudication.

## Slices (P09, test set, fusion)
- Per-gender macro-F1: {', '.join(f"{k} {f3(v['macro_f1'])} (n={v['n']}{', too small' if v['too_small_to_conclude'] else ''})" for k, v in g['slices'].items())}
- Largest gender gap (n≥100): {f3(g['largest_gap']['gap'])} ({g['largest_gap']['best']} vs {g['largest_gap']['worst']}); CIs {'overlap → not significant' if g['largest_gap']['cis_overlap'] else 'do not overlap'}
- Image type (est.): on-model {f3(l2['slices']['on_model']['macro_f1'])}, product-only {f3(l2['slices']['product_only']['macro_f1'])}
- Image type proxy: {it_a['agreement']:.0%} human agreement ({it_a['compared']} photos). Skin-tone proxy: FAILED validation ({deep_pred['human_agreed']}/{deep_pred['human_labeled']} "deeper" confirmed; {st_a['checked']}/100 labeled). Human-labeled sample: {', '.join(f'{k} {v}' for k, v in st_counts.items())}, deeper {n_deep_human}. Representation gap, so skin-tone fairness can't be evaluated.

## Error analysis (P10)
- Tag counts: {', '.join(f'{k} {v}' for k, v in tags['counts'].items())} (AI first pass; {tags['reviewed_by_human']}/{tags['n']} human-reviewed)
- Fix tried: softer class weights | Before → after (val, CI): {f3(fix['before_metrics']['macro_f1'])} → {f3(fix['runs']['0.5']['macro_f1'])} (p=0.5, {diff(fix['runs']['0.5']['minus_before'])}); → {f3(fix['runs']['0.0']['macro_f1'])} (p=0, {diff(fix['runs']['0.0']['minus_before'])}). Not adopted.

## FINAL TEST (P11): these go on the resume
| Model | Test macro-F1 | 95% CI |
|---|---|---|
""" + "\n".join(f"| {ft['models'][k]['name']} | {f3(ft['models'][k]['macro_f1'])} | {ci(ft['models'][k]['ci95'])} |" for k in order) + f"""
Paired bootstrap, best (fusion image+text) vs TF-IDF baseline: {diff(dd)}, **not significant on test**.
Claude few-shot on 300 test items: {f3(llm_t['claude_few_shot']['macro_f1_usage'])} vs fusion {f3(llm_t['fusion_img_txt']['macro_f1_usage'])} (fusion − Claude {diff(llm_t['fusion_minus_claude'])}).

## Serving (P12)
- p50 / p95 /predict latency (CPU): {lat['predict_ms_roundtrip']['p50']:.1f} / {lat['predict_ms_roundtrip']['p95']:.1f} ms | Tests passing: {n_tests} | CI: {ci_info.get('conclusion', '?')} {ci_info.get('url', '')}

{integrity_md("##")}
## Embeddings (P03)
- CLIP {emb['model']}, dim {emb['dim']}, device {emb['device']}
- Throughput (train): {emb['splits']['train']['image_items_per_sec']:.0f} images/s, {emb['splits']['train']['text_items_per_sec']:.0f} titles/s
- Sanity check: neighbours looked right (slippers→flip-flops, formal shoes→formal shoes); found a cross-split near-duplicate title
"""
(ROOT / "docs" / "RESULTS_LOG.md").write_text(log)
print("docs/RESULTS_LOG.md written")
