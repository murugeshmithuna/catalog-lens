# Catalog Lens

[![ci](https://github.com/murugeshmithuna/catalog-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/murugeshmithuna/catalog-lens/actions/workflows/ci.yml)

Catalog Lens reads a fashion product's **photo and title** and predicts what the product is for (its occasion: Casual, Sports, Ethnic, Formal or Smart Casual). It also finds visually and semantically similar products, tests whether an LLM (Claude) can do the same job without training, checks whether accuracy holds across customer segments, and serves predictions and search behind a FastAPI service with tests and CI.

**Highlight: [Listing Integrity](#listing-integrity-is-the-photo-selling-the-wrong-product)** finds listings whose photo can't be the product described (one photo reused across different products, or a photo that contradicts its own colour, type or gender), with a [live report](https://murugeshmithuna.github.io/catalog-lens/report/).

Every number below is generated from `results/*.json` by `scripts/build_readme.py`.

## Listing Integrity: is the photo selling the wrong product?
Catalog checks usually confirm that fields are filled in, not that the photo agrees with them. This module looks for listings where **the photo may be selling the wrong product**: one photo reused across different products, or a photo that contradicts its own description.

Measured on 400 items, blind review by Claude vision models (they never saw which items were flagged); human review pending. Detector 1 precision 0.06 [0.01, 0.10]; detector 2 precision 0.19 [0.12, 0.28]. Estimated share of listings affected: train 1.0% [0.2%, 5.5%] (detector 1), test 1.4% [0.4%, 6.0%] (detector 2).

**What the review found.** Precision is low overall because most flags are colour-only pairs, and those are mostly legitimate shade variants (2 real errors in 71 decided). High-severity pairs (different kind of product) are where the signal is: 4 of 10 decided were real errors (40%), and 11 reviewed pairs were the same product filed under conflicting categories or genders, a separate catalog problem the precision number doesn't count. Thumbnails are 60×80 px, so colour calls are the least certain.

| Detector | Split | What it flags | Flagged (suspected) |
|---|---|---|---|
| 1. Reused photo | train | Near-identical photos (CLIP > 0.98, pHash split) whose listings differ in article type, subcategory, gender or colour | 184 pairs: high 14, medium 6, low (colour only) 164 |
| 2. Photo vs description | test | Stated colour / article type / gender outside CLIP's top-k with a margin above a threshold frozen on val | 130 listings (2.0%; val 2.0%) |

- 403 near-identical train photo pairs: 377 near-identical by perceptual hash (pHash distance ≤ 4; same photo, possibly re-encoded or resized), 26 similar-looking; 192 pairs differ in at least one product field.
- The earlier near-duplicate count (222) undercounted: it kept one nearest neighbour per item (275), and pixel-identical twins tied with the item itself (113 self-pairs dropped). See `docs/DECISIONS.md`.
- Known false-alarm patterns (detector 2): this taxonomy files many sandals under "Flats"; near-synonym colours; perfume "colour" means the bottle; CLIP often scored photos of adult women closest to the "girl" prompt (13 of 26 gender flags on val; an observed pattern, cause not tested). Colour-only reused photos are often legitimate shade variants in near-identical packaging.
- **Live report (test split):** https://murugeshmithuna.github.io/catalog-lens/report/. Galleries for local review: `results/flags_reused_photo_gallery.html`, `results/flags_contradiction_test_gallery.html`.
- No returns or revenue data: this measures **risk**, not cost.

```
catalog CSV + images
   └─ stage 0  usability classifier (local CLIP probe; Roboflow-trained ViT alternative): unusable / size-chart images skip the colour check
   └─ detector 1  same photo, different product   (CLIP cosine > 0.98, pHash split, field diff → severity)
   └─ detector 2  photo contradicts description    (CLIP prompts, top-k + margin, thresholds frozen on val)
   └─ ranked report (HTML / JSON) → blind review (Claude vision models; human review in progress) → precision with confidence intervals
```

**Stage 0 (usability filter).** A 5-class usability classifier (product only, on model, detail/text, multi/collage, unusable). The 602 sampled images were labelled by Claude vision models (human spot-check pending): product_only 344, on_model 251, multi_or_collage 7; no size charts, close-ups or broken images turned up, so in this catalog stage 0 mostly separates product-only from on-model photos. A logistic-regression probe on the CLIP image embeddings, 5-fold cross-validated over all 602 images: accuracy 0.988, macro-F1 0.80; multi/collage recall only 0.29 (7 examples). Measured against those AI labels (`results/usability_eval.json`). Stage 0 runs with this local model. **Trained in Roboflow too:** the same labelled set (folder format, same splits) trained a ViT-base classifier in Roboflow (one fast run), called through the Roboflow Inference SDK (`catalog_lens.integrity.usability`): 90/91 test images correct (accuracy 0.989, but macro-F1 only 0.66): like the local probe it can't learn multi/collage from 7 examples (missed the one test example, F1 0 on that class), so in practice both are 2-class product-only vs on-model models. The local probe stays the catalog-wide stage 0 because it reuses the CLIP embeddings already computed and costs nothing per image (`results/usability_eval_roboflow.json`).

Run it: `python scripts/integrity_report.py --split test` (or `--catalog my.csv`), or `POST /integrity` with a catalog CSV + images zip (≤200 rows).

## Problem
Retail catalogs need consistent attributes (occasion, article type, colour) to power filters, search and recommendations, and hand-tagging thousands of products is slow and inconsistent. Here the target is **`usage` (occasion)**: it is subjective, imbalanced (33,901 Casual vs 67 Smart Casual), and needs both image and text, which makes it a realistic attribute-tagging problem. The main metric is **macro-F1**, which weights every class equally; accuracy is misleading here because always answering "Casual" scores 0.780 accuracy.

## Data
- **Source:** [`ashraq/fashion-product-images-small`](https://huggingface.co/datasets/ashraq/fashion-product-images-small) on Hugging Face, a mirror of the Kaggle dataset [paramaggarwal/fashion-product-images-small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) (Myntra product listings). Images are 60×80 px.
- **License:** Listed on Kaggle under the **MIT license** by the uploader (Param Aggarwal), confirmed on the dataset page 2026-11-29. The Hugging Face mirror lists no license. The images originate from Myntra product listings, so image rights may rest with Myntra or the brands. This repo does not redistribute the dataset; the error-analysis figures in `results/` show small thumbnails of about 100 products.
- **Cleaning** (`results/cleaning_log.json`): 44,072 rows → −0 missing target/title → −557 exact duplicates (same title and same pixels) → −56 rows in classes with fewer than 50 examples (Party 29, Travel 26, Home 1) → **43,459 products, 5 classes**, imbalance ratio 506:1.
- **Splits:** stratified train/val/test = 30,421 / 6,519 / 6,519 (seed 42). Hyperparameters and model choice used val only; **test was scored once**, at the end.

## Approach
| Component | What it is |
|---|---|
| Majority | Always predicts the most frequent class |
| TF-IDF + LogReg | Word 1–2-gram TF-IDF on titles, class-balanced logistic regression (C tuned on val) |
| LightGBM | Gradient-boosted trees on gender, category, sub-category, article type, colour, season (no title) |
| CLIP probes | Frozen open_clip ViT-B-32/laion2b_s34b_b79k embeddings (512-d), logistic regression on image or title vectors |
| Fine-tuned CNN | ImageNet ResNet-18; 1 epoch head-only, then all layers; class-weighted loss, AdamW, cosine LR |
| Fusion MLP | Late fusion: concatenated CLIP image + text vectors → 1 hidden layer (512, ReLU, dropout 0.2) |
| Retrieval | Exact inner-product search (FAISS `IndexFlatIP`) over train image, text and combined vectors |
| LLM extraction | Claude (`claude-haiku-5-5`), JSON-schema structured output with enum label sets, zero- and few-shot |
| Evaluation | Bootstrap 95% CIs (1,000 resamples), paired bootstrap for model comparisons, 3-layer slice report, error sheet |
| Serving | FastAPI `/predict`, `/similar`, `/health`; CLIP + fusion MLP; startup warm-up |

## Results

### Held-out test set (6,519 products, scored once)
| Model | Test macro-F1 | 95% CI | Accuracy | Macro-F1, twin-free subset |
|---|---|---|---|---|
| Majority class | **0.175** | [0.174, 0.177] | 0.780 | 0.175 |
| LightGBM (tabular attributes) | **0.574** | [0.563, 0.586] | 0.739 | 0.574 |
| Fine-tuned ResNet-18 (image) | **0.564** | [0.551, 0.579] | 0.761 | 0.564 |
| CLIP image linear probe | **0.628** | [0.610, 0.650] | 0.844 | 0.628 |
| CLIP text linear probe | **0.713** | [0.689, 0.739] | 0.902 | 0.713 |
| TF-IDF + LogReg (title) | **0.747** | [0.715, 0.777] | 0.920 | 0.747 |
| Fusion MLP: CLIP image + text + tabular | **0.747** | [0.718, 0.776] | 0.926 | 0.747 |
| Fusion MLP: CLIP image + text | **0.767** | [0.731, 0.804] | 0.940 | 0.766 |

- **Best model: image + text fusion**, macro-F1 **0.767** [0.731, 0.804], accuracy 0.940.
- **Versus the TF-IDF baseline:** paired difference +0.020 [-0.017, +0.058]. Zero is inside the interval, so on test **the lead over TF-IDF is not statistically clear** (on val it was +0.043 [+0.010, +0.077]). Titles in this catalog often name the occasion ("Formal Shoes", "Kurta"), which makes TF-IDF a very strong baseline.
- **Leakage check:** 111 test items (1.7%) have a near-identical image (cosine > 0.98) in train. Removing them moves macro-F1 by at most 0.0007 for any model (last column).
- **Fine-tuned CNN vs frozen CLIP:** the CNN (0.564) loses to a linear probe on frozen CLIP image vectors (0.628). With 60×80 images, CLIP's 2-billion-pair pretraining beats 5 epochs of ImageNet fine-tuning. Val loss bottomed at epoch 3 (0.494) and rose to 0.555 by epoch 5: overfitting ([curves](results/cnn_curves.png)).

### Which modality helps? (fusion ablation, val)
| Input | Dim | Val macro-F1 | 95% CI |
|---|---|---|---|
| Image only | 512 | 0.654 | [0.634, 0.673] |
| Text only | 512 | 0.705 | [0.687, 0.722] |
| Image + text | 1024 | 0.769 | [0.725, 0.812] |
| Image + text + tabular | 1085 | 0.760 | [0.723, 0.802] |

Image and text are complementary: together they beat either alone. Adding gender/category/colour one-hots does not help, because the title and image already carry them.

### Similar-product retrieval (val queries against the train index)
"Relevant" means the same article type (strict: also the same colour). recall@k = share of queries with at least one relevant item in the top k.

| Index | recall@5 | recall@10 | MRR@10 | strict recall@10 | p95 query latency |
|---|---|---|---|---|---|
| Image | 0.965 | 0.981 | 0.917 | 0.824 | 1.45 ms |
| Text | 0.976 | 0.986 | 0.943 | 0.901 | 1.48 ms |
| Combined | 0.982 | 0.992 | 0.954 | 0.927 | 1.66 ms |

Near-duplicates: 403 train pairs with image cosine > 0.98 (corrected from an earlier 222; see Listing Integrity). The 20 closest pairs (in `results/near_duplicates.csv`, with an empty `human_verdict` column) are mostly the same photo listed under a different title, gender or colour name.

### Claude vs trained models (same items)
| Model | Usage macro-F1 (val, 300) | Valid JSON | Cost / 1,000 items | Mean latency |
|---|---|---|---|---|
| Claude zero-shot | 0.663 | 100% | $0.23 | 1.24 s |
| Claude few-shot (5 examples) | 0.717 | 100% | $0.26 | 1.38 s |
| Fusion MLP (trained) | 0.814 | n/a | ~$0 | 29 ms (CPU) |

- Zero-shot Claude also extracts **articleType at 0.910 macro-F1** and **baseColour at 0.769** with no training data.
- Fusion beats few-shot Claude by +0.097 [+0.022, +0.169] on val and +0.130 [+0.012, +0.237] on 300 test items.
- **Decision:** trained fusion model for occasion in production; Claude to bootstrap new attributes (no labels yet) and to adjudicate low-confidence items. See `docs/DECISIONS.md`.

### Slices (fusion model, test)
Per-slice macro-F1 averages over the classes present in that slice; slices with fewer than 100 items are flagged.

**Gender (exact metadata)**
| Segment | n | Macro-F1 [95% CI] | Accuracy | |
|---|---|---|---|---|
| Boys | 89 | 0.663 [0.326, 0.667] | 0.978 | too small to conclude |
| Girls | 63 | 1.000 [0.500, 1.000] | 1.000 | too small to conclude |
| Men | 3287 | 0.760 [0.720, 0.796] | 0.923 | |
| Unisex | 326 | 0.806 [0.743, 0.865] | 0.896 | |
| Women | 2754 | 0.732 [0.632, 0.811] | 0.963 | |

**Image type (CLIP zero-shot estimate, human-validated: 94% agreement on 100 photos; in 6 photos a person was visible but CLIP said product-only)**: on-model 0.804 [0.681, 0.890] (n=2169), product-only 0.709 [0.668, 0.751] (n=4350).

**Apparent skin tone: the pixel proxy FAILED human validation, so no skin-tone performance result is reported.** In a blind human check of 21 on-model photos (2 "can't tell"), the proxy matched the human on every "lighter" and "medium" photo, but **0 of the 3 photos it called "deeper" were deeper** (the human saw lighter skin). Its skin mask counts brown, grey and dark *clothing* as skin, so its "deeper" bucket is really a dark-clothing bucket. The per-bucket numbers stay in `results/slices_fusion_img_txt_test.json` for transparency and must not be read as skin-tone performance.

**Representation: the bigger problem.** Across the human-labeled photos: lighter 15, medium 4, unsure 2, and **0 with deeper skin**. With 0 of 19, the share of deeper-skin-tone models in this catalog is likely under 16% (rule of three, 95%) and may be far lower; a larger audit would pin it down. Either way, this catalog cannot support a skin-tone fairness evaluation, and a model trained on it has seen little imagery of people with deeper skin, so its performance there is unknown, not "fine". The models shown also look uniformly slim and standard-size (a visual impression; the data has no size or body measurements), so body-type fairness cannot be evaluated either. This mirrors a known imbalance in fashion photography: the industry has mostly photographed one narrow standard, so a dataset *balanced* across skin tones and body types largely doesn't exist and isn't realistic to train on. Measuring the gap is a smaller problem than closing it: a fairness *evaluation* needs only a few hundred labeled images per group (enough for a confidence interval), small enough to collect deliberately. Plan: [`docs/NEXT_inclusive_eval_set.md`](docs/NEXT_inclusive_eval_set.md).

Category and colour slices: `results/slices_fusion_img_txt_test.json` and the charts in `results/`.

### Error analysis
100 misclassified val items (50 most confident + 50 random) tagged by cause: ambiguous_classes 61, label_noise 23, model_error 15, image_unclear 1. By those tags, 61% look ambiguous (a polo or sneaker is Casual *and* Sports) and 23% look like label noise (neckties and "Formal Shoes" labeled Casual); both shares are AI tags, not verified counts. One fix was tried (softer class weights): -0.015 [-0.066, +0.037] and +0.003 [-0.051, +0.064] macro-F1, so **no significant effect** and it was not adopted. Full write-up: [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md). _Tags are an AI-assisted first pass; human review status: 30 of 100 rows reviewed (AI–human tag agreement 87% on reviewed rows)._

### Serving
| Endpoint | p50 | p95 | Setup |
|---|---|---|---|
| `POST /predict` | 30.5 ms | 32.6 ms | 200 requests, CPU, Darwin arm64, in-process client |
| `POST /similar` (k=10) | 31.5 ms | 33.1 ms | same |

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
- **Noisy, subjective labels.** AI cause tags (human-checked on 30 of 100, 87% agreement) put 61% of analysed errors as defensible either way and 23% as mislabeled.
- **Smart Casual has 67 examples (0.22 test F1)** and dominates macro-F1 variance. Party, Travel and Home were dropped.
- **No skin-tone or body-type labels, and too little diversity to estimate them.** Image type is human-validated (94%). The apparent-skin-tone proxy failed validation (0/3 "deeper" confirmed), and the human-labeled sample had 0 deeper-skin-tone models. Skin-tone and body-type fairness cannot be evaluated with this dataset; a small, deliberately collected evaluation set could (see `docs/NEXT_inclusive_eval_set.md`).
- **One dataset, no live traffic.** Near-duplicate listings exist across splits (measured above; negligible effect).
- **Retrieval relevance is a proxy** (same article type), not human relevance judgments.

## AI usage
Built with Claude Code. What was asked, accepted and rejected (and why) is logged in [`docs/AI_USAGE.md`](docs/AI_USAGE.md); design trade-offs are in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Acknowledgments
Param Aggarwal (Kaggle dataset), ashraq (Hugging Face mirror), OpenCLIP and LAION, PyTorch, scikit-learn, LightGBM, FAISS, FastAPI.

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is not included and keeps its own terms (see Data above).
