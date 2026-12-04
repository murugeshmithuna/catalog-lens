# Decisions

## Data and splits
- **Images stored at native 60×80, not pre-resized to 128.** The source images are 60×80; upscaling on disk adds no information and loses the original. Models resize to `image_size` at load time.
- **Dedup key = title + pixel hash.** 557 rows were exact duplicates. Leaving them in could put the same product in both train and test and inflate scores.
- **Kept Smart Casual (67 rows) at min_class_count=50.** Only 10 test examples, so its per-class F1 will be noisy, and since macro-F1 weights it equally with Casual, it will swing the headline metric. Dropping Party/Travel/Home (<50) means the model can never predict them: a coverage trade-off for evaluation reliability.
- **Target `usage` is 78% Casual.** Accuracy is misleading here (majority gets ~78%); macro-F1 is the main metric.

## Baselines
- **Macro-F1 is the headline metric.** Majority gets 0.780 accuracy but 0.175 macro-F1.
- **Balanced class weights everywhere** (LogReg `class_weight`, LightGBM sample weights) so baselines are compared on equal footing. LightGBM's accuracy (0.748) drops below majority as a result; that's the expected cost of rare-class recall.
- **LightGBM uses only 6 coarse attributes, never title or target.** It loses to TF-IDF (0.579 vs 0.726) because "Black Men Shoes" doesn't separate Formal from Casual; titles often contain the answer ("Formal", "Kurta").
- **Unseen categories at val time map to NaN**, which LightGBM handles natively.
- **macOS needs `brew install libomp`** for LightGBM (OpenMP isn't shipped with macOS).

## Embeddings
- **open_clip ViT-B-32 / laion2b_s34b_b79k, frozen, L2-normalised, 512-d**, cached as `.npy` with an aligned ids file. Bigger CLIP (ViT-L-14) is ~4× slower and the images are only 60×80.
- **Near-duplicates cross splits.** The sanity check found an identical title ("Provogue Men Black Formal Shoes") in val and train. Dedup only removed exact title+pixel matches. To be quantified in retrieval (P07) and listed as a limitation.

## Models
- **Linear probes on frozen CLIP lose to TF-IDF on titles.** Image probe 0.641 vs TF-IDF 0.726 (paired diff −0.085, 95% CI [−0.120, −0.051]: worse). Text probe 0.709 (diff −0.017, CI [−0.046, +0.011]: not distinguishable). Product titles in this catalog often name the usage directly ("Formal", "Kurta", "Running"), which sparse TF-IDF picks up exactly while CLIP's general-purpose text vector blurs it.
- **Best C for both probes is the grid edge (C=100).** Gain from 10→100 is +0.001 (image) and +0.021 (text). Weak regularisation helps; a wider grid may add a little on text.
- **Paired bootstrap, not overlapping CIs, decides "A beats B".** Both models are scored on the same resampled rows, which cancels the shared item difficulty and gives a tighter interval on the difference.

- **Fine-tuned ResNet-18 (0.572) loses to the frozen CLIP image probe (0.641)**: paired diff −0.069, 95% CI [−0.090, −0.050]. Images are 60×80 and upsampled to 128; ImageNet features plus 5 epochs on 30k images can't match CLIP's 2B image–text pretraining. Val loss bottoms at epoch 3 (0.494) and rises to 0.555 by epoch 5 while train loss keeps falling: overfitting in the loss, although macro-F1 still creeps up because class-weighted argmax decisions keep improving on rare classes. Checkpoint chosen by val macro-F1 (epoch 5).
- **Freeze-then-unfreeze**: epoch 1 trains only the new head (lr 1e-3) so random head gradients don't wreck pretrained features; epochs 2–5 unfreeze everything at lr 1e-4 with cosine decay.
- **Late-fusion MLP on CLIP image+text is the best model on val (0.769)**: beats TF-IDF by +0.043 [+0.010, +0.077] and the text probe by +0.060 [+0.015, +0.109]. Image-only 0.654, text-only 0.705: the two modalities carry complementary signal (titles name the occasion; images show silhouette/fabric).
- **Tabular one-hots don't help fusion** (0.760; diff vs img+txt −0.009 [−0.048, +0.036]). Gender/category are already readable from the title and image.

## Retrieval
- **Exact search (IndexFlatIP) over 30k items** — 1.5 ms p95 per query on CPU; approximate indexes (IVF/HNSW) only pay off at millions of items.
- **recall@k is defined as hit rate** (≥1 relevant in top k), since each query has hundreds of relevant items. Combined image+text index is best: R@10 0.992 (same articleType), 0.927 (same articleType + colour).
- **macOS: faiss-cpu and torch both bundle libomp; loading both in one process aborts (OMP Error #15).** The retrieval script imports a torch-free embedding store; the API uses a NumPy brute-force backend that returns identical results (tested). Rejected `KMP_DUPLICATE_LIB_OK=TRUE` because OpenMP documents it as unsafe and able to produce silently wrong results.
- **Near-duplicates:** 222 train pairs with image cosine > 0.98; 111 val and 111 test items (1.7%) have a pixel-identical twin in train (twin shares the usage label 99–100% of the time). 37% of val titles appear verbatim in train (titles are templated). Reported as a limitation; final test also reports a twin-free subset.

## LLM extraction
- **Model `claude-haiku-5-5`, effort `low`, JSON-schema structured output with enum label sets** (kit asked for a small/fast model; set in config). Every response was valid and inside the label set (100%).
- **No `temperature=0`**: the current Messages API rejects sampling parameters on every model. Determinism comes from the enum schema + low effort instead.
- **Use the LLM when** labels are scarce, the attribute is new (cold start), or the taxonomy changes weekly: zero labels gets 0.663 usage macro-F1 and 0.91 articleType macro-F1 on day one. **Don't use it when** volume is high and a trained model exists: fusion beats few-shot Claude by +0.097 [+0.022, +0.169] on the same 300 items, at ~1.3 s/item vs milliseconds, and $0.26 per 1,000 items vs ~free. **Decision: trained fusion model for usage in production; Claude for bootstrapping new attributes and for adjudicating low-confidence items.**
- **Rate-limit (429) errors are not cached** and the client retries 6×. The first run cached 8 transient 429s as failures, wrongly showing 97.3% valid JSON.
- **Sample:** 300 val items, proportional stratified with a floor of 10 per class, so Smart Casual (10 in val) is measurable.

## Fairness slices
- **Per-slice macro-F1 averages over classes present in that slice.** Averaging over all 5 global classes scored absent classes as 0 and invented gaps (first run: Men vs Unisex "gap" 0.44). Found by reading the numbers, fixed, tested.
- **Slices with n < 100 are flagged "too small to conclude"** and excluded from gap claims.
- **Accuracy is reported next to macro-F1** because per-slice macro-F1 swings on 1–8 rare-class items (e.g., Smart Casual).
- **Image type (on-model vs product-only) is a CLIP zero-shot estimate; skin tone is an ITA pixel proxy.** Both were checked by a human, **blind** (the labeling page hides the model's estimate so the human isn't anchored on it).
- **Image-type proxy passed:** 94% agreement on 100 photos; all 6 misses were photos with a person visible that CLIP called product-only.
- **Skin-tone proxy failed and its slice result is withdrawn.** 0 of 3 proxy-"deeper" photos the human could judge were deeper. Inspecting the masks showed the YCrCb rule counts brown/grey/dark clothing as skin, so "deeper" = dark clothing. The earlier "deeper bucket has the lowest F1 (0.620)" was a clothing-colour and class-mix effect. Kept in the JSON for transparency; not reported as a result.
- **Representation is the real fairness finding.** The human-labeled sample had 0 people with deeper skin out of 19 judged (≈ <16% upper bound, rule of three). The dataset can't support skin-tone or body-type fairness evaluation, and performance on those groups is unmeasured. Stated in the README and model card as a data limitation, with a concrete audit/collection plan, rather than covered up with a proxy.


## Error analysis
- **One fix, chosen from the most common tag:** softer class weights (1/freq^0.5 and unweighted). Neither changed val macro-F1 significantly, so the fully balanced model was kept (decision rule set before running: adopt only if the paired CI excludes 0).

## Final test (run once)
- **Fusion image+text is the best model on test too (0.767), but its lead over TF-IDF is not significant on test**: +0.020 [−0.017, +0.058], versus +0.043 [+0.010, +0.077] on val. Reported as-is; the val→test shrink is what a winner's-curse effect looks like after picking the best of 8 models on val.
- **LightGBM runs in a subprocess during the final test**: LightGBM (Homebrew libomp) and PyTorch (bundled libomp) crash (exit 139) or hang in one process on macOS. Same root cause as faiss+torch.
- **Twin-free subset reported** for every model; max change 0.0007 macro-F1, so cross-split near-duplicates don't inflate results.

## Serving
- **Engine object behind the API** (embed image, embed text, classifier, indexes), so tests use a tiny fixture engine and CI never downloads the 600 MB CLIP weights.
- **Validation returns 422 with a plain message** for wrong file type, >5 MB, undecodable image, missing or >300-char title, bad k.
- **Startup warm-up**: the first real request took 1.4 s (first CLIP forward pass); a dummy prediction at startup moves that cost out of the request path. Steady state on CPU: p50 30.5 ms, p95 32.6 ms.
- **Metric-regression test uses the real model**: the shipped fusion weights (2 MB) + 50 stratified VAL items' cached embeddings are committed; CI fails if macro-F1 drops below the stored value or >2% of predictions change.
- **CI installs CPU-only torch** from the PyTorch CPU index (the default Linux wheel pulls ~2 GB of CUDA), and runs `pytest -m "not slow"`.

## Listing Integrity (Phase 2: P13–P17)

### Duplicate count reconciliation
- **True count: 403 train pairs with CLIP image cosine > 0.98** (all i<j pairs; `results/integrity_pairs_summary.json`). The 222 in `results/near_duplicates_summary.json` (left unchanged) comes from `retrieval.index.near_duplicates`, and two effects explain the whole gap:
  1. **One neighbour per item.** It searched k=2, assumed neighbour 0 was the item itself, kept only neighbour 1, then kept the pair only if `id_a < id_b`. Groups of 3+ near-identical photos (k items → k(k−1)/2 pairs; 121 items have more than one twin) collapse, and non-mutual pairs can drop: **403 → 275**.
  2. **Ties at cosine 1.0.** For pixel-identical photos the twin ties the item itself, and FAISS returned the twin as neighbour 0 for 113 items, making neighbour 1 the item itself; that self-pair fails `id_a < id_b`: **275 → 222**. Reproduced exactly by re-running the original FAISS path.
- Threshold, normalisation (embeddings are already unit-norm), split and self-pair handling are otherwise identical. The cross-split counts (111 val / 111 test items with a train twin) used k=1 against a train-only index, so they're unaffected.
- **Why it matters:** the earlier leakage check still holds (the twin-free test subset changed results by ≤0.0007), but any count of reused photos must start from 403.

### Identical vs similar photos
- **Perceptual hash (pHash, 64-bit) Hamming distance ≤ 4 = "identical_photo"**; CLIP > 0.98 but pHash > 4 = "similar_photo". CLIP embeds *meaning*, so two lipsticks in the same packaging score ~0.99 even when the shade differs; pHash compares low-frequency pixel structure, so it separates "the same file re-used" from "a similar-looking photo". Result: 377 identical, 26 similar.

### Detector 1: reused photo (severity rules)
- Flag when a pair (either bucket) differs in a product-defining field: article type, subcategory, gender, colour. **High** = article type or subcategory differs (different kind of product); **medium** = gender; **low** = colour only, because shade variants in near-identical packaging (lipsticks, nail polish) are often legitimate. 184 flagged: 14 high, 6 medium, 164 low.
- **Observed while building:** several "high" pairs are the *same product filed under two categories* (Idee sunglasses, Park Avenue tie). That's a taxonomy inconsistency, not a wrong photo, so the review page has a separate "same product, conflicting labels" verdict that is excluded from precision.

### Detector 2: photo contradicts its description
- CLIP zero-shot with the cached image embeddings. Prompts: `a photo of a {colour} {articleType}` over the 33 colours seen ≥50 times in train (Multi excluded); `a photo of a {articleType}` over types seen ≥20 times within the product's masterCategory; `a photo of {a man|a woman|a boy|a girl} wearing a {articleType}` only for photos the validated image-type proxy calls on-model, and never for Unisex.
- **Near-synonym colour families count as a match** (Navy Blue/Blue/Teal, Grey/Grey Melange/Charcoal/Steel/Silver, etc.): a 60×80 photo can't separate them, and flagging them would only produce noise.
- **Rule:** stated value outside top-k (colour 3, type 3, gender 1) AND margin (top score − stated score, CLIP logit units) above a per-field threshold. **Thresholds chosen on VAL** so ~2% of val products are flagged in total (same flag rate among each field's out-of-top-k candidates, bisected so the union hits 2%), then **frozen** in `results/contradiction_thresholds.json` before TEST was touched. Val 2.01% → test 1.99%, so the rule transfers.
- **Why not "stated colour isn't CLIP's top pick":** CLIP is uncertain on small images, light colours on white backgrounds, multi-colour items and unusual names ("Mushroom Brown"); a top-1 miss happens constantly on correct listings. Top-k plus a margin flags only confident disagreements.
- **False-alarm patterns seen on val (documented before review):** (1) this taxonomy files many sandals under "Flats", and CLIP correctly sees sandals; (2) light shades read as their neighbours (a red check shirt as pink); (3) for perfume and cosmetics, "colour" often describes the bottle or the shade name, not what's visible; (4) adult women are read as "girls" by CLIP (13 of 26 gender flags on val), a CLIP bias worth noting in its own right; (5) mufflers vs scarves/stoles are near-synonyms.
- **Real-looking catches on val:** "Puma Men Attack Black T-shirt" shows pink briefs; "Nike Men Printed Black Tshirts" shows a woman in a purple salwar suit; "Pacific Gold Men Brown Leather…" shows a woman in a kurta. Still *suspected* until the blind review.

### Blind review design (P16)
- 400 rows: per detector, 100 flagged + 100 random non-flagged from the same split, shuffled (seed 42). The sheet never shows the detector or whether a row was flagged (`results/review_key.csv` holds that).
- Detector 1's random rows are also **pairs** (a random non-flagged listing + its nearest train neighbour), so pair-vs-single doesn't reveal the flag.
- Detector 1 is **stratified**: all 14 high and 6 medium flags plus 80 of 164 low. Overall precision is therefore the stratum-size-weighted mean (normal-approximation CI), with per-severity Wilson CIs alongside.
- Affected estimate = N_flagged × precision + N_non-flagged × miss rate, with the interval from the same formula at the CI bounds. Detector 1 counts flagged *pairs* (each real-error pair has at least one wrong listing), so it's a lower-bound-style estimate.
- `scripts/score_review.py` exits without computing anything while any row lacks a verdict.

### Roboflow sample (P17 step 1)
- 602 train images: 100 from P14 flagged pairs, 100 the frozen P15 rule would flag on train (applied for sampling only), 100 with the most ambiguous CLIP image-type score (p_on_model ≈ 0.5: collages, close-ups, odd shots), and the rest stratified by masterCategory × image type with a floor of 10 per stratum.
- **Deviation from the kit:** it asked for "lowest-confidence images from the image model", but every image model was fit on train, so train confidences are optimistic. Image-type ambiguity is the stand-in.

### Stage 0 and the integrity report (P17 code, P18)
- **Roboflow runs in its own venv.** `inference-sdk` 1.9.0 requires numpy < 2.3; the project pins numpy 2.4.6. Rather than downgrade the whole stack, `catalog_lens.integrity.usability` runs from `.venv-roboflow` (`requirements-roboflow.txt`) and writes `results/usability_{split}.csv`; everything else only reads that CSV. Same isolation idea as the faiss/torch and LightGBM/torch subprocess fixes.
- **API key:** read from `.env` (`ROBOFLOW_API_KEY`, `ROBOFLOW_MODEL_ID`), sent as a header (not a URL query parameter, so it can't land in logs), never printed; a test checks that config errors don't echo the key.
- **Stage-0 routing fails open:** if a prediction errors or is missing, the image counts as usable and still gets every check. A broken classifier should cost some false alarms, not hide real errors.
- **The P15 flag files and the review sheet stay pre-stage-0.** Re-running detector 2 with stage 0 would change the flagged set after the blind review sheet was drawn from it. Stage 0 is applied in the report instead, and once both exist, the review verdicts show whether stage 0 removes false alarms or real errors.
- **One pipeline, two front ends:** `integrity.pipeline.run_integrity` is used by `scripts/integrity_report.py` and `POST /integrity`. Parity check: on the test split it flags exactly the same 130 listings as P15.
- **POST /integrity limits:** ≤200 rows, CSV ≤1 MB, zip ≤25 MB and ≤100 MB unzipped (zip-bomb guard), ≤5 MB per image; images are matched by file name and read in memory, never extracted to disk (no path traversal). Frozen thresholds and the colour vocabulary are loaded from committed `results/*.json`, so the API never needs the training data.
- **Published report:** `docs/report/` on GitHub Pages (`.nojekyll`, so files are served as-is). It embeds about 140 dataset thumbnails (MIT-licensed dataset, credited in the footer). The box at the top says "not yet measured" until `results/integrity_scores.json` exists.

## AI-assisted blind review and labelling (2026-11-30)
- **Method:** the 400-row blind review and the 602-image labelling were done with Claude vision. Provenance is recorded in the data: `results/integrity_scores.json` has `"reviewer": "ai:claude-vision"`, and `results/usability_labels.csv` has `labeler = ai:claude-vision`.
- **Blinding kept:** each review subagent saw only its 50-row slice of `review_sheet.csv` and the images, and was told not to open `results/`. It never saw `review_key.csv`. Raw AI verdicts are in `results/review_labels_ai.csv`.
- **Hand re-review path:** `artifacts/integrity_review.html` still starts empty. After a hand review, `python scripts/score_review.py ~/Downloads/review_labels.csv` (default `--reviewer human`) overwrites the AI scores, and AI–human agreement can be computed against `review_labels_ai.csv`.
- **What it found:** overall precision is low (detector 1 6% weighted, detector 2 19%) because colour-only reused-photo pairs are mostly legitimate shade variants. High-severity pairs hold the signal (4 of 10 decided were real errors), and 11 pairs were the same product filed under conflicting labels. The thumbnails are 60×80 px, which limits colour judgments; reviewers marked 29 rows unsure.
- **Stage 0 without Roboflow (for now):** the Roboflow model isn't trained yet. The labelled set is exported in Roboflow folder format (`data/roboflow_labeled/`), and a local stand-in (`integrity.usability_local`: logistic regression on the existing CLIP image embeddings) writes the same `usability_{split}.csv` files, so the report and API run stage 0 now.
- **Reported number = 5-fold CV, not the test split:** the 91-image test split scored 100%, but it held one multi/collage image, and validation macro-F1 was 0.66. 5-fold CV over all 602 gives accuracy 0.988 and macro-F1 0.80, with multi/collage recall 0.29 on 7 examples. That is the honest figure.
- **Finding:** the sample had no size charts, close-ups or broken images, so in this catalog stage 0 skips the colour check for 0 test images. It is a safeguard for messier catalogs, and it didn't fix anything here.

## Roboflow training (2026-12-01)
- **What ran:** `scripts/roboflow_train.py` created the single-label classification project `catalog-usability`, uploaded `data/roboflow_labeled/` with its train/valid/test folders, generated version 1 (224×224, no augmentation), and started **one fast training run** (ViT-base-patch16-224-in21k). Roboflow kept 598 of 602 images, probably dropping pixel-identical duplicates.
- **Credits were used sparingly:** one version and one training run. Evaluation called the serverless model on the **91 test images only**. The catalog-wide stage 0 (about 13k val+test images) stays on the local CLIP probe, which costs nothing per image and gives the same accuracy on the classes that exist.
- **SDK quirks found:** the project type must be `single-label-classification`, not `classification`. `Version.train()` in roboflow 1.7.4 crashes when `model_type` is None, so the script uses `create_training(speed="fast")`. Training needs a folder export of the version first; the script triggers one, which is free.
- **Result:** 90/91 correct (accuracy 0.989). It missed the single multi/collage test image, which the local probe got right; with 7 examples neither model can learn that class. Labels are Claude-vision labels, so these are agreement figures (`results/usability_eval_roboflow.json`).
- **Key handling:** the key lives only in `.env` and is read with python-dotenv. Error output was filtered so no URL containing the key was printed.

## Wording fixes and human-check tooling (2026-12-04)

- **"pixel-identical" → "near-identical by perceptual hash (pHash ≤ 4)".** pHash distance ≤ 4 means the same photo, possibly re-encoded or resized; it doesn't prove identical pixels.
- **Error-analysis shares (61% ambiguous / 23% label noise) are now stated as AI tags**, with the human check (30 of 100, 87% agreement) beside them, not as facts.
- **Pipeline diagram** says the review was by Claude vision models, with human review in progress, not "blind human review".
- **CLIP "girls" pattern** is now an observed pattern (13 of 26 val gender flags), not a claimed bias: the cause wasn't tested.
- **Roboflow macro-F1 (0.66) is now reported next to accuracy (0.989).** The gap comes from one multi/collage test image scored 0, so in practice the model is 2-class.
- **`n_errors` → `n_api_errors`** in the Roboflow eval: it counts failed API calls, and sitting next to one misclassification it read as a contradiction.
- **Partial human review is safe.** `scripts/compare_review.py` compares any number of human verdicts with the Claude verdicts (agreement, kappa, precision on the same items) without touching the AI sheet. `score_review.py` now refuses a file with blanks *before* writing, where it used to overwrite the sheet first. The review page order is a random shuffle, so reviewing items 1..N in order is a random subset.
- **Usability agreement check.** `scripts/make_usability_label_page.py` builds a blind 100-image page: all 7 AI multi/collage images plus 93 random, so the rare class gets checked. `compare_usability_labels.py` reports agreement and kappa. Steps: `docs/HUMAN_CHECKS.md`.
