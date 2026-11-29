# Model card: Catalog Lens occasion classifier

## Intended use
Suggest the occasion (`usage`) attribute for fashion catalog products from a product photo and title, to speed up and standardise catalog tagging, with a human reviewing low-confidence items. **Not** for decisions about people, and not validated on customer-uploaded photos.

## Model
Late-fusion MLP over frozen CLIP (ViT-B-32/laion2b_s34b_b79k) image and title embeddings; class-weighted cross-entropy; chosen on validation macro-F1.

## Data
43,459 Myntra catalog products (Kaggle via Hugging Face), 5 classes, imbalance 506:1, stratified 70/15/15 split. See README › Data.

## Metrics (held-out test, n=6,519)
- Macro-F1 **0.767** [0.731, 0.804]; accuracy 0.940.
- Per-class F1: Casual 0.961, Ethnic 0.962, Formal 0.852, Smart Casual 0.222, Sports 0.835.
- vs TF-IDF baseline: +0.020 [-0.017, +0.058] (not significant on test).
- CPU latency: p50 30.5 ms, p95 32.6 ms.

## Limitations
Catalog-style images only; subjective and noisy labels; Smart Casual has too few examples to be reliable; single dataset; no live-traffic evaluation.

## Fairness
Evaluated on the test set in three layers (`results/slices_fusion_img_txt_test.json`). Per-slice macro-F1 averages over classes present in the slice; slices with n < 100 are "too small to conclude".

**Layer 1: exact metadata slices.** Accuracy stays between 0.896 and 0.963 across gender segments with n ≥ 100. Largest macro-F1 gaps: gender 0.073 (Unisex vs Women, CIs overlap); category 0.343 (Personal Care vs Accessories); colour group 0.183 (blue_green vs brown_tan). These gaps are driven largely by different class mixes per slice (e.g., Personal Care is 100% Casual) and by single rare-class items; slice rankings changed between val and test, a sign of instability.

**Layer 2: image type (estimated).** CLIP zero-shot on-model vs product-only. On-model 0.804 [0.681, 0.890] (n=2169); product-only 0.709 [0.668, 0.751] (n=4350).

**Layer 3: apparent skin tone (estimated, research-only).** YCrCb skin mask + Individual Typology Angle, on-model images only (2169 images; 30 undetermined and excluded). deeper: 0.620 [0.527, 0.707], accuracy 0.927, n=218, lighter: 0.843 [0.666, 0.902], accuracy 0.951, n=1504, medium: 0.698 [0.641, 0.738], accuracy 0.952, n=417. The largest gap (0.223, lighter vs deeper) has overlapping CIs, and the "deeper" bucket's class mix differs strongly (far more Ethnic products), which confounds the comparison.

**Caveats, stated plainly**
- Layer 2 and 3 groups are model **estimates**, not labels. Apparent skin tone is computed from pixels and is affected by lighting, makeup, white balance and JPEG compression of 60×80 images. It says nothing about identity, race or ethnicity.
- **Validation status:** image type 0 of 100 checked by a human; skin tone 0 of 100 checked by a human (`results/image_type_check.csv`, `results/skin_tone_check.csv`; run `python -m catalog_lens.eval.check_agreement` after labeling). Until checked, describe these as *estimated apparent skin-tone slices (unvalidated)*.
- **Body type cannot be evaluated:** the data has no measurements or size labels. A proper evaluation would use consented, self-reported body measurements or size, collected with an opt-in study, with results reported per group and CIs, never inferred from images.
