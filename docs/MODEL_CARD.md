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

**Layer 3: apparent skin tone (proxy failed validation; not reported as a result).** YCrCb skin mask + Individual Typology Angle on on-model images (2169 images; 30 undetermined). Blind human check: 21 photos labeled, 2 "can't tell", agreement 84% on the rest, **but 0 of 3 proxy-"deeper" photos were deeper**: the mask treats brown/grey/dark clothing as skin. The proxy's per-bucket macro-F1 (lowest for "deeper") therefore measures clothing colour and the Ethnic-heavy class mix, not skin tone, and is withdrawn.

**Representation.** Human-labeled apparent skin tone: lighter 15, medium 4, unsure 2; deeper 0. The catalog under-represents people with deeper skin (likely < 16% of on-model photos, 95% upper bound from 19 labels), so performance on them is **unmeasured**. Recommended before any deployment that matters for people: (1) a larger representation audit (e.g., 200 random on-model photos, labeled by more than one person); (2) a face-region-only skin estimate, re-validated before use; (3) evaluation data deliberately collected to include deeper skin tones and a range of body sizes, with consent.

**Caveats, stated plainly**
- Layer 2 and 3 groups are model **estimates**, not labels. Apparent skin tone is computed from pixels and is affected by lighting, makeup, white balance and JPEG compression of 60×80 images. It says nothing about identity, race or ethnicity.
- **Validation status:** image type 100 of 100 checked by a human (94% agreement). Skin tone 21 of 100 checked: the proxy failed on its "deeper" bucket and is withdrawn.
- **Body type cannot be evaluated:** the data has no measurements or size labels. A proper evaluation would use consented, self-reported body measurements or size, collected with an opt-in study, with results reported per group and CIs, never inferred from images.
