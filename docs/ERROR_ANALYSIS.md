# Error analysis

> **Tags are an AI-assisted first pass; human review status: 30 of 100 rows reviewed** (rows 1–30, the most-confident errors). The reviewer changed 4 of 30 AI tags (agreement 87%): rows 7, 11 and 14 from ambiguous_classes to label_noise, and row 8 from ambiguous_classes to model_error.
> Source: `results/error_sheet.csv` (tags, notes), `results/error_grid_{1..4}.png` (images), `results/error_tags.json`.

## Method
- Model: image+text fusion MLP (`fusion_img_txt`), validation set. It got **362 of 6,519** val items wrong.
- Sample: the **50 most confident wrong** predictions plus **50 random wrong** ones (seed 42).
- Each row was tagged after looking at the image and the title, using exactly one of: `label_noise`, `ambiguous_classes`, `title_misleading`, `image_unclear`, `model_error`. When unsure, the tag is `ambiguous_classes` and the note says why.

## Top confusions (all 362 errors, true → predicted)
| True → predicted | Count |
|---|---|
| Casual → Sports | 156 |
| Casual → Formal | 90 |
| Sports → Casual | 53 |
| Formal → Casual | 17 |
| Casual → Ethnic | 15 |

## Tag counts (100 rows)
| Tag | Most confident 50 | Random 50 | Total |
|---|---|---|---|
| ambiguous_classes | 27 | 34 | **61** |
| label_noise | 16 | 7 | **23** |
| model_error | 6 | 9 | **15** |
| image_unclear | 1 | 0 | **1** |
| title_misleading | 0 | 0 | **0** |

**Reading it:** about 60% of the errors are items where both labels are defensible: polos, sneakers, track pants, dress shirts, ties, wallets. The usage label is a subjective merchandising call. About a quarter are the *label* being wrong, and confident errors are far more often label noise (16 of 50) than random errors are (7 of 50): when the model is very sure and "wrong", check the label first. Most `model_error` rows share one pattern, **brand bias**: Nike/Puma/Reebok products predicted as Sports even when the title literally says "Casual" (rows 43, 62).

## Three concrete examples
1. **id 13891, "Nike Men Team India Blue Jersey"**: labeled Casual, predicted Sports (0.99994). A national cricket team jersey; the label is wrong (`label_noise`).
2. **id 14011, "Nike Men Printed Black Tshirts"**: the attached image is a woman in a purple salwar suit. A catalog data error: the image doesn't belong to this product (`image_unclear`).
3. **id 10711, "Nike Women White Casual T-shirt"**: labeled Casual, predicted Sports (0.98). The title says "Casual"; the model over-weighted the brand (`model_error`, brand bias).

Human review moved tags only toward `label_noise`/`model_error`, never toward `ambiguous_classes`: the AI first pass was, if anything, too generous in calling things ambiguous.

## The fix: softer class weights
**Why this fix:** the most common tag (ambiguous_classes) is concentrated in Casual items pushed into rare classes (Casual→Sports 156, Casual→Formal 90). Fully balanced weights (1/frequency) make every rare-class guess cheap, so ambiguous Casual items tip into Sports/Formal. Softer weights should keep them Casual.

**What was run** (`python -m catalog_lens.models.fix_class_weights`, `results/fix_class_weights_val.json`): same fusion model and seed, class weights 1/frequency^p.

| Variant | Val macro-F1 | Accuracy | Diff vs before (paired 95% CI) |
|---|---|---|---|
| Before: p = 1 (fully balanced) | 0.769 | 0.945 | — |
| p = 0.5 (inverse √) | 0.754 | 0.938 | −0.015 [−0.066, +0.037] |
| p = 0 (unweighted) | 0.772 | 0.955 | +0.003 [−0.051, +0.064] |

**Result: it did not help.** Neither change is distinguishable from zero. Unweighted training lifts accuracy by 1 point and Formal F1 from 0.850 to 0.881, but Smart Casual F1 (10 val items) moves from 0.214 to 0.182, and that one class swings macro-F1 more than all the gains elsewhere. The pre-set decision rule (adopt only if the paired CI excludes zero) keeps the fully balanced model. Two variants were tried, so a "win" here would also have needed a multiple-comparison caveat.

**What would actually help** (from the tags, not tried yet): (1) relabel the obvious `label_noise` patterns in train (ties, "Formal Shoes", "Sports Shoes", "Track Pants" labeled Casual); (2) merge Smart Casual into Casual or collect more examples, since 67 items can't support a class; (3) treat usage as multi-label, because a polo really can be Casual *and* Sports.
