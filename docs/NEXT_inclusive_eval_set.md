# Next project (proposal): an inclusive evaluation set for fashion models

**Status:** proposal only, not built. Written 2026-11-29 after the Catalog Lens fairness check.

## Why
Catalog Lens tried to check whether its model works equally well across skin tones and couldn't. A blind human check of on-model catalog photos found **zero models with deeper skin** in the labeled sample (lighter 15, medium 4, can't tell 2; see `results/check_agreement.json`), and the automatic skin-tone proxy turned out to measure clothing colour, not skin. Body size couldn't be checked at all: the models look uniformly slim and there's no size data.

This isn't specific to one dataset. The fashion industry has mostly photographed one narrow standard, so a training set balanced across skin tones and body types largely doesn't exist. The result is a feedback loop: narrow catalogs → models trained on them → feeds and try-on tools that show and serve the same narrow standard → narrow catalogs.

The fix this project goes after isn't balancing training data. It's the smaller, achievable step: **being able to measure where a model fails.**

## The key idea: evaluation needs far less data than training
| | Balanced training data | Fairness evaluation data |
|---|---|---|
| Images needed per group | Tens of thousands | A few hundred (enough for a confidence interval) |
| Exists today? | Largely no | No, but small enough to collect deliberately |
| What it gives you | A model that might work equally well | **Knowing** whether a model works equally well, before it ships |

## Goal
A small, consented, documented test set of **on-person fashion photos** covering a range of skin tones and body sizes, labeled with the same attributes as Catalog Lens. Then a report of how existing models (Catalog Lens fusion, CLIP, an LLM) perform per group, with confidence intervals.

## Scope (first version)
- **Size:** ~200–300 images per skin-tone group × 3 coarse groups, with body size recorded where available: about 1,000 images.
- **Skin tone:** the **Monk Skin Tone (MST) scale** (10 tones, published by Google with sociologist Ellis Monk), rated by at least 3 people per image, reported both as 10 tones and grouped into 3 for statistics. Not Fitzpatrick, which was built for sun sensitivity and under-represents deeper skin tones.
- **Body size:** self-reported clothing size or the size worn, never guessed from the image.
- **Labels:** occasion (usage), article type, colour, the same taxonomy as Catalog Lens, so models can be compared directly.

## Where the images could come from (only with permission)
1. **Brands and retailers that already cast inclusively** (plus-size, adaptive and inclusive lines), with permission to use images for evaluation.
2. **Consented photos**: a small shoot or a volunteer drive (e.g., a university fashion or photography club), with a clear consent form covering evaluation use and publication.
3. **Customer photos used with permission** (e.g., reviews where the platform's terms and the poster allow research use).

**Not used:** scraped photos of people without consent, or synthetic "diverse" models (AI-recoloured skin). Synthetic images introduce artifacts and stereotypes; at most they're a stress test, never a substitute.

## Method
1. Collect and document consent; strip metadata; store securely.
2. Labeling: 3 raters per image for MST, with agreement reported (Krippendorff's alpha); attribute labels double-checked.
3. Run models: per-group macro-F1 and accuracy with bootstrap CIs; paired comparisons between groups; flag any group with too few images to conclude.
4. Error analysis per group, the same way as Catalog Lens (`docs/ERROR_ANALYSIS.md`).
5. Publish a datasheet (who's in it, how it was collected, known gaps) alongside the results.

## Where the risk is highest (what to test first)
- Highest: tasks where the **person** is part of the output: virtual try-on, "shop the look", size recommendation, which models a feed chooses to show.
- Lower: garment-attribute tagging like Catalog Lens, where about two-thirds of photos contain no person.

## Deliverables
- The evaluation set + datasheet (or, if images can't be shared, the labeling protocol and per-image metadata).
- A per-group results table for 3+ models with CIs.
- A short write-up: where models fail, by how much, and what data would close the gap.

## Risks and how to handle them
| Risk | Mitigation |
|---|---|
| Too few images in some groups | Report "too small to conclude"; never pool away a gap |
| Rater disagreement on skin tone | Multiple raters, report agreement, use the 3-group view for stats |
| Privacy | Consent, no faces published without explicit permission, secure storage |
| Over-claiming | Results apply to this set only; stated in the datasheet |

## Rough effort
2–4 weeks part-time: about 1 week for sourcing and consent, 1 week for labeling, a few days to run the models (the Catalog Lens evaluation code is reusable), and a few days to write up.
