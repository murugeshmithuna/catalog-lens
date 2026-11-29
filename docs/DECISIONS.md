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

## Retrieval

## LLM extraction

## Fairness slices

## Serving
