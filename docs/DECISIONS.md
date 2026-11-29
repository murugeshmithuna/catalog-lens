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
