# Decisions

## Data and splits
- **Images stored at native 60×80, not pre-resized to 128.** The source images are 60×80; upscaling on disk adds no information and loses the original. Models resize to `image_size` at load time.
- **Dedup key = title + pixel hash.** 557 rows were exact duplicates. Leaving them in could put the same product in both train and test and inflate scores.
- **Kept Smart Casual (67 rows) at min_class_count=50.** Only 10 test examples, so its per-class F1 will be noisy, and since macro-F1 weights it equally with Casual, it will swing the headline metric. Dropping Party/Travel/Home (<50) means the model can never predict them: a coverage trade-off for evaluation reliability.
- **Target `usage` is 78% Casual.** Accuracy is misleading here (majority gets ~78%); macro-F1 is the main metric.

## Baselines

## Models

## Retrieval

## LLM extraction

## Fairness slices

## Serving
