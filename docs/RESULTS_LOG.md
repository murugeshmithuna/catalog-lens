# Results log (fill in from results/*.json only; send this to me when done)

Repo link:
Date finished:
Device / compute: Apple M4 MacBook (PyTorch `mps`)

## Data (P01)
- Rows: 44,072 raw → 0 dropped (missing target/title) → 557 dropped (exact duplicate title+image) → 56 dropped (rare classes) → **43,459 final**
- Classes kept (5): Casual 33,901 · Sports 4,003 · Ethnic 3,206 · Formal 2,282 · Smart Casual 67
- Dropped classes (<50 rows): Party 29 · Travel 26 · Home 1
- Splits: train 30,421 / val 6,519 / test 6,519 (stratified, seed 42)
- Imbalance ratio (largest/smallest): **506** (Casual 33,901 ÷ Smart Casual 67)
- Dataset license as cited: HF mirror has no license field; source is Kaggle `paramaggarwal/fashion-product-images-small`. **TODO (you): confirm the license on the Kaggle page.**

## Validation results (P02–P06)
| Model | Val macro-F1 | 95% CI | Notes |
|---|---|---|---|
| Majority | 0.175 | [0.174, 0.177] | acc 0.780 |
| TF-IDF + LogReg (title) | 0.726 | [0.700, 0.756] | best C=10, acc 0.920 |
| LightGBM (tabular) | 0.579 | [0.567, 0.590] | top features: articleType, baseColour, season; 353 trees |
| CLIP image linear probe | 0.641 | [0.621, 0.663] | C=100; vs TF-IDF −0.085 [−0.120, −0.051] → worse |
| CLIP text linear probe | 0.709 | [0.684, 0.734] | C=100; vs TF-IDF −0.017 [−0.046, +0.011] → no significant difference |
| Fine-tuned CNN (name, epochs) | | | time/epoch: |
| Fusion: image+text | | | |
| Fusion: image+text+tabular | | | |

## Retrieval (P07)
| Index | recall@5 | recall@10 | MRR | p95 latency |
|---|---|---|---|---|
| Image | | | | |
| Text | | | | |
| Combined | | | | |
Near-duplicate finding:

## LLM vs trained, same 300 val items (P08)
| Model | macro-F1 (usage) | valid JSON % | cost / 1k items | mean latency |
|---|---|---|---|---|
| Claude zero-shot | | | | |
| Claude few-shot | | | | |
| Best trained model | | | n/a | |
Decision written in DECISIONS.md (1 line):

## Slices (P09)
- Per-gender macro-F1:
- Largest gap (and significant?):

## Error analysis (P10)
- Tag counts:
- Fix tried:              | Before → after (val, CI):

## FINAL TEST (P11): these go on the resume
| Model | Test macro-F1 | 95% CI |
|---|---|---|
| TF-IDF baseline | | |
| LightGBM | | |
| Fine-tuned CNN | | |
| Best (name) | | |
Paired bootstrap, best vs baseline (difference and CI):

## Serving (P12)
- p50 / p95 /predict latency (CPU):       | Tests passing:       | CI link:

## Embeddings (P03)
- CLIP ViT-B-32 (laion2b_s34b_b79k), dim 512, device mps
- Throughput (train): 170 images/s, 254 titles/s
- Sanity check: neighbours looked right (slippers→flip-flops, formal shoes→formal shoes); found a cross-split near-duplicate title
