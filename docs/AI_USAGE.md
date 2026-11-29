# AI usage log

| Date | What I asked the AI | What I accepted | What I changed or rejected and why |
|---|---|---|---|
| 2026-11-29 | Scaffold the project (P00) | Package layout, config loader, `get_device()` (cuda → mps → cpu), pinned requirements | Used Python 3.11 via `uv` venv; added `python-dotenv` and `.env.example` so the API key never lives in code |
| 2026-11-29 | Data prep, DuckDB queries, split tests (P01) | Cleaning pipeline, stratified two-stage split, tests | Kept images at native 60×80 instead of upscaling to 128 on disk; removed kit planning docs the AI copied into `docs/` (not for a public repo) |
| 2026-11-29 | Baselines + metrics + bootstrap (P02) | Shared `save_eval`, hand-computed macro-F1 test, LightGBM with early stopping | Fixed LightGBM import crash (needed `brew install libomp`); fixed pandas/LightGBM deprecation warnings before they become errors |
| 2026-11-29 | CLIP embedding cache (P03) | open_clip ViT-B-32 LAION weights, unit-norm, `.npy` cache, slow-marked tests | Read the sanity-check output myself and flagged a cross-split near-duplicate the dedup missed |
| 2026-11-29 | Linear probes + paired bootstrap (P04) | LogReg probes, bootstrap CI table, paired diff vs TF-IDF | Extended C grid to 100 after seeing the best value sat at the edge; reported that probes do NOT beat TF-IDF instead of hunting for a configuration that does |
