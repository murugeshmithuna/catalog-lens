# AI usage log

| Date | What I asked the AI | What I accepted | What I changed or rejected and why |
|---|---|---|---|
| 2026-11-29 | Scaffold the project (P00) | Package layout, config loader, `get_device()` (cuda → mps → cpu), pinned requirements | Used Python 3.11 via `uv` venv; added `python-dotenv` and `.env.example` so the API key never lives in code |
| 2026-11-29 | Data prep, DuckDB queries, split tests (P01) | Cleaning pipeline, stratified two-stage split, tests | Kept images at native 60×80 instead of upscaling to 128 on disk; removed kit planning docs the AI copied into `docs/` (not for a public repo) |
| 2026-11-29 | Baselines + metrics + bootstrap (P02) | Shared `save_eval`, hand-computed macro-F1 test, LightGBM with early stopping | Fixed LightGBM import crash (needed `brew install libomp`); fixed pandas/LightGBM deprecation warnings before they become errors |
| 2026-11-29 | CLIP embedding cache (P03) | open_clip ViT-B-32 LAION weights, unit-norm, `.npy` cache, slow-marked tests | Read the sanity-check output myself and flagged a cross-split near-duplicate the dedup missed |
| 2026-11-29 | Linear probes + paired bootstrap (P04) | LogReg probes, bootstrap CI table, paired diff vs TF-IDF | Extended C grid to 100 after seeing the best value sat at the edge; reported that probes do NOT beat TF-IDF instead of hunting for a configuration that does |
| 2026-11-29 | Fine-tune ResNet-18 (P05) | Two-stage fine-tuning, class-weighted CE, best-by-val-F1 checkpoint | Fixed a chart whose legend covered the title; reported that the CNN loses to the CLIP probe rather than retuning until it won |
| 2026-11-29 | Fusion MLP ablation (P06) | 4-way ablation with CIs | Fixed pandas deprecation in the tabular encoder; replaced a placeholder test with one that really checks input dims |
| 2026-11-29 | FAISS retrieval (P07) | Flat IP index, hit-rate recall@k, near-duplicate finder | Diagnosed torch+faiss OpenMP crash; rejected the unsafe env-var workaround; added torch-free store + NumPy backend with a parity test |
| 2026-11-29 | Claude extraction harness (P08) | Structured outputs, cache, cost/latency accounting | Dropped temperature=0 (API rejects it); stopped caching 429 errors after they showed up as fake invalid-JSON rows |
| 2026-11-29 | Slice evaluation (P09) | 3-layer slices, ITA proxy, check CSVs, agreement script | Caught a metric bug that faked large gaps (absent classes scored 0); fixed with a test |
| 2026-11-29 | Error sheet + tagging + one fix (P10) | 100-row sheet, image grids; AI tagged every row from image + title | Tags marked as AI first pass (0/100 human-reviewed); fix reported as no effect instead of trying more variants until one won |
| 2026-11-29 | Final test evaluation (P11) | One-shot test of all models, twin-free subset, Claude on 300 test items | Diagnosed LightGBM+torch segfault and isolated LightGBM in a subprocess; reported the non-significant test lead over TF-IDF plainly |
| 2026-11-29 | API, tests, CI (P12) | FastAPI app factory, fixture engine, real-model regression test, CPU benchmark, GitHub Actions | Moved FAISS parity test to a subprocess (full suite segfaulted); replaced deprecated on_event with lifespan; added startup warm-up after measuring a 1.4 s cold first request; removed a hand-typed number from the README generator |
