# AI usage log

| Date | What I asked the AI | What I accepted | What I changed or rejected and why |
|---|---|---|---|
| 2026-11-29 | Scaffold the project (P00) | Package layout, config loader, `get_device()` (cuda → mps → cpu), pinned requirements | Used Python 3.11 via `uv` venv; added `python-dotenv` and `.env.example` so the API key never lives in code |
| 2026-11-29 | Data prep, DuckDB queries, split tests (P01) | Cleaning pipeline, stratified two-stage split, tests | Kept images at native 60×80 instead of upscaling to 128 on disk; removed kit planning docs the AI copied into `docs/` (not for a public repo) |
