# Explainable multi-agent fairness auditing for news and legal text

Detect -> Explain -> Revise -> Verify, with abstention to human review. See `docs/architecture_v2.png` and `docs/problem_definition.md`.

## Status (honest): complete as a course project

Final numbers (held-out data, evaluated once) are in `results/results_summary.md`; raw files in `results/final/`.

| Component | Final result |
|---|---|
| Router (10 sources) | 95% familiar sources; 84% on an unseen source (court judgments 32%) |
| News bias detection (BABE) | macro-F1 0.830 ensemble; 0.718 on unseen outlets |
| Unfair-clause detection (CLAUDETTE) | LexGLUE m-F1 83.5 (published Legal-BERT 83.0) |
| Explanations | occlusion top-k precision 0.418, about 2x IG / attention |
| News rewriting (LoRA Qwen-1.5B) | bias drop 0.070 vs human 0.061; AI judge: slightly below human edits; below Pryzant et al. on exact match |
| **Verifier (main finding)** | bad auto-accepted rewrites 53.9% → 26.1% on 800 inputs (10.7% with calibrated thresholds) |
| Legal rewriting (contract rules v2 + self-trained adapter) | fixed clauses 4% → 44% (one try), 81% best of 9; AI judge: keeps meaning better, not clearly fairer |
| OCR | 95–98% same label under mild damage; failures routed to a human |
| DPO | no gain (development only) |
| API/UI (DEMO_MODE heuristic, clearly labelled) | implemented, tested offline |

## Run it (no coding)
Import `notebooks/kaggle_runner.ipynb` into Kaggle (GPU T4 + Internet on) and press Run All. It unpacks the code embedded in the notebook, downloads data, runs all stages with resume, writes `results/results_summary.md`. `notebooks/colab_runner.ipynb` is the same for Colab.

## Layout
`src/fairaudit/{data,audit,baselines,detect,explain,revise,verify,agents,ocr,eval,pipeline}`, `configs/{kaggle,smoke}.yaml`, `scripts/{run_stage,make_notebooks,make_fixtures,make_tiny_models}.py`, `app/{api,ui,core}.py`, `tests/`.

## Tests
`pytest tests` (some need `TINY_DIR`, `BABE_DIR`, `FIX_RAW`; build them with `scripts/make_tiny_models.py` and `scripts/make_fixtures.py`). 25 tests pass offline.

## Demo UI (laptop, no GPU)
A three-tab web page that opens in your browser at http://localhost:8501:
- **Live analysis:** the real trained router, detectors and occlusion explainer run on any text you paste.
- **Real examples:** the final system's rewrites on held-out data, with every verifier check (news and contracts).
- **Results:** headline numbers and figures.

One-time setup: the trained detectors must be in `models_local/` (produced by the Kaggle training run: `out/models/news_reward/seed0/` and `out/models/legal_reward/seed0/`), plus `out/data_v2/router_v2.csv`. Then, from this folder:
```
streamlit run app/ui_hybrid.py
```
The first start takes about a minute: it loads the models, downloads a small sentence model (~90 MB) and trains the router once (cached in `models_local/router_cache.joblib`). Rewriting is not live, because the 1.5B rewriter needs a GPU; the examples tab shows real held-out outputs instead (`app/demo_examples.json`, rebuilt with `python scripts/build_demo_examples.py`).

## App (older demo)
`DEMO_MODE=1 uvicorn app.api:app` or `DEMO_MODE=1 streamlit run app/ui.py` (heuristic demo, clearly labelled). With trained models: `FAIRAUDIT_CONFIG=configs/kaggle.yaml`.

## Known limitations
- The GPU path now runs on a Kaggle T4. Fixes needed on the way: fp32 encoder weights before GradScaler, removing Kaggle's incompatible torchao for peft, gradient checkpointing + batch 2 × accumulation 8 for LoRA/DPO, stepping on partial accumulations, batched embedding in the router. On Windows, deep checkouts can exceed MAX_PATH; `make_notebooks.py` reads files via the `\\?\` prefix.
- CLAUDETTE uses LexGLUE's official splits (no document ids), so group-aware splitting is not possible for it.
- Synthetic fixtures (`scripts/make_fixtures.py`) exist only to test code paths; never report numbers from them.

## Running on Kaggle from a laptop (no local GPU)
`pip install kaggle`, put your API token in `~/.kaggle/kaggle.json` (never commit it), then:
```
python scripts/kaggle_driver.py push --stages data audit baselines
python scripts/kaggle_driver.py wait
python scripts/kaggle_driver.py pull --pattern 'results/.*|figures/.*'
```
Later stages resume from a Kaggle dataset holding earlier outputs: `push --datasets <user>/fairaudit-state --stages detectors explain`.
