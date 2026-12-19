# Zomato Order Intelligence Platform (Capstone)

One repository for the whole system: data audit (Part A), ETA / cancellation-risk / neural models (Part B), segmentation, anomalies and recommender (Part C), support assistant (Part D), serving and responsible AI (Part E). All data is synthetic.

Stack: Python 3.12, CPU only; exact versions pinned in `requirements.txt`.

## Reproduce (run from the repository root; PowerShell: `$env:PYTHONPATH="."; python ...`)

Install once: `pip install -r requirements.txt` (Python 3.12, CPU only).

| # | Command | One-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `All cleaning assertions passed. Cleaned row count: 11960` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` (~3 min) | `FINAL Lasso test RMSE=4.912 MAE=3.540 R2=0.8891 \| reduction vs baseline 66.7% -> MEETS 30% target` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `Saved models/cancel_pipeline.joblib ((a) LR default, ...) and models/cancel_threshold.json (threshold 0.13)` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `Lower test cost: ... Wrote reports/partB_neural_challenger.md` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `User 1: [71, 58, 56, 46, 6]` ... `Wrote reports/partC_customer_intelligence.md` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `Collection 'help_center' rebuilt: 18 documents, dim 384, ...` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` (10–20 min with the local LLM) | `Triage few-shot: accuracy=0.88 ...` ... `Wrote reports/partD_support_assistant.md` |
| 9 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 10 | `PYTHONPATH=. python mlops/pipeline_gates.py` | `RESULT: ALL GATES PASSED (exit 0)` |
| 11 | `PYTHONPATH=. python scripts/partE_report.py` | `Wrote reports/partE_serving_and_responsible_ai.md` |
| 12 | `PYTHONPATH=. python scripts/make_verification_log.py` | `api_checks exit 0; gates pass exit 0; gates fail exit 1` |

Steps 3–12 depend on the files written by earlier steps, so run them in order — or run everything with one command: `PYTHONPATH=. python scripts/run_all.py` (add `--skip-llm` for the fast stub). Unit checks for the shared feature code: `PYTHONPATH=. python tests/test_build_features.py`.

## Free-path choices

- **Language model:** local `Qwen/Qwen2.5-0.5B-Instruct` via `transformers` on CPU, greedy decoding. If it cannot load, a deterministic stub is used automatically; `ZOMATO_STUB_LLM=1` forces the stub.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-d); **re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`; **vector store:** ChromaDB (persisted in `chroma_store/`, gitignored, rebuilt by step 7).
- **Docker:** see `docs/verification_log.md` (build and run evidence, or the stated alternative).
- No paid APIs or keys are used anywhere.

## Running the API (new engineer)

1. `pip install -r requirements.txt`, then run steps 1–4 (and 7 if you want `/support/ask` to answer).
2. Start it: `PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000` (PowerShell: `$env:PYTHONPATH="."; uvicorn app.main:app --host 0.0.0.0 --port 8000`).
3. Open `http://localhost:8000/docs` for the interactive documentation, or call `GET /health`.
4. With Docker: `docker build -t zomato-api .` then `docker run -p 8000:8000 zomato-api`.

Endpoints: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. Prediction requests are logged (without personal data) to `logs/predictions.jsonl`.

## Data dictionary — orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | Order identifier |
| customer_id | Joins to customers.csv |
| restaurant_id | Joins to restaurants.csv |
| order_ts | Order time, text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | City, with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | Number of items |
| order_value_inr | Basket value in INR; some rows stored as text such as `INR 1,240` |
| distance_km | Restaurant-to-customer distance |
| prep_time_min | Kitchen preparation time |
| rider_load | Orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | Target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky) |

## Other files

- **restaurants.csv** — restaurant_id, cuisine, rating, avg_prep_min, price_tier (1–3).
- **customers.csv** — customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden segments; Part C).
- **interactions.csv** — user_id, restaurant_id, rating (1–5); separate rating panel, user_id is not customer_id.
- **tickets.csv** — ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- **help_center.json / golden_set.json** — 18 policy documents (doc_id, text); 16 questions with expected_doc_id.
- **anomaly_truth.csv** — order_id of the 120 injected abnormal baskets; used only to score Part C detectors.
- **train.csv / test.csv** — cleaned 80/20 split (stratified on cancelled, seed 42) with `is_value_outlier`; missing values kept.
- **train_imputed.csv / test_imputed.csv** — same split, imputed with training medians/mode.

## Layout

| Folder | Contents |
|---|---|
| `data/` | Generator, generated data, cleaned splits, out-of-scope questions, your human grades |
| `src/` | `cleaning.py` (Part A), `features.py` (shared `build_features` and pipelines) |
| `scripts/` | One script per Part, plus index build, Part E report and verification-log builder |
| `reports/` | One Markdown report per Part, plus the assistant's answers |
| `experiments/` | `experiment_log.csv` (ETA runs) |
| `models/` | Saved pipelines, threshold files, MLP weights |
| `prompts/` | Triage, RAG-answer and judge prompts |
| `app/` | `main.py` (FastAPI) and `assistant.py` (retrieval + LLM) |
| `guardrails/` | Input (injection, harm) and output (PII, links) guards |
| `mlops/` | Release gates, monitoring/logging, drift detection |
| `tests/` | `api_checks.py` |
| `docs/` | Verification log, model cards, decision records |
