# Zomato Order Intelligence Platform (Capstone)

One repository for the whole system: data audit (Part A), ETA / cancellation-risk / neural models (Part B), segmentation, anomalies and recommender (Part C), support assistant (Part D), serving and responsible AI (Part E). All data is synthetic.

Stack: Python 3.12, CPU only; exact versions pinned in `requirements.txt`.

## Reproduce (run from the repository root)

| # | Command | One-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `All cleaning assertions passed. Cleaned row count: 11960` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` (~3 min) | `FINAL Lasso test RMSE=4.912 MAE=3.540 R2=0.8891 ... MEETS 30% target` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `Saved models/cancel_pipeline.joblib ((a) LR default, ...) and models/cancel_threshold.json (threshold 0.13)` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `Checkpoint reload assertion passed ... Wrote reports/partB_neural_challenger.md` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `User 1: [71, 58, 56, 46, 6]` ... `Wrote reports/partC_customer_intelligence.md` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `Collection 'help_center' rebuilt: 18 documents, dim 384, ...` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` (10–20 min with the local LLM; set `ZOMATO_STUB_LLM=1` for the 10-second stub) | `Wrote reports/partD_support_assistant.md` |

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

`data/` data + generator · `src/` importable modules · `scripts/` one script per Part · `reports/` Markdown reports · `experiments/` · `models/` · `prompts/` · `app/` · `guardrails/` · `mlops/` · `tests/` · `docs/`
