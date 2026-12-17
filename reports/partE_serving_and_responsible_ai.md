# Part E — Serving, MLOps, monitoring and responsible AI

Evidence for tasks 1–4 (API checks, Docker, gates, logging and latency) is in `docs/verification_log.md`; this report covers drift and responsible AI.

## 1. API (summary)

`app/main.py` (FastAPI): `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. Pydantic validates bodies (items ≥ 1, weather ∈ {clear, rain, heavy_rain}, city and payment mode restricted to known values). Both pipelines are loaded once in the start-up lifespan and start with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so serving runs the exact training feature code with the training-set restaurant counts — no training–serving skew. `tests/api_checks.py` confirms API = offline predictions within 1e-9.

Serving feature list follows the Part B leakage register: `prep_time_min` and `rider_load` are **kept** (known when the estimate is shown); `refund_issued`, `delivery_time_min`, `cancelled`, `order_id`, `customer_id` are never accepted as inputs.

## 5. Drift detection (reference = data/train.csv)

KS = two-sample Kolmogorov–Smirnov; PSI on 10 reference-quantile bins (duplicate edges dropped; 1e-4 added to empty bins). Weather PSI over clear / rain / heavy_rain / missing (missing weather: 193 of 9568 reference rows, 46 of 2392 test rows). All six numeric inputs are model features in our leakage register (none is marked 'not a model feature').

### (a) Test set vs reference

| feature | ks_stat | ks_p | psi | bins | flag | note |
|---|---|---|---|---|---|---|
| items | 0.0080 | 0.9996 | 0.0007 | 6 | no drift |  |
| order_value_inr | 0.0133 | 0.8861 | 0.0017 | 10 | no drift |  |
| distance_km | 0.0142 | 0.8471 | 0.0031 | 10 | no drift |  |
| prep_time_min | 0.0144 | 0.8324 | 0.0030 | 10 | no drift |  |
| rider_load | 0.0048 | 1.0000 | 0.0009 | 5 | no drift |  |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift |  |
| weather (4 categories) |  |  | 0.0007 | 4 | no drift | categorical PSI |

### (b) Shifted test set (distance_km + 4; 414 rows relabelled heavy_rain → 598 of 2392 = 25%)

| feature | ks_stat | ks_p | psi | bins | flag | note |
|---|---|---|---|---|---|---|
| items | 0.0080 | 0.9996 | 0.0007 | 6 | no drift |  |
| order_value_inr | 0.0133 | 0.8861 | 0.0017 | 10 | no drift |  |
| distance_km | 0.6178 | 0.0000 | 4.8945 | 10 | significant drift |  |
| prep_time_min | 0.0144 | 0.8324 | 0.0030 | 10 | no drift |  |
| rider_load | 0.0048 | 1.0000 | 0.0009 | 5 | no drift |  |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift |  |
| weather (4 categories) |  |  | 0.2326 | 4 | significant drift | categorical PSI |

promo_used is binary, so its quantile edges collapse to a single bin and its PSI is 0 by definition (the KS test still sees shifts in its share).

**Retraining rule:** if any model feature shows PSI above 0.2, or two features sit in the 0.1–0.2 band for two consecutive weekly checks, we retrain on the latest 16 weeks of data and must pass all release gates before promotion. Independently, if the weekly ETA RMSE or cancel-risk PR-AUC measured on delivered orders degrades by more than 10% against the model card, we retrain even without input drift.

## 6. Responsible AI

### (i) Fairness by city (test set, threshold 0.13)

| city | orders | positives | selection_rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1293 | 0.4242 | 0.1093 | 0.2090 |
| Delhi | 450 | 25 | 0.1089 | 0.4400 | 0.0894 | 0.2245 |
| Hyderabad | 426 | 29 | 0.1221 | 0.5862 | 0.0882 | 0.3269 |
| Mumbai | 525 | 29 | 0.1676 | 0.6207 | 0.1411 | 0.2045 |
| Pune | 473 | 41 | 0.1163 | 0.4878 | 0.0810 | 0.3636 |

- Demographic parity difference (max − min selection rate): **0.0587**
- Equal-opportunity difference (max − min TPR): **0.1964**
- Selection ratio (min / max selection rate): **0.6496** → **flagged (< 0.80)**

Interpretation: each city has only about 25–41 cancelled orders in the test set, so one or two orders move a city's TPR by several points; the gaps are within what sampling noise alone produces and should not be read as proof of bias. City is a model input, so differences can also come from genuine operational differences (distance, weather mix) rather than unfair treatment. Mitigation: per-city thresholds chosen so every city reaches the same TPR (equal opportunity). Trade-off: cities with lower base risk would receive more confirmation calls, raising total cost, and thresholds estimated from few positives are themselves noisy — re-estimate them quarterly on more data.

### (ii) Privacy — column classification

| file | column(s) / key(s) | class | reason |
|---|---|---|---|
| orders.csv (also train/test splits) | order_id | direct identifier | Uniquely identifies one transaction |
| orders.csv | customer_id | direct identifier | Links to one person |
| orders.csv | restaurant_id | quasi-identifier | Narrows down a customer's location/habits when combined |
| orders.csv | order_ts | quasi-identifier | Exact time + city can single out a person |
| orders.csv | city | quasi-identifier | Location |
| orders.csv | items, order_value_inr, distance_km | quasi-identifier | Combined with time and restaurant they can re-identify an order (distance hints at home location) |
| orders.csv | prep_time_min, rider_load, weather, payment_mode, promo_used | non-identifying | Operational attributes shared by many orders |
| orders.csv | delivery_time_min, cancelled, refund_issued | non-identifying | Outcomes; not identifying alone |
| orders.csv (splits only) | is_value_outlier | non-identifying | Derived audit flag |
| restaurants.csv | restaurant_id | direct identifier (of a business) | Identifies one restaurant (not a person) |
| restaurants.csv | cuisine, rating, avg_prep_min, price_tier | non-identifying | Business attributes |
| customers.csv | customer_id | direct identifier | One person |
| customers.csv | city | quasi-identifier | Location |
| customers.csv | monthly_orders, avg_order_value_inr, promo_share, late_night_share | quasi-identifier | Behavioural profile; a unique combination can single someone out |
| interactions.csv | user_id | direct identifier | One rating-panel member |
| interactions.csv | restaurant_id | quasi-identifier | Taste history can re-identify a user |
| interactions.csv | rating | non-identifying | Score alone |
| tickets.csv | ticket_id | direct identifier | One support case |
| tickets.csv | text | quasi-identifier | Free text may contain names, phones, addresses — must be screened |
| tickets.csv | category | non-identifying | Label |
| anomaly_truth.csv | order_id | direct identifier | Points to specific transactions |
| help_center.json | doc_id, text | non-identifying | Public policy documents |
| golden_set.json | question, expected_doc_id | non-identifying | Synthetic evaluation questions |

- **Pseudonymisation** replaces identifiers with a consistent token (e.g. keyed hash) so records can still be linked by whoever holds the key; the data stay personal data.
- **Anonymisation** irreversibly removes the link to a person so nobody, including us, can re-identify them; the result is no longer personal data.

**Decision:** prediction logs store **no identifiers at all** — no order_id, customer_id or request body, only timestamp, model version, endpoint, prediction, confidence and latency (see the log lines in the verification log). Monitoring, drift and latency analysis need aggregates, not individuals, so the safest design is to not collect identifiers; if an investigation ever needs to join logs to orders, we would add a pseudonymised order token (HMAC with a key held outside the logging system and rotated), never the raw id.

### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md` (decision records + risk register).

### (iv) Human oversight policy

Band edges come from the Stage 2 cost sweep on out-of-fold training probabilities: 0.13 is the optimum with a ₹15 confirmation and ₹120 missed cancellation; 0.32 is the optimum of the same sweep when the action is a ₹60 human call. Volumes and cancel rates are measured on the test set.

| band | probability | action | orders_per_1000 | actual_cancel_rate | action_cost_inr_per_1000 |
|---|---|---|---|---|---|
| low | < 0.13 | no action | 870.000 | 0.037 | 0.000 |
| medium | 0.13 – 0.32 | proactive confirmation message | 102.400 | 0.176 | 1536.000 |
| high | ≥ 0.32 | human support call | 27.600 | 0.561 | 1656.000 |

Humans only act on the high band; the model never cancels an order or blocks a customer on its own, and agents can override any flag.
