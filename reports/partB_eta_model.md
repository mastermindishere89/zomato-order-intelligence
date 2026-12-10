# Part B Stage 1 — Delivery-time (ETA) model

## 1. Problem framing

- Business brief: show customers a delivery time they can trust.
- ML problem: **supervised regression**; target `delivery_time_min`; one prediction per order at the moment the estimate is shown.
- Success metric: **RMSE in minutes** (penalises large misses that break trust); MAE and R² reported alongside.
- Baseline: predict the training mean (53.92 min) for every order → test RMSE **14.750** min (reporting figure only).
- Success criterion: final test RMSE at least 30% below baseline, i.e. **≤ 10.325** min.

## 2. Features and leakage register

`src/features.py::build_features(df, freq_counts)` joins restaurants.csv (cuisine, rating, avg_prep_min, price_tier), extracts `hour` and `is_peak` (19–21), encodes hour as sine/cosine, frequency-encodes `restaurant_id` from training counts, and adds `distance_x_rain` (interaction) and `distance_band` (binned: short <3 km, medium 3–7, long >7, plus 'missing').

It is the first step of every saved pipeline as `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. The counts are computed once from the whole training set; they use no target, so this leaks nothing, and they travel inside the pickle.

After it, a ColumnTransformer imputes (median / most frequent), scales numerics and one-hot encodes categoricals (`drop="first"` for the linear family, full encoding for trees, `handle_unknown="ignore"`), all fitted on training data only.

Rank check (linear family, intercept added): rank = **33**, columns + 1 = **33** → full column rank.

| Column | Decision | Reason |
|---|---|---|
| order_id | excluded | Identifier; no causal meaning, would only memorise rows |
| customer_id | excluded | Identifier; high-cardinality, not needed for ETA |
| delivery_time_min | excluded (target) | It is what we predict |
| cancelled | excluded | Outcome known only after the order ends |
| refund_issued | excluded | Recorded after the outcome; leaks cancellation |
| is_value_outlier | excluded | Audit flag from Part A, not a business input |
| prep_time_min | **kept** | The restaurant's preparation estimate is available when the order is accepted, before the ETA is shown |
| rider_load | **kept** | The dispatcher knows how many orders the assigned rider already carries at assignment time |
| restaurant_id | used via frequency encoding + restaurants.csv join | Known at order time |
| order_ts, city, items, order_value_inr, distance_km, weather, payment_mode, promo_used | kept | All known when the order is placed |

## 3. Linear regression and k-nearest neighbours

5-fold CV (shuffle, seed 42) on the training set, features scaled:

| k | cv_rmse |
|---|---|
| 3 | 7.751 |
| 5 | 7.352 |
| 7 | 7.205 |
| 9 | 7.136 |
| 11 | 7.109 |
| 13 | 7.114 |
| 15 | 7.106 |
| 17 | 7.114 |
| 19 | 7.114 |
| 21 | 7.125 |
| 23 | 7.141 |
| 25 | 7.161 |
| 27 | 7.170 |
| 29 | 7.185 |
| 31 | 7.205 |

Chosen **k = 15** (lowest mean CV RMSE).

Linear regression — three largest coefficients (numerics are standardised):

| Feature | Coefficient | Meaning |
|---|---|---|
| cat__weather_heavy_rain | 13.929 | `weather=heavy_rain` takes +13.93 min vs the baseline category `weather=clear` |
| num__distance_km | 11.104 | +1 standard deviation of `distance_km` changes the ETA by +11.10 min, other features fixed |
| cat__weather_rain | 5.861 | `weather=rain` takes +5.86 min vs the baseline category `weather=clear` |

## 4. Regularisation

Grid: 12 log-spaced alphas from 0.001 to 100, 5-fold CV. Chosen: Ridge α = 1.52; Lasso α = 0.008111; ElasticNet α = 0.002848, l1_ratio = 0.8.

Lasso CV RMSE over the grid:

| alpha | lasso_cv_rmse |
|---|---|
| 0.001 | 4.783 |
| 0.002848 | 4.782 |
| 0.008111 | 4.782 |
| 0.0231 | 4.784 |
| 0.06579 | 4.811 |
| 0.1874 | 4.98 |
| 0.5337 | 5.522 |
| 1.52 | 6.465 |
| 4.329 | 9.529 |
| 12.33 | 14.56 |
| 35.11 | 14.56 |
| 100 | 14.56 |

Lasso sets **7** coefficients exactly to zero: `num__items`, `num__price_tier`, `num__hour_sin`, `num__hour_cos`, `cat__city_Mumbai`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`. A zeroed dummy means that category is no different from its baseline category; a zeroed numeric is dropped.

Why: the L1 penalty |β| has a corner at zero, so the optimum often sits exactly on it for weak features; Ridge's L2 penalty β² is smooth at zero and only shrinks coefficients towards zero, never exactly to it.

## 5. Tree ensembles

One ETA validation split for the whole Stage: `train_test_split(train, test_size=0.2, random_state=42)` (7654 fit rows / 1914 validation rows).

| Random forest (200 trees, min_samples_leaf=5) | R² |
|---|---|
| Out-of-bag (80% part) | 0.8681 |
| ETA validation split | 0.8649 |
| Test (reporting only, refit on full train) | 0.8680 |

OOB and validation R² agree closely, so OOB is a fair free estimate of generalisation.

XGBoost (lr 0.05, depth 4) with early stopping (50 rounds) on the ETA validation split: **best iteration = 153**. Early stopping is used only in this single fit, never inside cross-validation.

Top 5 — impurity importance (transformed features):

| index | importance |
|---|---|
| num__distance_km | 0.6563 |
| num__prep_time_min | 0.1492 |
| num__distance_x_rain | 0.0583 |
| num__rider_load | 0.0271 |
| num__is_peak | 0.0228 |

Top 5 — permutation importance (raw input columns, increase in RMSE on validation split):

| index | rmse_increase |
|---|---|
| distance_km | 10.8925 |
| prep_time_min | 3.3491 |
| weather | 2.4993 |
| order_ts | 0.8440 |
| rider_load | 0.7510 |

They can disagree because impurity importance is computed on training data and favours continuous / high-cardinality features with many split points, while permutation importance measures real damage to held-out predictions and spreads credit across correlated features.

## 6. Validation protocol, tuning and experiment tracking

Protocol: every choice (k, alphas, hyper-parameters, final model) uses 5-fold CV on the training set and/or the ETA validation split; the test set is evaluated **once**, for the chosen model only (the FINAL row).

- Exhaustive grid search: XGBoost, 2×2×2 = 8 configurations (n_estimators, learning_rate, max_depth).
- Randomised search: random forest, 20 sampled configurations (n_estimators, max_depth, min_samples_leaf, max_features).
- `data_version` = SHA-256 of data/train.csv = `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`.

Full log: `experiments/experiment_log.csv`.

| run_id | model | params_json | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|---|
| R01 | LinearRegression | {} | 4.7815 | 0.1399 | 4.7767 |  |  |  |  |
| R02 | KNN | {"k": 5} | 7.3517 | 0.2044 | 7.3517 |  |  |  | default-ish k |
| R03 | KNN | {"k": 15} | 7.1056 | 0.2337 | 7.0168 |  |  |  | k chosen by CV |
| R04 | Ridge | {"alpha": 1.5199110829529332} | 4.7815 | 0.1402 | 4.7762 |  |  |  |  |
| R05 | Lasso | {"alpha": 0.008111308307896872} | 4.7799 | 0.1415 | 4.7716 |  |  |  |  |
| R06 | ElasticNet | {"alpha": 0.002848035868435802, "l1_ratio": 0.8} | 4.7808 | 0.1410 | 4.7739 |  |  |  |  |
| R07 | RandomForest | {"n_estimators": 200, "min_samples_leaf": 5} | 5.2951 | 0.1368 | 5.2594 |  |  |  |  |
| R08 | XGBoost | {"n_estimators": 154, "learning_rate": 0.05, "max_depth": 4} | 4.9632 | 0.1413 | 4.9827 |  |  |  | n_estimators from early stopping on ETA validation split |
| R09 | XGBoost-grid | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 600} | 4.9144 | 0.1328 | 4.9522 |  |  |  | GridSearchCV 8 configs, rank 1 |
| R10 | XGBoost-grid | {"learning_rate": 0.1, "max_depth": 3, "n_estimators": 300} | 4.9421 | 0.1372 | 4.9700 |  |  |  | GridSearchCV 8 configs, rank 2 |
| R11 | RandomForest-random | {"max_depth": 12, "max_features": 0.5, "min_samples_leaf": 3, "n_estimators": 167} | 5.2663 | 0.1455 | 5.2016 |  |  |  | RandomizedSearchCV 20 configs, rank 1 |
| R12 | RandomForest-random | {"max_depth": 12, "max_features": 0.7, "min_samples_leaf": 5, "n_estimators": 183} | 5.2732 | 0.1404 | 5.2133 |  |  |  | RandomizedSearchCV 20 configs, rank 2 |
| R13 | RandomForest-random | {"max_depth": 12, "max_features": 1.0, "min_samples_leaf": 4, "n_estimators": 180} | 5.2893 | 0.1343 | 5.2400 |  |  |  | RandomizedSearchCV 20 configs, rank 3 |
| FINAL | Lasso | {"alpha": 0.008111308307896872} | 4.7799 | 0.1415 | 4.7716 | 4.9118 | 3.5399 | 0.8891 | chosen as lowest cv_rmse (R05); refit on full train; test evaluated once |

**Chosen model: Lasso** {"alpha": 0.008111308307896872} (lowest mean CV RMSE).

**Result:** test RMSE **4.912** min vs baseline 14.750 → 66.7% reduction; the 30% target (10.325) is **met**. Test MAE 3.540 min, R² 0.8891.

## 7. Residual and segment analysis (test set)

Residual (actual − predicted): mean **-0.040** min, standard deviation **4.912** min.

### RMSE by city

| city | orders | rmse | resid_std |
|---|---|---|---|
| Bengaluru | 518 | 4.684 | 4.689 |
| Delhi | 450 | 4.669 | 4.671 |
| Hyderabad | 426 | 4.920 | 4.926 |
| Mumbai | 525 | 4.813 | 4.817 |
| Pune | 473 | 5.452 | 5.445 |

### RMSE by distance band (cut points 3 km and 7 km)

| band | orders | rmse | resid_std |
|---|---|---|---|
| short (<3 km) | 950 | 3.591 | 3.593 |
| medium (3–7 km) | 1021 | 4.192 | 4.193 |
| long (>7 km) | 330 | 5.577 | 5.582 |
| distance missing | 91 | 13.769 | 13.831 |

Missing-distance orders (91) are excluded from the bands and shown separately.

The spread of errors **grows** with distance (residual std short 3.59 → long 5.58 min). So the estimate should be shown as a range that widens for longer trips (e.g. ‘45–55 min’ rather than ‘50 min’).

**In business language:** a typical estimate is off by about **3.5 minutes** (MAE), and roughly two thirds of orders land within ±4.9 minutes.

**Limitations:** the model only knows what is recorded at order time, so unrecorded events (traffic jams, restaurant delays beyond the prep estimate) appear as noise; it is least reliable for **distance missing** orders, where the error is largest and a wider range should be shown.

## 8. Artefact

- File: `models/eta_pipeline.joblib` (joblib, compress=3), size **3.5 KB** (< 25 MB).
- SHA-256: `c5379617c8f97a482fe4418b7bc1b1caa16c7a040948058760f4fc4bddda15f3`
- Reload check: predictions for the first 5 test rows = [49.54, 57.06, 58.74, 35.27, 58.47].
- First pipeline step is `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`.
- **Security:** joblib/pickle files can execute arbitrary code when loaded — never load a model file from an untrusted source; verify the SHA-256 above first.
