# Model card — Delivery-time estimate (ETA)

**Artefact:** `models/eta_pipeline.joblib` (Lasso regression, alpha ≈ 0.0081, inside a scikit-learn pipeline whose first step is `FunctionTransformer(build_features)`). Served by `POST /predict/eta`.

## Intended use
Show customers an estimated delivery time, in minutes, at the moment an order is placed. Intended for the customer-facing estimate and for operations dashboards. **Not** intended for rider pay, rider performance reviews or penalties.

## Training data
`data/train.csv`: 9,568 synthetic orders (Jan–Apr 2026, five cities) from the Part A cleaning and stratified 80/20 split (seed 42). Inputs: restaurant (joined attributes and frequency), order time (hour, peak flag, sine/cosine), city, items, order value, distance, the restaurant's prep-time estimate, rider load, weather, payment mode, promo. Missing values are imputed with training medians/mode inside the pipeline.

## Metrics (test set, 2,392 orders, evaluated once)
| Metric | Value |
|---|---|
| Baseline RMSE (predict training mean) | 14.750 min |
| RMSE | **4.912 min** (66.7% below baseline; target ≥ 30%) |
| MAE | 3.540 min |
| R² | 0.889 |

By segment (RMSE, minutes): Bengaluru 4.68 · Delhi 4.67 · Hyderabad 4.92 · Mumbai 4.81 · Pune 5.45; short < 3 km 3.59 · medium 3–7 km 4.19 · long > 7 km 5.58 · **distance missing 13.77** (91 orders).

## Limitations
- Errors grow with distance; the estimate should be shown as a range that widens for long trips.
- Orders with a missing distance are far less accurate (RMSE ≈ 14 min) because distance is the strongest input; the API therefore requires distance.
- Unrecorded events (traffic, restaurant delays beyond the prep estimate) appear as noise. Trained on four months of synthetic data; seasonality, festivals and new cities are not represented.
- Relies on `prep_time_min` and `rider_load` being available at order time (see leakage register).

## Ethical considerations
- An optimistic ETA shifts blame to riders when orders are "late"; the estimate must not be used to rate or penalise riders.
- Pune has the highest error; persistent city gaps should be monitored so some customers are not systematically misinformed.
- No personal data is used as a feature; prediction logs store no identifiers.
