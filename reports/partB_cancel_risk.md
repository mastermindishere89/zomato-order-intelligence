# Part B Stage 2 — Cancellation-risk classifier

## 9. Framing and imbalance

Positive class = **cancelled = 1** (the order falls apart before delivery). Prediction is made at order time.

| Set | completed (0) | cancelled (1) | positive rate |
|---|---|---|---|
| Train | 8942 | 626 | 0.0654 |
| Test | 2235 | 157 | 0.0656 |

- 'Never cancelled' dummy classifier accuracy on test: **0.9344**.
- No-skill precision-recall AUC = positive rate = **0.0656** (test).

Accuracy is misleading because a model that never flags anything already scores ~93% while catching zero cancellations; ROC-AUC is inflated by the huge number of easy true negatives. PR-AUC focuses only on how well we find the rare positives and how clean those flags are, so it is the headline metric.

## 10. Leakage audit

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches test ROC-AUC **0.9979** — suspiciously near-perfect.

Both are unavailable at order time: `refund_issued` is set *because* the order was cancelled (in this data every cancelled order has a refund), and `delivery_time_min` only exists once the order is delivered. They are removed; everything below uses the leak-free feature set from Stage 1.

Leakage register additions (order-time view):

| Column | Decision | Reason |
|---|---|---|
| refund_issued | excluded | Recorded after the outcome; near-copy of the label |
| delivery_time_min | excluded | Known only after delivery (and is the Stage 1 target) |
| order_id, customer_id | excluded | Identifiers (as in Stage 1) |
| cancelled | excluded (target) | What we predict |
| prep_time_min | **kept** | Restaurant's prep estimate is available when the order is accepted (same decision as Stage 1) |
| rider_load | **kept** | Known at rider assignment, which happens at order time (same decision as Stage 1) |

## 11. Logistic regression

### Default settings, threshold 0.5

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 2228 | 7 |
| actual 1 (cancelled) | 144 | 13 |

| Metric | Hand (from cells) | Library |
|---|---|---|
| Precision | 0.6500 | 0.6500 |
| Recall | 0.0828 | 0.0828 |
| F1 | 0.1469 | 0.1469 |

Assertion passed: hand-computed precision, recall and F1 equal the library values.

Class prediction vs predicted probability for five test orders — the class is just the probability cut at 0.5, so a 0.3 risk and a 0.01 risk both become '0':

| order_id | actual | P(cancel) | class @0.5 |
|---|---|---|---|
| 100376 | 0 | 0.0195 | 0 |
| 105045 | 0 | 0.2047 | 0 |
| 105272 | 0 | 0.0116 | 0 |
| 104708 | 0 | 0.0072 | 0 |
| 101619 | 1 | 0.5317 | 1 |

### With class_weight='balanced' (weights inversely proportional to class frequency)

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 1656 | 579 |
| actual 1 (cancelled) | 42 | 115 |

| Metric | Hand | Library |
|---|---|---|
| Precision | 0.1657 | 0.1657 |
| Recall | 0.7325 | 0.7325 |
| F1 | 0.2703 | 0.2703 |

Class weights trade precision for a large gain in recall: far more cancellations are caught, at the cost of more false alarms.

## 12. Five approaches, stratified 5-fold CV (shuffle, seed 42, identical folds)

| approach | precision | recall | f1 | pr_auc | pr_auc_std | roc_auc |
|---|---|---|---|---|---|---|
| (a) LR default | 0.5052 | 0.0495 | 0.0896 | 0.2632 | 0.0349 | 0.7795 |
| (c) LR + SMOTE (in-fold) | 0.1566 | 0.6950 | 0.2556 | 0.2506 | 0.0299 | 0.7747 |
| (d) RF class weights | 0.2502 | 0.4058 | 0.3091 | 0.2497 | 0.0364 | 0.7710 |
| (b) LR class weights | 0.1526 | 0.6854 | 0.2495 | 0.2496 | 0.0296 | 0.7769 |
| (e) XGB scale_pos_weight | 0.1820 | 0.5129 | 0.2681 | 0.2391 | 0.0277 | 0.7538 |

SMOTE sits inside an `imblearn.pipeline.Pipeline` (`features → pre → smote → model`), so it is fitted and applied only to the training part of each fold; validation folds and the test set are never oversampled. XGBoost uses `scale_pos_weight = negatives/positives = 14.284`.

**Chosen: (a) LR default** (highest mean CV PR-AUC). The gap to the runner-up ((c) LR + SMOTE (in-fold)) is 0.0126, smaller than one fold standard deviation (0.0349) — effectively a tie; we still pick by the stated criterion.

## 13. Decision tree and pruning

| Tree | depth | leaves | train PR-AUC | test PR-AUC | gap |
|---|---|---|---|---|---|
| Unpruned (Gini) | 22 | 742 | 1.0000 | 0.0780 | 0.9220 |
| Pruned (max_depth=4, min_samples_leaf=50) | 4 | 14 | 0.2033 | 0.2041 | -0.0008 |

The unpruned tree memorises the training set (train PR-AUC ≈ 1) and generalises poorly; pruning shrinks the train–test gap sharply and improves test PR-AUC.

Root Gini by hand: 1 − (p₁² + p₀²) with p₁ = 0.065426 → **0.122291610**; library root impurity **0.122291610**. Assertion (|diff| < 1e-9) passed.

Pruned tree rules:

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour <= -0.76
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour >  -0.76
|   |   |   |   |--- class: 0

```

## 14. Threshold tuning by business cost

Cost = (120 × FN + 15 × FP) / orders × 1000 (INR per 1,000 orders). Swept 0.05–0.95 in 0.01 steps on **out-of-fold training probabilities** of (a) LR default.

Sweep (every 5th threshold shown; full sweep computed in code):

| threshold | cost_per_1000 |
|---|---|
| 0.05 | 6888.59 |
| 0.10 | 5698.68 |
| 0.15 | 5908.76 |
| 0.20 | 6184.68 |
| 0.25 | 6459.03 |
| 0.30 | 6705.16 |
| 0.35 | 6984.22 |
| 0.40 | 7186.45 |
| 0.45 | 7321.28 |
| 0.50 | 7515.68 |
| 0.55 | 7639.53 |
| 0.60 | 7670.88 |
| 0.65 | 7761.81 |
| 0.70 | 7796.30 |
| 0.75 | 7807.27 |
| 0.80 | 7815.11 |
| 0.85 | 7815.11 |
| 0.90 | 7838.63 |
| 0.95 | 7851.17 |

**Chosen threshold = 0.13** (lowest OOF cost 5694.0 INR/1000). Saved to `models/cancel_threshold.json`.

Applied unchanged to the test set:

| threshold | cost_per_1000 | recall | precision |
|---|---|---|---|
| 0.1300 | 5311.4548 | 0.5096 | 0.2572 |
| 0.5000 | 7267.9766 | 0.0828 | 0.6500 |

Confusion matrix at 0.13:

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 2004 | 231 |
| actual 1 (cancelled) | 77 | 80 |

Confusion matrix at 0.50:

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 2228 | 7 |
| actual 1 (cancelled) | 144 | 13 |

For reference, never flagging any order costs 7876.3 INR per 1,000 orders. Because a missed cancellation costs 8× a confirmation call, the optimal threshold is low: it is worth calling many safe orders to catch more cancellations.

## 15. SHAP explanation (XGBoost, tree explainer)

Global importance — top 5 by mean |SHAP| on the test set (log-odds units):

| index | mean_abs_shap |
|---|---|
| num__rider_load | 0.4906 |
| num__distance_km | 0.4857 |
| num__order_value_inr | 0.4808 |
| cat__payment_mode_cod | 0.4148 |
| num__promo_used | 0.2595 |

**Highest risk** — order 106784, P(cancel) = 0.957; base value -0.0011; base + ΣSHAP = 3.096746 vs raw margin 3.096745 (assertion < 1e-4 passed).

| Feature | SHAP (log-odds) | Direction |
|---|---|---|
| num__distance_km | +1.1242 | raises risk |
| cat__payment_mode_cod | +0.6774 | raises risk |
| num__rider_load | +0.4337 | raises risk |

**Median risk** — order 109002, P(cancel) = 0.225; base value -0.0011; base + ΣSHAP = -1.234096 vs raw margin -1.234096 (assertion < 1e-4 passed).

| Feature | SHAP (log-odds) | Direction |
|---|---|---|
| num__rider_load | -0.4625 | lowers risk |
| cat__payment_mode_cod | -0.3868 | lowers risk |
| num__promo_used | +0.1807 | raises risk |

**Lowest risk** — order 104266, P(cancel) = 0.004; base value -0.0011; base + ΣSHAP = -5.546771 vs raw margin -5.546769 (assertion < 1e-4 passed).

| Feature | SHAP (log-odds) | Direction |
|---|---|---|
| num__avg_prep_min | -1.6167 | lowers risk |
| num__rider_load | -1.3435 | lowers risk |
| num__promo_used | -1.0276 | lowers risk |

Plain-language readings for an operations manager:

- *Highest risk* (order 106784, 96% risk): 10.77 km away, rider already holding 4.0 orders, weather unknown, paid by cod, basket INR 1328 — these factors stack up, so call the customer to confirm before dispatching.
- *Median risk* (order 109002, 23% risk): 4.76 km away, rider already holding 1.0 orders, weather rain, paid by upi, basket INR 1033 — an ordinary order; no action needed beyond normal monitoring.
- *Lowest risk* (order 104266, 0% risk): unknown km away, rider already holding 0.0 orders, weather clear, paid by wallet, promo used, basket INR 919 — short, prepaid, low-load order — about as safe as orders get.

## 16. Saved artefacts

- `models/cancel_pipeline.joblib` — (a) LR default, preprocessing + model, first step `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`; 3.6 KB.
- `models/cancel_threshold.json` — threshold 0.13.
- Never load a pickled model from an untrusted source.
