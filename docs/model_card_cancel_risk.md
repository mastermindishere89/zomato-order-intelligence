# Model card — Cancellation risk

**Artefact:** `models/cancel_pipeline.joblib` (logistic regression, default settings, pipeline starting with `FunctionTransformer(build_features)`), threshold **0.13** in `models/cancel_threshold.json`. Served by `POST /predict/cancel-risk`.

## Intended use
Estimate, at order time, the probability that an order will be cancelled, so operations can send a confirmation message or a human support call to high-risk orders. The decision is advisory; the model never cancels, refuses or delays an order on its own.

## Training data
`data/train.csv`: 9,568 synthetic orders, 6.5% cancelled. Same leak-free features as the ETA model; `refund_issued` and `delivery_time_min` are excluded because they are recorded after the outcome (including them gave a misleading ROC-AUC of 0.998).

## Metrics
| Metric | Value |
|---|---|
| Cross-validated PR-AUC (5-fold, train) | 0.263 ± 0.035 (no-skill = 0.065) |
| Test PR-AUC | 0.339 |
| Threshold | 0.13, chosen on out-of-fold training probabilities by cost (₹120 per missed cancellation, ₹15 per confirmation) |
| Test recall / precision at 0.13 | 0.510 / 0.257 |
| Test cost per 1,000 orders | ₹5,311 (₹7,268 at threshold 0.5; ₹7,876 if nothing is flagged) |

By city at 0.13 (test): TPR Bengaluru 0.42 · Delhi 0.44 · Hyderabad 0.59 · Mumbai 0.62 · Pune 0.49; selection-rate ratio 0.65 (flagged < 0.80; see the Part E fairness section — each city has only 25–41 positive cases).

## Limitations
- A rare event with weak signal: about half of cancellations are missed and three out of four flags are false alarms; the cost-based threshold accepts this deliberately.
- Probabilities are only as good as the 4 months of synthetic training data; new payment methods or cities need retraining.
- A PyTorch network (Part B Stage 3) did not beat this model reliably.

## Ethical considerations
- Cash-on-delivery strongly raises the score; COD customers may be less affluent, so flags must lead to helpful confirmation, never to refusing service or extra charges.
- Selection rates differ by city; per-city thresholds are a possible mitigation (Part E) at the cost of more confirmation calls.
- Humans make every consequential decision; agents can override any flag (oversight policy in Part E).
