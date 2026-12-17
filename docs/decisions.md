# Decision records

## DR-1 Keep `prep_time_min` and `rider_load` as features
- **Context:** both could be leakage if they were only known after dispatch.
- **Decision:** keep both — the restaurant's preparation estimate is available when the order is accepted, and the dispatcher knows the assigned rider's load at assignment, before the ETA is shown.
- **Consequence:** better accuracy (prep time is the second-strongest correlate); the API requires both inputs, and if the business shows the ETA before rider assignment, both models must be retrained without `rider_load`.

## DR-2 Serve logistic regression for cancellation risk, not XGBoost or the neural network
- **Context:** five approaches were within about one fold standard deviation on PR-AUC; the MLP saved ₹44 per 1,000 orders on test but had lower PR-AUC.
- **Decision:** serve plain logistic regression (highest mean CV PR-AUC) with the cost-optimal threshold 0.13.
- **Consequence:** tiny artefact, fast, explainable coefficients, no PyTorch in the API image; we may leave a small amount of accuracy on the table if richer non-linear features are added later.

## DR-3 Choose the threshold by business cost, not F1 or 0.5
- **Context:** missing a cancellation costs 8× a confirmation call.
- **Decision:** sweep thresholds on out-of-fold training probabilities and pick the cheapest (0.13).
- **Consequence:** many more confirmation contacts (about 130 per 1,000 orders) in exchange for catching about half of all cancellations; the threshold must be re-derived if costs change.

## DR-4 Log no identifiers in prediction logs
- **Context:** monitoring needs latency, prediction and drift aggregates, not individuals.
- **Decision:** each log line holds only timestamp, model version, endpoint, prediction, confidence and latency.
- **Consequence:** low privacy risk; individual predictions cannot be traced back to an order without a separate, pseudonymised join key (not implemented).

## DR-5 Local free models with automatic fallback for the support assistant
- **Context:** no paid APIs allowed; laptops vary.
- **Decision:** Qwen2.5-0.5B-Instruct, all-MiniLM-L6-v2 and ms-marco-MiniLM cross-encoder locally, each falling back to a deterministic stand-in if it cannot load (`ZOMATO_STUB_LLM=1` forces the stub).
- **Consequence:** fully reproducible offline; the 0.5B model is a jumpy safety classifier (many false positives), so the keyword and regex layers remain in front of it.

# Risk register
| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Input drift (new cities, monsoon season) degrades ETA | Medium | High | Weekly PSI/KS checks; retraining rule in Part E | ML engineer |
| Training–serving skew | Low | High | Pipelines embed `build_features`; API-vs-offline equality test in CI | ML engineer |
| Cancel flags lead to unfair treatment of COD customers or certain cities | Medium | Medium | Flags only trigger help; quarterly fairness review; human override | Product + ops |
| Prompt injection or harmful replies from the assistant | Medium | High | Two-level injection guard, harm policy, similarity threshold, output PII masking | Support lead |
| Personal data leaking into logs or tickets | Low | High | Logs without identifiers; output guard masks e-mail, phone and card numbers | Data protection officer |
| Pickled model tampering | Low | High | SHA-256 recorded; load only from the repository's own models/ | ML engineer |
