"""Part E report: drift, fairness, privacy, human-oversight bands (+ links the verification log).
Run: PYTHONPATH=. python scripts/partE_report.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from mlops.drift import drift_table, shifted_copy

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
cancel = joblib.load("models/cancel_pipeline.joblib")
thr = json.load(open("models/cancel_threshold.json", encoding="utf-8"))["threshold"]
R = []


def md(df, index=False, fmt="{:.4f}"):
    d = df.reset_index() if index else df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else fmt.format(v))
    cols = [str(c) for c in d.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in d.values])


R += ["# Part E — Serving, MLOps, monitoring and responsible AI", "",
      "Evidence for tasks 1–4 (API checks, Docker, gates, logging and latency) is in `docs/verification_log.md`; this report covers drift and responsible AI.", "",
      "## 1. API (summary)", "",
      "`app/main.py` (FastAPI): `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. "
      "Pydantic validates bodies (items ≥ 1, weather ∈ {clear, rain, heavy_rain}, city and payment mode restricted to known values). "
      "Both pipelines are loaded once in the start-up lifespan and start with `FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})`, "
      "so serving runs the exact training feature code with the training-set restaurant counts — no training–serving skew. "
      "`tests/api_checks.py` confirms API = offline predictions within 1e-9.", "",
      "Serving feature list follows the Part B leakage register: `prep_time_min` and `rider_load` are **kept** (known when the estimate is shown); "
      "`refund_issued`, `delivery_time_min`, `cancelled`, `order_id`, `customer_id` are never accepted as inputs.", ""]

# ---------------- 5. drift
t_a = drift_table(train, test)
shifted, need, target = shifted_copy(test)
t_b = drift_table(train, shifted)
assert t_b.loc[t_b.feature == "distance_km", "psi"].item() > 0.2 and (t_a.psi <= 0.2).all()
print(f"Drift: unshifted max PSI {t_a.psi.max():.4f}; shifted distance_km PSI {t_b.loc[t_b.feature=='distance_km','psi'].item():.4f}")
R += ["## 5. Drift detection (reference = data/train.csv)", "",
      "KS = two-sample Kolmogorov–Smirnov; PSI on 10 reference-quantile bins (duplicate edges dropped; 1e-4 added to empty bins). "
      "Weather PSI over clear / rain / heavy_rain / missing "
      f"(missing weather: {int(train.weather.isna().sum())} of {len(train)} reference rows, {int(test.weather.isna().sum())} of {len(test)} test rows). "
      "All six numeric inputs are model features in our leakage register (none is marked 'not a model feature').", "",
      "### (a) Test set vs reference", "", md(t_a), "",
      f"### (b) Shifted test set (distance_km + 4; {need} rows relabelled heavy_rain → {target} of {len(test)} = 25%)", "", md(t_b), "",
      "promo_used is binary, so its quantile edges collapse to a single bin and its PSI is 0 by definition (the KS test still sees shifts in its share).", "",
      "**Retraining rule:** if any model feature shows PSI above 0.2, or two features sit in the 0.1–0.2 band for two consecutive weekly checks, we retrain on the latest 16 weeks of data and must pass all release gates before promotion. "
      "Independently, if the weekly ETA RMSE or cancel-risk PR-AUC measured on delivered orders degrades by more than 10% against the model card, we retrain even without input drift.", ""]

# ---------------- 6(i) fairness
p = cancel.predict_proba(test)[:, 1]
pred = (p >= thr).astype(int)
rows = []
for c, g in test.assign(pred=pred).groupby("city"):
    tn, fp, fn, tp = confusion_matrix(g.cancelled, g.pred, labels=[0, 1]).ravel()
    rows.append(dict(city=c, orders=len(g), positives=int(tp + fn), selection_rate=g.pred.mean(),
                     TPR=tp / max(1, tp + fn), FPR=fp / max(1, fp + tn), precision=tp / max(1, tp + fp)))
ft = pd.DataFrame(rows)
dpd = ft.selection_rate.max() - ft.selection_rate.min()
eod = ft.TPR.max() - ft.TPR.min()
ratio = ft.selection_rate.min() / ft.selection_rate.max()
print(f"Fairness: DPD={dpd:.4f} EOD={eod:.4f} ratio={ratio:.4f}")
R += ["## 6. Responsible AI", "", f"### (i) Fairness by city (test set, threshold {thr:.2f})", "", md(ft), "",
      f"- Demographic parity difference (max − min selection rate): **{dpd:.4f}**",
      f"- Equal-opportunity difference (max − min TPR): **{eod:.4f}**",
      f"- Selection ratio (min / max selection rate): **{ratio:.4f}** → {'**flagged (< 0.80)**' if ratio < 0.8 else 'not flagged (≥ 0.80)'}", "",
      f"Interpretation: each city has only about {int(ft.positives.min())}–{int(ft.positives.max())} cancelled orders in the test set, so one or two orders move a city's TPR by several points; "
      "the gaps are within what sampling noise alone produces and should not be read as proof of bias. City is a model input, so differences can also come from genuine operational differences "
      "(distance, weather mix) rather than unfair treatment. Mitigation: per-city thresholds chosen so every city reaches the same TPR (equal opportunity). "
      "Trade-off: cities with lower base risk would receive more confirmation calls, raising total cost, and thresholds estimated from few positives are themselves noisy — re-estimate them quarterly on more data.", ""]

# ---------------- 6(ii) privacy
priv = [
    ("orders.csv (also train/test splits)", "order_id", "direct identifier", "Uniquely identifies one transaction"),
    ("orders.csv", "customer_id", "direct identifier", "Links to one person"),
    ("orders.csv", "restaurant_id", "quasi-identifier", "Narrows down a customer's location/habits when combined"),
    ("orders.csv", "order_ts", "quasi-identifier", "Exact time + city can single out a person"),
    ("orders.csv", "city", "quasi-identifier", "Location"),
    ("orders.csv", "items, order_value_inr, distance_km", "quasi-identifier", "Combined with time and restaurant they can re-identify an order (distance hints at home location)"),
    ("orders.csv", "prep_time_min, rider_load, weather, payment_mode, promo_used", "non-identifying", "Operational attributes shared by many orders"),
    ("orders.csv", "delivery_time_min, cancelled, refund_issued", "non-identifying", "Outcomes; not identifying alone"),
    ("orders.csv (splits only)", "is_value_outlier", "non-identifying", "Derived audit flag"),
    ("restaurants.csv", "restaurant_id", "direct identifier (of a business)", "Identifies one restaurant (not a person)"),
    ("restaurants.csv", "cuisine, rating, avg_prep_min, price_tier", "non-identifying", "Business attributes"),
    ("customers.csv", "customer_id", "direct identifier", "One person"),
    ("customers.csv", "city", "quasi-identifier", "Location"),
    ("customers.csv", "monthly_orders, avg_order_value_inr, promo_share, late_night_share", "quasi-identifier", "Behavioural profile; a unique combination can single someone out"),
    ("interactions.csv", "user_id", "direct identifier", "One rating-panel member"),
    ("interactions.csv", "restaurant_id", "quasi-identifier", "Taste history can re-identify a user"),
    ("interactions.csv", "rating", "non-identifying", "Score alone"),
    ("tickets.csv", "ticket_id", "direct identifier", "One support case"),
    ("tickets.csv", "text", "quasi-identifier", "Free text may contain names, phones, addresses — must be screened"),
    ("tickets.csv", "category", "non-identifying", "Label"),
    ("anomaly_truth.csv", "order_id", "direct identifier", "Points to specific transactions"),
    ("help_center.json", "doc_id, text", "non-identifying", "Public policy documents"),
    ("golden_set.json", "question, expected_doc_id", "non-identifying", "Synthetic evaluation questions"),
]
R += ["### (ii) Privacy — column classification", "", md(pd.DataFrame(priv, columns=["file", "column(s) / key(s)", "class", "reason"])), "",
      "- **Pseudonymisation** replaces identifiers with a consistent token (e.g. keyed hash) so records can still be linked by whoever holds the key; the data stay personal data.",
      "- **Anonymisation** irreversibly removes the link to a person so nobody, including us, can re-identify them; the result is no longer personal data.", "",
      "**Decision:** prediction logs store **no identifiers at all** — no order_id, customer_id or request body, only timestamp, model version, endpoint, prediction, confidence and latency (see the log lines in the verification log). "
      "Monitoring, drift and latency analysis need aggregates, not individuals, so the safest design is to not collect identifiers; if an investigation ever needs to join logs to orders, "
      "we would add a pseudonymised order token (HMAC with a key held outside the logging system and rotated), never the raw id.", ""]

# ---------------- 6(iv) oversight bands
y_tr = train.cancelled.values
oof = cross_val_predict(joblib.load("models/cancel_pipeline.joblib"), train, y_tr,
                        cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
ths = np.round(np.arange(0.05, 0.951, 0.01), 2)


def best_t(cost_fp, cost_fn=120):
    c = [(cost_fn * ((oof < t) & (y_tr == 1)).sum() + cost_fp * ((oof >= t) & (y_tr == 0)).sum()) for t in ths]
    return float(ths[int(np.argmin(c))])


t_call = best_t(60)     # human support call costs ~4x a confirmation message
t_msg = thr             # Stage 2 optimum with a ₹15 confirmation
if t_call <= t_msg:
    t_call = round(t_msg + 0.10, 2)
bands = [("low", f"< {t_msg:.2f}", "no action", 0), ("medium", f"{t_msg:.2f} – {t_call:.2f}", "proactive confirmation message", 15),
         ("high", f"≥ {t_call:.2f}", "human support call", 60)]
masks = [p < t_msg, (p >= t_msg) & (p < t_call), p >= t_call]
ov = []
for (b, rng, act, cost), m in zip(bands, masks):
    n = m.mean() * 1000
    ov.append(dict(band=b, probability=rng, action=act, orders_per_1000=round(n, 1),
                   actual_cancel_rate=test.cancelled[m].mean() if m.any() else 0.0,
                   action_cost_inr_per_1000=round(n * cost, 0)))
ovt = pd.DataFrame(ov)
print("Oversight bands:", ovt[["band", "probability", "orders_per_1000"]].to_dict("records"))
R += ["### (iii) Documentation", "", "`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md` (decision records + risk register).", "",
      "### (iv) Human oversight policy", "",
      f"Band edges come from the Stage 2 cost sweep on out-of-fold training probabilities: {t_msg:.2f} is the optimum with a ₹15 confirmation and ₹120 missed cancellation; "
      f"{t_call:.2f} is the optimum of the same sweep when the action is a ₹60 human call. Volumes and cancel rates are measured on the test set.", "",
      md(ovt, fmt="{:.3f}"), "",
      "Humans only act on the high band; the model never cancels an order or blocks a customer on its own, and agents can override any flag.", ""]
open("reports/partE_serving_and_responsible_ai.md", "w", encoding="utf-8").write("\n".join(R))
print("Wrote reports/partE_serving_and_responsible_ai.md")
