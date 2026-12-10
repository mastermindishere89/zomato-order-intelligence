"""Part B Stage 2: cancellation-risk classifier (rare event, business costs).
Run: PYTHONPATH=. python scripts/partB_cancel.py
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import SEED, build_features, freq_counts_from, make_pipeline, make_preprocessor

warnings.filterwarnings("ignore")
np.random.seed(SEED)
TARGET = "cancelled"
COST_FN, COST_FP = 120, 15
os.makedirs("models", exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train[TARGET].values, test[TARGET].values
fc = freq_counts_from(train)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
SPW = (y_tr == 0).sum() / (y_tr == 1).sum()
R = []


def md(df, index=False, fmt="{:.4f}"):
    d = df.reset_index() if index else df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: fmt.format(v))
    cols = [str(c) for c in d.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in d.values])


def cm_md(cm):
    return md(pd.DataFrame(cm, index=["actual 0 (completed)", "actual 1 (cancelled)"],
                           columns=["pred 0", "pred 1"]), index=True)


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


# ---------- task 9: framing ----------
pos_rate = y_tr.mean()
dummy_acc = (y_te == 0).mean()
print(f"Train: {np.bincount(y_tr)} Test: {np.bincount(y_te)} | dummy acc={dummy_acc:.4f} no-skill PR-AUC={y_te.mean():.4f}")
R += ["# Part B Stage 2 — Cancellation-risk classifier", "",
      "## 9. Framing and imbalance", "",
      "Positive class = **cancelled = 1** (the order falls apart before delivery). Prediction is made at order time.", "",
      "| Set | completed (0) | cancelled (1) | positive rate |", "|---|---|---|---|",
      f"| Train | {(y_tr==0).sum()} | {(y_tr==1).sum()} | {y_tr.mean():.4f} |",
      f"| Test | {(y_te==0).sum()} | {(y_te==1).sum()} | {y_te.mean():.4f} |", "",
      f"- 'Never cancelled' dummy classifier accuracy on test: **{dummy_acc:.4f}**.",
      f"- No-skill precision-recall AUC = positive rate = **{y_te.mean():.4f}** (test).", "",
      "Accuracy is misleading because a model that never flags anything already scores ~93% while catching zero cancellations; "
      "ROC-AUC is inflated by the huge number of easy true negatives. "
      "PR-AUC focuses only on how well we find the rare positives and how clean those flags are, so it is the headline metric.", ""]

# ---------- task 10: leakage demo ----------
pre_l = make_preprocessor(linear=True)
Ftr, Fte = build_features(train, fc), build_features(test, fc)
Xl_tr = pre_l.fit_transform(Ftr)
Xl_te = pre_l.transform(Fte)
sc = StandardScaler().fit(train[["refund_issued", "delivery_time_min"]])
leak_tr = np.column_stack([Xl_tr, sc.transform(train[["refund_issued", "delivery_time_min"]])])
leak_te = np.column_stack([Xl_te, sc.transform(test[["refund_issued", "delivery_time_min"]])])
leak_auc = roc_auc_score(y_te, LogisticRegression(max_iter=2000).fit(leak_tr, y_tr).predict_proba(leak_te)[:, 1])
print(f"Leaky logistic ROC-AUC (test) = {leak_auc:.4f}")
R += ["## 10. Leakage audit", "",
      f"A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches test ROC-AUC **{leak_auc:.4f}** — suspiciously near-perfect.", "",
      "Both are unavailable at order time: `refund_issued` is set *because* the order was cancelled (in this data every cancelled order has a refund), "
      "and `delivery_time_min` only exists once the order is delivered. They are removed; everything below uses the leak-free feature set from Stage 1.", "",
      "Leakage register additions (order-time view):", "",
      "| Column | Decision | Reason |", "|---|---|---|",
      "| refund_issued | excluded | Recorded after the outcome; near-copy of the label |",
      "| delivery_time_min | excluded | Known only after delivery (and is the Stage 1 target) |",
      "| order_id, customer_id | excluded | Identifiers (as in Stage 1) |",
      "| cancelled | excluded (target) | What we predict |",
      "| prep_time_min | **kept** | Restaurant's prep estimate is available when the order is accepted (same decision as Stage 1) |",
      "| rider_load | **kept** | Known at rider assignment, which happens at order time (same decision as Stage 1) |", ""]

# ---------- task 11: logistic regression ----------
def lr_report(model, name):
    p = make_pipeline(model, fc, linear=True).fit(train, y_tr)
    prob = p.predict_proba(test)[:, 1]
    pred = p.predict(test)
    cm = confusion_matrix(y_te, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    hp = tp / (tp + fp) if tp + fp else 0.0
    hr = tp / (tp + fn)
    hf = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
    lp, lr_, lf = (precision_score(y_te, pred, zero_division=0), recall_score(y_te, pred), f1_score(y_te, pred))
    assert abs(hp - lp) < 1e-12 and abs(hr - lr_) < 1e-12 and abs(hf - lf) < 1e-12
    print(f"{name}: P={lp:.4f} R={lr_:.4f} F1={lf:.4f} (hand-computed values match library)")
    return p, prob, pred, cm, (hp, hr, hf), (lp, lr_, lf)

lr0, prob0, pred0, cm0, h0, l0 = lr_report(LogisticRegression(max_iter=2000), "LR default")
lrw, probw, predw, cmw, hw, lw = lr_report(LogisticRegression(max_iter=2000, class_weight="balanced"), "LR balanced")
five = pd.DataFrame({"order_id": test.order_id.values[:5], "actual": y_te[:5],
                     "P(cancel)": prob0[:5], "class @0.5": pred0[:5]})
R += ["## 11. Logistic regression", "", "### Default settings, threshold 0.5", "", cm_md(cm0), "",
      "| Metric | Hand (from cells) | Library |", "|---|---|---|",
      f"| Precision | {h0[0]:.4f} | {l0[0]:.4f} |", f"| Recall | {h0[1]:.4f} | {l0[1]:.4f} |", f"| F1 | {h0[2]:.4f} | {l0[2]:.4f} |", "",
      "Assertion passed: hand-computed precision, recall and F1 equal the library values.", "",
      "Class prediction vs predicted probability for five test orders — the class is just the probability cut at 0.5, so a 0.3 risk and a 0.01 risk both become '0':", "",
      md(five), "",
      "### With class_weight='balanced' (weights inversely proportional to class frequency)", "", cm_md(cmw), "",
      "| Metric | Hand | Library |", "|---|---|---|",
      f"| Precision | {hw[0]:.4f} | {lw[0]:.4f} |", f"| Recall | {hw[1]:.4f} | {lw[1]:.4f} |", f"| F1 | {hw[2]:.4f} | {lw[2]:.4f} |", "",
      "Class weights trade precision for a large gain in recall: far more cancellations are caught, at the cost of more false alarms.", ""]

# ---------- task 12: five approaches ----------
def imb(model, linear, smote=False):
    steps = [("features", FunctionTransformer(build_features, kw_args={"freq_counts": fc})),
             ("pre", make_preprocessor(linear))]
    if smote:
        steps.append(("smote", SMOTE(random_state=SEED)))   # runs only on the training folds
    return ImbPipeline(steps + [("model", model)])

approaches = {
    "(a) LR default": lambda: imb(LogisticRegression(max_iter=2000), True),
    "(b) LR class weights": lambda: imb(LogisticRegression(max_iter=2000, class_weight="balanced"), True),
    "(c) LR + SMOTE (in-fold)": lambda: imb(LogisticRegression(max_iter=2000), True, smote=True),
    "(d) RF class weights": lambda: imb(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                                               random_state=SEED, n_jobs=-1), False),
    "(e) XGB scale_pos_weight": lambda: imb(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                                          scale_pos_weight=SPW, random_state=SEED, n_jobs=-1,
                                                          eval_metric="logloss"), False),
}
rows = []
for name, f in approaches.items():
    s = cross_validate(f(), train, y_tr, cv=skf, n_jobs=1,
                       scoring=["precision", "recall", "f1", "average_precision", "roc_auc"])
    rows.append(dict(approach=name, precision=s["test_precision"].mean(), recall=s["test_recall"].mean(),
                     f1=s["test_f1"].mean(), pr_auc=s["test_average_precision"].mean(),
                     pr_auc_std=s["test_average_precision"].std(), roc_auc=s["test_roc_auc"].mean()))
    print(f"{name:<26} PR-AUC={rows[-1]['pr_auc']:.4f} ± {rows[-1]['pr_auc_std']:.4f}")
cmp_ = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
best_name = cmp_.iloc[0].approach
gap = cmp_.iloc[0].pr_auc - cmp_.iloc[1].pr_auc
tie = gap < cmp_.iloc[0].pr_auc_std
print(f"Best by CV PR-AUC: {best_name} (gap to 2nd {gap:.4f}; near-tie={tie})")
R += ["## 12. Five approaches, stratified 5-fold CV (shuffle, seed 42, identical folds)", "",
      md(cmp_), "",
      "SMOTE sits inside an `imblearn.pipeline.Pipeline` (`features → pre → smote → model`), so it is fitted and applied only to the training part of each fold; "
      "validation folds and the test set are never oversampled. XGBoost uses `scale_pos_weight = negatives/positives = "
      f"{SPW:.3f}`.", "",
      f"**Chosen: {best_name}** (highest mean CV PR-AUC). "
      + (f"The gap to the runner-up ({cmp_.iloc[1].approach}) is {gap:.4f}, smaller than one fold standard deviation "
         f"({cmp_.iloc[0].pr_auc_std:.4f}) — effectively a tie; we still pick by the stated criterion." if tie
         else f"It leads the runner-up by {gap:.4f}, more than one fold standard deviation."), ""]

# ---------- task 13: decision tree + pruning ----------
pre_t = make_preprocessor(linear=False)
Xt_tr = pre_t.fit_transform(Ftr)
Xt_te = pre_t.transform(Fte)
tnames = list(pre_t.get_feature_names_out())
full = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xt_tr, y_tr)
pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=SEED).fit(Xt_tr, y_tr)
ap = lambda m, X, y: average_precision_score(y, m.predict_proba(X)[:, 1])
tr_full, te_full, tr_pr, te_pr = ap(full, Xt_tr, y_tr), ap(full, Xt_te, y_te), ap(pruned, Xt_tr, y_tr), ap(pruned, Xt_te, y_te)
p1 = y_tr.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
assert abs(gini_hand - pruned.tree_.impurity[0]) < 1e-9
print(f"Tree full train/test PR-AUC {tr_full:.4f}/{te_full:.4f}; pruned {tr_pr:.4f}/{te_pr:.4f}; root Gini hand={gini_hand:.6f} lib={pruned.tree_.impurity[0]:.6f}")
R += ["## 13. Decision tree and pruning", "",
      "| Tree | depth | leaves | train PR-AUC | test PR-AUC | gap |", "|---|---|---|---|---|---|",
      f"| Unpruned (Gini) | {full.get_depth()} | {full.get_n_leaves()} | {tr_full:.4f} | {te_full:.4f} | {tr_full-te_full:.4f} |",
      f"| Pruned (max_depth=4, min_samples_leaf=50) | {pruned.get_depth()} | {pruned.get_n_leaves()} | {tr_pr:.4f} | {te_pr:.4f} | {tr_pr-te_pr:.4f} |", "",
      "The unpruned tree memorises the training set (train PR-AUC ≈ 1) and generalises poorly; pruning shrinks the train–test gap sharply and improves test PR-AUC.", "",
      f"Root Gini by hand: 1 − (p₁² + p₀²) with p₁ = {p1:.6f} → **{gini_hand:.9f}**; library root impurity **{pruned.tree_.impurity[0]:.9f}**. Assertion (|diff| < 1e-9) passed.", "",
      "Pruned tree rules:", "", "```", export_text(pruned, feature_names=tnames, max_depth=4), "```", ""]

# ---------- task 14: threshold by cost ----------
best_pipe = approaches[best_name]
oof = cross_val_predict(best_pipe(), train, y_tr, cv=skf, method="predict_proba")[:, 1]
ths = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = pd.DataFrame({"threshold": ths, "cost_per_1000": [cost_per_1000(y_tr, (oof >= t).astype(int)) for t in ths]})
t_best = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
final = best_pipe().fit(train, y_tr)
p_te = final.predict_proba(test)[:, 1]
def at(t):
    pr = (p_te >= t).astype(int)
    return dict(threshold=t, cost_per_1000=cost_per_1000(y_te, pr), recall=recall_score(y_te, pr),
                precision=precision_score(y_te, pr, zero_division=0)), confusion_matrix(y_te, pr, labels=[0, 1])
m_best, cm_best = at(t_best)
m_half, cm_half = at(0.5)
never = cost_per_1000(y_te, np.zeros_like(y_te))
print(f"Cost-optimal threshold (train OOF) = {t_best:.2f}; test cost/1000 = {m_best['cost_per_1000']:.1f} vs {m_half['cost_per_1000']:.1f} at 0.5 (never-flag {never:.1f})")
json.dump({"model": best_name, "threshold": t_best, "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP,
           "chosen_on": "training out-of-fold probabilities (stratified 5-fold, seed 42)"},
          open("models/cancel_threshold.json", "w", encoding="utf-8"), indent=1)
R += ["## 14. Threshold tuning by business cost", "",
      f"Cost = (120 × FN + 15 × FP) / orders × 1000 (INR per 1,000 orders). Swept 0.05–0.95 in 0.01 steps on **out-of-fold training probabilities** of {best_name}.", "",
      "Sweep (every 5th threshold shown; full sweep computed in code):", "", md(sweep.iloc[::5], fmt="{:.2f}"), "",
      f"**Chosen threshold = {t_best:.2f}** (lowest OOF cost {sweep.cost_per_1000.min():.1f} INR/1000). Saved to `models/cancel_threshold.json`.", "",
      "Applied unchanged to the test set:", "",
      md(pd.DataFrame([m_best, m_half]), fmt="{:.4f}"), "",
      f"Confusion matrix at {t_best:.2f}:", "", cm_md(cm_best), "", "Confusion matrix at 0.50:", "", cm_md(cm_half), "",
      f"For reference, never flagging any order costs {never:.1f} INR per 1,000 orders. Because a missed cancellation costs 8× a confirmation call, the optimal threshold is low: it is worth calling many safe orders to catch more cancellations.", ""]

# ---------- task 15: SHAP on XGBoost ----------
xgb = approaches["(e) XGB scale_pos_weight"]().fit(train, y_tr)
Xs_te = xgb[:-1].transform(test)
xnames = list(xgb.named_steps["pre"].get_feature_names_out())
booster = xgb.named_steps["model"]
expl = shap.TreeExplainer(booster)
sv = expl.shap_values(Xs_te)
base = float(np.ravel(expl.expected_value)[0])
margin = booster.predict(Xs_te, output_margin=True)
glob = pd.Series(np.abs(sv).mean(axis=0), index=xnames).sort_values(ascending=False).head(5)
risk = booster.predict_proba(Xs_te)[:, 1]
order = np.argsort(risk)
picks = {"highest risk": order[-1], "median risk": order[len(order) // 2], "lowest risk": order[0]}
R += ["## 15. SHAP explanation (XGBoost, tree explainer)", "",
      "Global importance — top 5 by mean |SHAP| on the test set (log-odds units):", "",
      md(glob.rename("mean_abs_shap").to_frame(), True), ""]
plain = []
for label, i in picks.items():
    s = sv[i]
    assert abs(base + s.sum() - margin[i]) < 1e-4
    top = pd.Series(s, index=xnames).reindex(pd.Series(np.abs(s), index=xnames).sort_values(ascending=False).index).head(3)
    R += [f"**{label.capitalize()}** — order {test.order_id.values[i]}, P(cancel) = {risk[i]:.3f}; base value {base:.4f}; "
          f"base + ΣSHAP = {base + s.sum():.6f} vs raw margin {margin[i]:.6f} (assertion < 1e-4 passed).", "",
          "| Feature | SHAP (log-odds) | Direction |", "|---|---|---|"]
    R += [f"| {n} | {v:+.4f} | {'raises' if v > 0 else 'lowers'} risk |" for n, v in top.items()] + [""]
    row = test.iloc[i]
    plain.append((label, row, risk[i]))
    print(f"SHAP additivity OK for {label} order {row.order_id}")
R += ["Plain-language readings for an operations manager:", ""]
for label, row, p in plain:
    R.append(f"- *{label.capitalize()}* (order {row.order_id}, {p:.0%} risk): {row.distance_km if pd.notna(row.distance_km) else 'unknown'} km away, "
             f"rider already holding {row.rider_load if pd.notna(row.rider_load) else 'unknown'} orders, weather {row.weather if pd.notna(row.weather) else 'unknown'}, "
             f"paid by {row.payment_mode}{', promo used' if row.promo_used else ''}, basket INR {row.order_value_inr:.0f} — "
             + ("these factors stack up, so call the customer to confirm before dispatching." if label == "highest risk"
                else "an ordinary order; no action needed beyond normal monitoring." if label == "median risk"
                else "short, prepaid, low-load order — about as safe as orders get."))
R.append("")

# ---------- task 16: save ----------
path = "models/cancel_pipeline.joblib"
joblib.dump(final, path, compress=3)
size_kb = os.path.getsize(path) / 1e3
assert size_kb < 25_000 and type(final.steps[0][1]).__name__ == "FunctionTransformer"
print(f"Saved {path} ({best_name}, {size_kb:.1f} KB) and models/cancel_threshold.json (threshold {t_best:.2f})")
R += ["## 16. Saved artefacts", "",
      f"- `{path}` — {best_name}, preprocessing + model, first step `FunctionTransformer(build_features, kw_args={{\"freq_counts\": ...}})`; {size_kb:.1f} KB.",
      f"- `models/cancel_threshold.json` — threshold {t_best:.2f}.",
      "- Never load a pickled model from an untrusted source.", ""]
open("reports/partB_cancel_risk.md", "w", encoding="utf-8").write("\n".join(R))
print("Wrote reports/partB_cancel_risk.md")
