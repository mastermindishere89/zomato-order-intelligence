"""Release gates. Exit status 0 = all pass, 1 = any gate fails.
Run: PYTHONPATH=. python mlops/pipeline_gates.py [--train data/train.csv] [--min-minority 0.05]
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

EXPECTED_FEATURES = 32      # cancel pipeline after one-hot encoding (linear family, drop="first")


def data_quality_gate(train, cancel, min_minority):
    reasons = []
    X = cancel[:-1].transform(train)
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    if np.isnan(X).any():
        reasons.append(f"{int(np.isnan(X).sum())} missing values remain after imputation")
    if X.shape[1] != EXPECTED_FEATURES:
        reasons.append(f"feature count {X.shape[1]} != expected {EXPECTED_FEATURES}")
    if set(train["cancelled"].unique()) - {0, 1}:
        reasons.append(f"target not binary: values {sorted(train['cancelled'].unique())}")
    names = cancel[:-1].named_steps["pre"].get_feature_names_out()
    const = [names[j] for j in range(X.shape[1]) if np.unique(X[:, j]).size <= 1]
    if const:
        reasons.append(f"constant feature(s): {', '.join(const)}")
    share = train["cancelled"].value_counts(normalize=True).min()
    if share < min_minority:
        reasons.append(f"minority-class share {share:.4f} < {min_minority}")
    return reasons


def model_gate(test, eta, cancel):
    reasons = []
    y = test["delivery_time_min"].values
    rmse = np.sqrt(mean_squared_error(y, eta.predict(test)))
    base = np.sqrt(mean_squared_error(y, np.full_like(y, pd.read_csv("data/train.csv")["delivery_time_min"].mean(), dtype=float)))
    if rmse > 0.7 * base:
        reasons.append(f"ETA RMSE {rmse:.3f} not 30% below baseline {base:.3f}")
    p = cancel.predict_proba(test)[:, 1]
    if np.isnan(p).any():
        reasons.append("cancel probabilities contain NaN")
    else:
        ap, pos = average_precision_score(test["cancelled"], p), test["cancelled"].mean()
        if ap < 2 * pos:
            reasons.append(f"cancel PR-AUC {ap:.4f} < 2 x positive rate {2*pos:.4f}")
    return reasons, rmse, base


def output_gate(test, eta, cancel, thr):
    reasons = []
    labels = (cancel.predict_proba(test)[:, 1] >= thr).astype(int)
    if set(np.unique(labels)) - {0, 1}:
        reasons.append("cancel labels outside {0, 1}")
    e = eta.predict(test)
    if (e <= 0).any():
        reasons.append(f"{int((e <= 0).sum())} non-positive ETA predictions")
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority", type=float, default=0.05)
    a = ap.parse_args()
    eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    thr = json.load(open("models/cancel_threshold.json", encoding="utf-8"))["threshold"]
    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    results = {"data-quality gate": data_quality_gate(train, cancel, a.min_minority)}
    m, rmse, base = model_gate(test, eta, cancel)
    results["model gate"] = m
    results["output gate"] = output_gate(test, eta, cancel, thr)
    print(f"Release gates on train={a.train}, test={a.test} (min minority share {a.min_minority})")
    for g, r in results.items():
        print(f"  {g}: {'PASS' if not r else 'FAIL'}" + "".join(f"\n    - {x}" for x in r))
    ok = all(not r for r in results.values())
    print("RESULT:", "ALL GATES PASSED (exit 0)" if ok else "GATES FAILED (exit 1)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
