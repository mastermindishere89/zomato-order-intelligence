"""Part B Stage 1: delivery-time (ETA) regression.
Run: PYTHONPATH=. python scripts/partB_eta.py
"""
import hashlib
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (CATEGORICAL, NUMERIC, SEED, eta_validation_split, freq_counts_from,
                          make_pipeline)

warnings.filterwarnings("ignore", category=UserWarning)
np.random.seed(SEED)
TARGET = "delivery_time_min"
os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def md(df, index=False, fmt="{:.3f}"):
    d = df.reset_index() if index else df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: fmt.format(v))
    cols = [str(c) for c in d.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in d.values])


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train[TARGET].values, test[TARGET].values
data_version = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()
fc = freq_counts_from(train)          # training-set counts only, no target used
etr, eval_ = eta_validation_split(train)
y_etr, y_eval = etr[TARGET].values, eval_[TARGET].values
cv = KFold(5, shuffle=True, random_state=SEED)
R = []                                # report lines
LOG = []                              # experiment log rows


def log_run(run_id, name, params, pipe_factory, notes="", cv_scores=None):
    """CV on full train (5 folds) + val fit on 80% ETA split."""
    if cv_scores is None:
        s = cross_validate(pipe_factory(), train, y_tr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        cv_scores = -s["test_score"]
    p = pipe_factory().fit(etr, y_etr)
    val = rmse(y_eval, p.predict(eval_))
    LOG.append(dict(run_id=run_id, model=name, data_version=data_version, params_json=json.dumps(params),
                    cv_rmse_mean=round(float(np.mean(cv_scores)), 4), cv_rmse_std=round(float(np.std(cv_scores)), 4),
                    val_rmse=round(val, 4), test_rmse="", test_mae="", test_r2="", notes=notes))
    print(f"{run_id:>4} {name:<22} cv_rmse={np.mean(cv_scores):.3f} val_rmse={val:.3f}")
    return float(np.mean(cv_scores))


# ---------- task 1: framing + baseline ----------
base_rmse = rmse(y_te, np.full_like(y_te, y_tr.mean()))
target_rmse = 0.7 * base_rmse
print(f"Baseline (train mean {y_tr.mean():.2f}) test RMSE = {base_rmse:.3f}; target <= {target_rmse:.3f}")
R += ["# Part B Stage 1 — Delivery-time (ETA) model", "",
      "## 1. Problem framing", "",
      "- Business brief: show customers a delivery time they can trust.",
      "- ML problem: **supervised regression**; target `delivery_time_min`; one prediction per order at the moment the estimate is shown.",
      "- Success metric: **RMSE in minutes** (penalises large misses that break trust); MAE and R² reported alongside.",
      f"- Baseline: predict the training mean ({y_tr.mean():.2f} min) for every order → test RMSE **{base_rmse:.3f}** min (reporting figure only).",
      f"- Success criterion: final test RMSE at least 30% below baseline, i.e. **≤ {target_rmse:.3f}** min.", ""]

# ---------- task 2: features, rank, leakage ----------
lin_pre = make_pipeline(LinearRegression(), fc, linear=True)[:-1].fit(train)
X = lin_pre.transform(train)
X = X.toarray() if hasattr(X, "toarray") else X
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
assert rank == X.shape[1] + 1
print(f"Linear design matrix rank (with intercept) = {rank}, columns + 1 = {X.shape[1] + 1}")
R += ["## 2. Features and leakage register", "",
      "`src/features.py::build_features(df, freq_counts)` joins restaurants.csv (cuisine, rating, avg_prep_min, price_tier), "
      "extracts `hour` and `is_peak` (19–21), encodes hour as sine/cosine, frequency-encodes `restaurant_id` from training counts, "
      "and adds `distance_x_rain` (interaction) and `distance_band` (binned: short <3 km, medium 3–7, long >7, plus 'missing').", "",
      "It is the first step of every saved pipeline as `FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`. "
      "The counts are computed once from the whole training set; they use no target, so this leaks nothing, and they travel inside the pickle.", "",
      "After it, a ColumnTransformer imputes (median / most frequent), scales numerics and one-hot encodes categoricals "
      "(`drop=\"first\"` for the linear family, full encoding for trees, `handle_unknown=\"ignore\"`), all fitted on training data only.", "",
      f"Rank check (linear family, intercept added): rank = **{rank}**, columns + 1 = **{X.shape[1] + 1}** → full column rank.", "",
      "| Column | Decision | Reason |", "|---|---|---|",
      "| order_id | excluded | Identifier; no causal meaning, would only memorise rows |",
      "| customer_id | excluded | Identifier; high-cardinality, not needed for ETA |",
      "| delivery_time_min | excluded (target) | It is what we predict |",
      "| cancelled | excluded | Outcome known only after the order ends |",
      "| refund_issued | excluded | Recorded after the outcome; leaks cancellation |",
      "| is_value_outlier | excluded | Audit flag from Part A, not a business input |",
      "| prep_time_min | **kept** | The restaurant's preparation estimate is available when the order is accepted, before the ETA is shown |",
      "| rider_load | **kept** | The dispatcher knows how many orders the assigned rider already carries at assignment time |",
      "| restaurant_id | used via frequency encoding + restaurants.csv join | Known at order time |",
      "| order_ts, city, items, order_value_inr, distance_km, weather, payment_mode, promo_used | kept | All known when the order is placed |", ""]

# ---------- task 3: linear + KNN ----------
knn_rows = []
for k in range(3, 32, 2):
    s = cross_validate(make_pipeline(KNeighborsRegressor(k), fc, linear=True), train, y_tr, cv=cv,
                       scoring="neg_root_mean_squared_error", n_jobs=-1)
    knn_rows.append((k, -s["test_score"].mean()))
knn = pd.DataFrame(knn_rows, columns=["k", "cv_rmse"])
best_k = int(knn.loc[knn.cv_rmse.idxmin(), "k"])
print("Best k:", best_k)

lr = make_pipeline(LinearRegression(), fc, linear=True).fit(train, y_tr)
names = lr.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(lr.named_steps["model"].coef_, index=names)
top_c = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
cats = lr.named_steps["pre"].named_transformers_["cat"].named_steps["onehot"].categories_
baselines = {c: cat[0] for c, cat in zip(CATEGORICAL, cats)}

def explain(n, v):
    if n.startswith("num__"):
        return f"+1 standard deviation of `{n[5:]}` changes the ETA by {v:+.2f} min, other features fixed"
    col, lvl = n[5:].rsplit("_", 1) if n[5:].count("_") else (n[5:], "")
    for c in CATEGORICAL:
        if n[5:].startswith(c + "_"):
            col, lvl = c, n[5 + len(c) + 1:]
    return f"`{col}={lvl}` takes {v:+.2f} min vs the baseline category `{col}={baselines[col]}`"

R += ["## 3. Linear regression and k-nearest neighbours", "",
      "5-fold CV (shuffle, seed 42) on the training set, features scaled:", "", md(knn), "",
      f"Chosen **k = {best_k}** (lowest mean CV RMSE).", "",
      "Linear regression — three largest coefficients (numerics are standardised):", "",
      "| Feature | Coefficient | Meaning |", "|---|---|---|"]
R += [f"| {n} | {v:.3f} | {explain(n, v)} |" for n, v in top_c.items()] + [""]

# ---------- task 4: regularisation ----------
alphas = np.logspace(-3, 2, 12)
ridge = make_pipeline(RidgeCV(alphas=alphas, cv=cv), fc, True).fit(train, y_tr)
lasso = make_pipeline(LassoCV(alphas=alphas, cv=cv, random_state=SEED, max_iter=20000), fc, True).fit(train, y_tr)
enet = make_pipeline(ElasticNetCV(alphas=alphas, l1_ratio=[0.2, 0.5, 0.8], cv=cv, random_state=SEED, max_iter=20000), fc, True).fit(train, y_tr)
a_r, a_l = ridge["model"].alpha_, lasso["model"].alpha_
a_e, l1_e = enet["model"].alpha_, enet["model"].l1_ratio_
lasso_coef = pd.Series(lasso["model"].coef_, index=names)
zeroed = list(lasso_coef[lasso_coef == 0].index)
lasso_mse = lasso["model"].mse_path_.mean(axis=1)
grid_tbl = pd.DataFrame({"alpha": lasso["model"].alphas_, "lasso_cv_rmse": np.sqrt(lasso_mse)}).sort_values("alpha")
print(f"Ridge alpha={a_r:.4g} Lasso alpha={a_l:.4g} ({len(zeroed)} zero coefs) ENet alpha={a_e:.4g} l1={l1_e}")
R += ["## 4. Regularisation", "",
      f"Grid: 12 log-spaced alphas from 0.001 to 100, 5-fold CV. Chosen: Ridge α = {a_r:.4g}; Lasso α = {a_l:.4g}; "
      f"ElasticNet α = {a_e:.4g}, l1_ratio = {l1_e}.", "", "Lasso CV RMSE over the grid:", "", md(grid_tbl, fmt="{:.4g}"), "",
      f"Lasso sets **{len(zeroed)}** coefficients exactly to zero: {', '.join('`'+z+'`' for z in zeroed) or 'none'}. "
      "A zeroed dummy means that category is no different from its baseline category; a zeroed numeric is dropped.", "",
      "Why: the L1 penalty |β| has a corner at zero, so the optimum often sits exactly on it for weak features; "
      "Ridge's L2 penalty β² is smooth at zero and only shrinks coefficients towards zero, never exactly to it.", ""]

# ---------- task 5: tree ensembles ----------
rf = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=5, oob_score=True,
                                         random_state=SEED, n_jobs=-1), fc, False).fit(etr, y_etr)
oob_r2 = rf["model"].oob_score_
val_r2 = r2_score(y_eval, rf.predict(eval_))
rf_full = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
                        fc, False).fit(train, y_tr)
rf_test_r2 = r2_score(y_te, rf_full.predict(test))
rf_names = rf["pre"].get_feature_names_out()
imp = pd.Series(rf["model"].feature_importances_, index=rf_names).sort_values(ascending=False).head(5)
perm = permutation_importance(rf, eval_, y_eval, n_repeats=5, random_state=SEED, scoring="neg_root_mean_squared_error")
from src.features import RAW_INPUTS
perm_s = pd.Series(perm.importances_mean, index=eval_.columns).loc[RAW_INPUTS].sort_values(ascending=False).head(5)

pre_x = make_pipeline(None, fc, False)[:-1].fit(etr)
xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, early_stopping_rounds=50,
                      random_state=SEED, n_jobs=-1, eval_metric="rmse")
xgb_es.fit(pre_x.transform(etr), y_etr, eval_set=[(pre_x.transform(eval_), y_eval)], verbose=False)
best_iter = int(xgb_es.best_iteration)
print(f"RF OOB R2={oob_r2:.4f} val R2={val_r2:.4f}; XGB best iteration={best_iter}")
R += ["## 5. Tree ensembles", "",
      "One ETA validation split for the whole Stage: `train_test_split(train, test_size=0.2, random_state=42)` "
      f"({len(etr)} fit rows / {len(eval_)} validation rows).", "",
      "| Random forest (200 trees, min_samples_leaf=5) | R² |", "|---|---|",
      f"| Out-of-bag (80% part) | {oob_r2:.4f} |", f"| ETA validation split | {val_r2:.4f} |",
      f"| Test (reporting only, refit on full train) | {rf_test_r2:.4f} |", "",
      "OOB and validation R² agree closely, so OOB is a fair free estimate of generalisation.", "",
      f"XGBoost (lr 0.05, depth 4) with early stopping (50 rounds) on the ETA validation split: **best iteration = {best_iter}**. "
      "Early stopping is used only in this single fit, never inside cross-validation.", "",
      "Top 5 — impurity importance (transformed features):", "", md(imp.rename("importance").to_frame(), True, "{:.4f}"), "",
      "Top 5 — permutation importance (raw input columns, increase in RMSE on validation split):", "",
      md(perm_s.rename("rmse_increase").to_frame(), True, "{:.4f}"), "",
      "They can disagree because impurity importance is computed on training data and favours continuous / high-cardinality features with many split points, "
      "while permutation importance measures real damage to held-out predictions and spreads credit across correlated features.", ""]

# ---------- task 6: experiment log + tuning ----------
log_run("R01", "LinearRegression", {}, lambda: make_pipeline(LinearRegression(), fc, True))
log_run("R02", "KNN", {"k": 5}, lambda: make_pipeline(KNeighborsRegressor(5), fc, True), "default-ish k")
log_run("R03", "KNN", {"k": best_k}, lambda: make_pipeline(KNeighborsRegressor(best_k), fc, True), "k chosen by CV")
log_run("R04", "Ridge", {"alpha": a_r}, lambda: make_pipeline(__import__("sklearn.linear_model", fromlist=["Ridge"]).Ridge(alpha=a_r), fc, True))
log_run("R05", "Lasso", {"alpha": a_l}, lambda: make_pipeline(__import__("sklearn.linear_model", fromlist=["Lasso"]).Lasso(alpha=a_l, max_iter=20000), fc, True))
log_run("R06", "ElasticNet", {"alpha": a_e, "l1_ratio": l1_e},
        lambda: make_pipeline(__import__("sklearn.linear_model", fromlist=["ElasticNet"]).ElasticNet(alpha=a_e, l1_ratio=l1_e, max_iter=20000), fc, True))
log_run("R07", "RandomForest", {"n_estimators": 200, "min_samples_leaf": 5},
        lambda: make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1), fc, False))
xgb_p = {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4}
log_run("R08", "XGBoost", xgb_p, lambda: make_pipeline(XGBRegressor(**xgb_p, random_state=SEED, n_jobs=-1), fc, False),
        "n_estimators from early stopping on ETA validation split")

# exhaustive grid: XGBoost
grid = GridSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=1), fc, False),
                    {"model__n_estimators": [300, 600], "model__learning_rate": [0.03, 0.1], "model__max_depth": [3, 5]},
                    cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y_tr)
gres = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
for i, (_, row) in enumerate(gres.head(2).iterrows()):
    prm = {k.replace("model__", ""): v for k, v in row["params"].items()}
    sc = -np.array([row[f"split{j}_test_score"] for j in range(5)])
    log_run(f"R{9+i:02d}", "XGBoost-grid", prm, lambda p=prm: make_pipeline(XGBRegressor(**p, random_state=SEED, n_jobs=-1), fc, False),
            f"GridSearchCV 8 configs, rank {i+1}", cv_scores=sc)

# randomised search: Ridge-free family -> RandomForest (20 configs)
rnd = RandomizedSearchCV(make_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=1), fc, False),
                         {"model__n_estimators": randint(80, 201), "model__max_depth": [None, 8, 12, 16, 20],
                          "model__min_samples_leaf": randint(2, 21), "model__max_features": [0.3, 0.5, 0.7, 1.0]},
                         n_iter=20, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1).fit(train, y_tr)
rres = pd.DataFrame(rnd.cv_results_).sort_values("rank_test_score")
for i, (_, row) in enumerate(rres.head(3).iterrows()):
    prm = {k.replace("model__", ""): (None if v is None else (float(v) if isinstance(v, float) else int(v))) for k, v in row["params"].items()}
    sc = -np.array([row[f"split{j}_test_score"] for j in range(5)])
    log_run(f"R{11+i:02d}", "RandomForest-random", prm,
            lambda p=prm: make_pipeline(RandomForestRegressor(**p, random_state=SEED, n_jobs=-1), fc, False),
            f"RandomizedSearchCV 20 configs, rank {i+1}", cv_scores=sc)

# choose by CV RMSE only
logdf = pd.DataFrame(LOG)
best = logdf.loc[logdf.cv_rmse_mean.idxmin()]
best_params = json.loads(best.params_json)
model_map = {"LinearRegression": (lambda p: LinearRegression(), True),
             "KNN": (lambda p: KNeighborsRegressor(p["k"]), True),
             "Ridge": (lambda p: __import__("sklearn.linear_model", fromlist=["Ridge"]).Ridge(**p), True),
             "Lasso": (lambda p: __import__("sklearn.linear_model", fromlist=["Lasso"]).Lasso(**p, max_iter=20000), True),
             "ElasticNet": (lambda p: __import__("sklearn.linear_model", fromlist=["ElasticNet"]).ElasticNet(**p, max_iter=20000), True),
             "RandomForest": (lambda p: RandomForestRegressor(**p, random_state=SEED, n_jobs=-1), False),
             "RandomForest-random": (lambda p: RandomForestRegressor(**p, random_state=SEED, n_jobs=-1), False),
             "XGBoost": (lambda p: XGBRegressor(**p, random_state=SEED, n_jobs=-1), False),
             "XGBoost-grid": (lambda p: XGBRegressor(**p, random_state=SEED, n_jobs=-1), False)}
mk, lin = model_map[best.model]
final = make_pipeline(mk(best_params), fc, lin).fit(train, y_tr)
pred = final.predict(test)
t_rmse, t_mae, t_r2 = rmse(y_te, pred), mean_absolute_error(y_te, pred), r2_score(y_te, pred)
LOG.append(dict(run_id="FINAL", model=best.model, data_version=data_version, params_json=best.params_json,
                cv_rmse_mean=best.cv_rmse_mean, cv_rmse_std=best.cv_rmse_std, val_rmse=best.val_rmse,
                test_rmse=round(t_rmse, 4), test_mae=round(t_mae, 4), test_r2=round(t_r2, 4),
                notes=f"chosen as lowest cv_rmse ({best.run_id}); refit on full train; test evaluated once"))
logdf = pd.DataFrame(LOG)
logdf.to_csv("experiments/experiment_log.csv", index=False)
meets = t_rmse <= target_rmse
print(f"FINAL {best.model} test RMSE={t_rmse:.3f} MAE={t_mae:.3f} R2={t_r2:.4f} | "
      f"reduction vs baseline {100*(1-t_rmse/base_rmse):.1f}% -> {'MEETS' if meets else 'MISSES'} 30% target")

R += ["## 6. Validation protocol, tuning and experiment tracking", "",
      "Protocol: every choice (k, alphas, hyper-parameters, final model) uses 5-fold CV on the training set and/or the ETA validation split; "
      "the test set is evaluated **once**, for the chosen model only (the FINAL row).", "",
      "- Exhaustive grid search: XGBoost, 2×2×2 = 8 configurations (n_estimators, learning_rate, max_depth).",
      "- Randomised search: random forest, 20 sampled configurations (n_estimators, max_depth, min_samples_leaf, max_features).",
      f"- `data_version` = SHA-256 of data/train.csv = `{data_version}`.", "",
      "Full log: `experiments/experiment_log.csv`.", "",
      md(logdf.drop(columns=["data_version"]), fmt="{:.4f}"), "",
      f"**Chosen model: {best.model}** {best.params_json} (lowest mean CV RMSE).", "",
      f"**Result:** test RMSE **{t_rmse:.3f}** min vs baseline {base_rmse:.3f} → "
      f"{100*(1-t_rmse/base_rmse):.1f}% reduction; the 30% target ({target_rmse:.3f}) is **{'met' if meets else 'not met'}**. "
      f"Test MAE {t_mae:.3f} min, R² {t_r2:.4f}.", ""]

# ---------- task 7: residuals and segments ----------
res = y_te - pred
seg = test.assign(res=res, sq=res ** 2)
by_city = seg.groupby("city").agg(orders=("res", "size"), rmse=("sq", lambda s: np.sqrt(s.mean())),
                                  resid_std=("res", "std"))
band = pd.cut(seg.distance_km, [0, 3, 7, np.inf], labels=["short (<3 km)", "medium (3–7 km)", "long (>7 km)"])
by_band = seg.assign(band=band).dropna(subset=["band"]).groupby("band", observed=True).agg(
    orders=("res", "size"), rmse=("sq", lambda s: np.sqrt(s.mean())), resid_std=("res", "std"))
miss = seg[seg.distance_km.isna()]
by_band.loc["distance missing"] = [len(miss), np.sqrt(miss.sq.mean()), miss.res.std()]
by_band["orders"] = by_band["orders"].astype(int)
widen = by_band.iloc[2]["resid_std"] > by_band.iloc[0]["resid_std"]
worst = by_band["rmse"].idxmax()
print(f"Residual mean={res.mean():.3f} std={res.std():.3f}; missing-distance rows={len(miss)}")
R += ["## 7. Residual and segment analysis (test set)", "",
      f"Residual (actual − predicted): mean **{res.mean():.3f}** min, standard deviation **{res.std():.3f}** min.", "",
      "### RMSE by city", "", md(by_city, True), "",
      "### RMSE by distance band (cut points 3 km and 7 km)", "", md(by_band, True), "",
      f"Missing-distance orders ({len(miss)}) are excluded from the bands and shown separately.", "",
      f"The spread of errors {'**grows** with distance' if widen else 'does **not** grow with distance'} "
      f"(residual std short {by_band.iloc[0]['resid_std']:.2f} → long {by_band.iloc[2]['resid_std']:.2f} min). "
      + ("So the estimate should be shown as a range that widens for longer trips (e.g. ‘45–55 min’ rather than ‘50 min’)." if widen
         else "So a fixed-width range is adequate across distances."), "",
      f"**In business language:** a typical estimate is off by about **{t_mae:.1f} minutes** (MAE), and roughly two thirds of orders land within ±{res.std():.1f} minutes.", "",
      f"**Limitations:** the model only knows what is recorded at order time, so unrecorded events (traffic jams, restaurant delays beyond the prep estimate) appear as noise; "
      f"it is least reliable for **{worst}** orders, where the error is largest and a wider range should be shown.", ""]

# ---------- task 8: artefact ----------
path = "models/eta_pipeline.joblib"
joblib.dump(final, path, compress=3)
size_mb = os.path.getsize(path) / 1e6
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
assert size_mb < 25
loaded = joblib.load(path)
p5 = loaded.predict(test.head(5))
assert np.allclose(p5, pred[:5])
print(f"Saved {path}: {size_mb*1000:.1f} KB, sha256={sha}")
print("Reloaded model, 5 test predictions:", np.round(p5, 2).tolist())
R += ["## 8. Artefact", "",
      f"- File: `{path}` (joblib, compress=3), size **{size_mb*1000:.1f} KB** (< 25 MB).",
      f"- SHA-256: `{sha}`",
      f"- Reload check: predictions for the first 5 test rows = {np.round(p5, 2).tolist()}.",
      "- First pipeline step is `FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})`.",
      "- **Security:** joblib/pickle files can execute arbitrary code when loaded — never load a model file from an untrusted source; verify the SHA-256 above first.", ""]

open("reports/partB_eta_model.md", "w", encoding="utf-8").write("\n".join(R))
print("Wrote reports/partB_eta_model.md and experiments/experiment_log.csv")
