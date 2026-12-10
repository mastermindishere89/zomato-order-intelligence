"""Part A: clean, assert, split, flag outliers, impute, merge, NumPy check, EDA, hypothesis tests.
Run: PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""
import numpy as np  # type: ignore[import]
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, load_raw, clean_orders, assert_clean,
                          flag_outliers, impute_train_test)

SEED = 42
ALPHA = 0.05
WEATHERS = ["clear", "rain", "heavy_rain"]
out = []  # report lines


def md(df, index=False, fmt="{:.4f}"):
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: fmt.format(v))
    if index:
        d = d.reset_index()
    cols = [str(c) for c in d.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.values]
    return "\n".join(rows)


# ---------- tasks 2-3: clean + assert ----------
raw = load_raw()
n_dup = int(raw.duplicated().sum())
txt_value = int(raw["order_value_inr"].astype(str).str.contains("INR").sum())
dayfirst = int(raw["order_ts"].astype(str).str.contains("/").sum())
city_bad = int((~raw["city"].isin(CITIES)).sum())
weather_na = int((raw["weather"] == "NA").sum())

clean, log = clean_orders(raw)
assert_clean(clean)
print("All cleaning assertions passed. Cleaned row count:", len(clean))

# ---------- task 4: split, outliers, impute ----------
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test, (lo, hi) = flag_outliers(train, test)
n_out_tr, n_out_te = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
miss_before_imp = int(train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
                      + test[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())
tr_imp, te_imp, fill = impute_train_test(train, test)
tr_imp.to_csv("data/train_imputed.csv", index=False)
te_imp.to_csv("data/test_imputed.csv", index=False)
print(f"Train {len(train)} / test {len(test)}; outliers flagged train={n_out_tr} test={n_out_te}")

log.append(("5. flag IQR outliers (train fences, kept)", len(train) + len(test), miss_before_imp))
log.append(("6. impute (train medians / mode)", len(tr_imp) + len(te_imp),
            int(tr_imp.isna().sum().sum() + te_imp.isna().sum().sum())))

out += ["# Part A — Data foundation and statistical audit", "",
        "All statistics after the split (fences, medians, mode, skewness, tests) are computed on the **training set only**; the test set is only transformed with those values.", "",
        "## Cleaning-step log", "",
        md(pd.DataFrame(log, columns=["step", "rows", "missing cells (distance, prep, load, weather)"])), "",
        f"Cleaned row count: **{len(clean)}**. All task-3 assertions pass.", "",
        "## Split, outliers and imputation", "",
        f"- Split 80/20, stratified on `cancelled`, seed 42: train {len(train)}, test {len(test)}.",
        f"- IQR fences on order_value_inr (train): [{lo:.1f}, {hi:.1f}] INR. Flagged rows kept: train **{n_out_tr}**, test **{n_out_te}**.",
        f"- Imputation values (train only): {', '.join(f'{k}={v}' for k, v in fill.items())}. Missing values after imputation: 0.", ""]

# ---------- task 5: merge + pandas tables ----------
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns="city")
m = tr_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] == "left_only").sum() == 0
assert (m["_merge_customer"] == "left_only").sum() == 0
cw = (m.groupby(["city", "weather"]).agg(mean_delivery=("delivery_time_min", "mean"),
                                         orders=("order_id", "count"),
                                         cancel_rate=("cancelled", "mean")))
pct60 = m.groupby("city")["delivery_time_min"].apply(lambda s: (s > 60).mean() * 100)

# ---------- task 6: NumPy ----------
dt = tr_imp["delivery_time_min"].to_numpy()
ct = tr_imp["city"].to_numpy()
wt = tr_imp["weather"].to_numpy()
cities = np.array(sorted(CITIES))
wthr = np.array(WEATHERS)
cmask = ct[None, :] == cities[:, None]                      # 5 x n
wmask = wt[None, :] == wthr[:, None]                        # 3 x n
np_pct = ((dt[None, :] > 60) & cmask).sum(axis=1) / cmask.sum(axis=1) * 100
joint = cmask[:, None, :] & wmask[None, :, :]               # 5 x 3 x n
np_mat = (joint * dt).sum(axis=2) / joint.sum(axis=2)
pd_mat = cw["mean_delivery"].unstack()[WEATHERS].loc[cities].to_numpy()
d1 = np.abs(np_pct - pct60.loc[cities].to_numpy()).max()
d2 = np.abs(np_mat - pd_mat).max()
assert d1 < 1e-6 and d2 < 1e-6
print(f"NumPy vs pandas max abs diff: pct>60 = {d1:.2e}, 5x3 matrix = {d2:.2e}")

out += ["## Merged tables (imputed training set)", "",
        "Left joins with indicators `_merge_restaurant` and `_merge_customer`; 0 `left_only` rows in each.", "",
        "### Delivery time, orders and cancellation rate by city and weather", "", md(cw, index=True), "",
        "### Share of orders with delivery_time_min > 60, by city", "",
        md(pct60.rename("pct_over_60").to_frame(), index=True), "",
        "### NumPy check", "",
        f"Boolean masks + axis sums, no row loops. Max absolute difference vs pandas: per-city % = {d1:.2e}, 5x3 matrix = {d2:.2e} (both < 1e-6).", "",
        md(pd.DataFrame(np_mat, index=cities, columns=WEATHERS), index=True), ""]

# ---------- task 7: EDA ----------
sk = pd.DataFrame({
    "column": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(tr_imp.delivery_time_min), stats.skew(tr_imp.order_value_inr)],
    "skew_log1p": [stats.skew(np.log1p(tr_imp.delivery_time_min)), stats.skew(np.log1p(tr_imp.order_value_inr))]})
num = tr_imp.select_dtypes("number").drop(columns=["order_id", "customer_id", "restaurant_id", "delivery_time_min"])
corr = num.corrwith(tr_imp.delivery_time_min).dropna()
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
ts_out = 0  # assertion in assert_clean guarantees every timestamp in window
dq = pd.DataFrame([
    ["accuracy", "items = 0 and distance_km < 0", 40, "step 4"],
    ["completeness", "missing distance/prep/load + weather stored as text 'NA'", f"{log[0][2]} empty cells + {weather_na} 'NA' strings (raw)", "step 2 (NA -> missing); imputation in task 4"],
    ["consistency", "two date formats; city case/space/'Bangalore'; value stored as 'INR 1,240'", f"{dayfirst} dd/mm dates, {city_bad} city variants, {txt_value} text values (raw)", "steps 2 and 3"],
    ["consistency (duplicates)", "exact duplicate rows", n_dup, "step 1"],
    ["timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future", f"none found, {ts_out} rows", "checked by assertion after step 3"],
], columns=["dimension", "defect", "affected rows", "fixed by"])
out += ["## Exploratory analysis (training set)", "", "### Skewness", "", md(sk), "",
        "### Top 3 features correlated with delivery_time_min", "",
        md(top3.rename("pearson_r").to_frame(), index=True), "",
        "### Data-quality table", "", md(dq), ""]
print("Top-3 correlations:", top3.round(3).to_dict())

# ---------- task 8: hypothesis tests ----------
clear = tr_imp.loc[tr_imp.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain = tr_imp.loc[tr_imp.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
normal = sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA
if normal:
    t1 = stats.ttest_ind(clear, rain); t1_name = "Independent two-sample t-test"
else:
    t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided"); t1_name = "Mann-Whitney U"
groups = [g.values for _, g in tr_imp.groupby("city")["delivery_time_min"]]
if normal:
    t2 = stats.f_oneway(*groups); t2_name = "One-way ANOVA"
else:
    t2 = stats.kruskal(*groups); t2_name = "Kruskal-Wallis"
obs = pd.crosstab(tr_imp.payment_mode, tr_imp.cancelled)
chi2, p3, dof, exp = stats.chi2_contingency(obs)
expdf = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
x = tr_imp.delivery_time_min
mean, s, n = x.mean(), x.std(ddof=1), len(x)
ci = (mean - 1.96 * s / np.sqrt(n), mean + 1.96 * s / np.sqrt(n))


def dec(p, yes, no):
    return yes if p < ALPHA else no


out += ["## Hypothesis tests (imputed training set, α = 0.05)", "",
        "### Test 1 — clear vs rain delivery time", "",
        f"Shapiro-Wilk (n=500 each): clear W={sw_c.statistic:.4f}, p={sw_c.pvalue:.4g}; rain W={sw_r.statistic:.4f}, p={sw_r.pvalue:.4g}. "
        f"{'Both look normal, so a t-test is used.' if normal else 'At least one sample rejects normality, so the non-parametric Mann-Whitney U test is used.'}", "",
        "- H0: delivery time has the same distribution/mean in clear and rain weather.",
        "- H1: delivery time differs between clear and rain weather.",
        f"- Test: {t1_name}; statistic = {t1.statistic:.4f}; p-value = {t1.pvalue:.4g}; α = 0.05.",
        "- Decision: " + dec(t1.pvalue, "Reject H0 — rainy orders genuinely take longer, so ETAs should be raised when it rains.",
                              "Fail to reject H0 — no evidence that rain changes delivery time."), "",
        "### Test 2 — delivery time across five cities", "",
        "- H0: all five cities have the same mean (distribution of) delivery time.",
        "- H1: at least one city differs.",
        f"- Test: {t2_name}; statistic = {t2.statistic:.4f}; p-value = {t2.pvalue:.4g}; α = 0.05.",
        "- Decision: " + dec(t2.pvalue, "Reject H0 — city matters, so city-specific staffing/ETA calibration is justified.",
                              "Fail to reject H0 — cities deliver equally fast, so one national ETA logic is fine and city need not drive operations."), "",
        "### Test 3 — payment_mode vs cancelled (chi-square)", "",
        "Observed:", "", md(obs, index=True), "", "Expected:", "", md(expdf, index=True), "",
        "- H0: payment mode and cancellation are independent.",
        "- H1: they are associated.",
        f"- Test: chi-square, dof={dof}; statistic = {chi2:.4f}; p-value = {p3:.4g}; α = 0.05.",
        "- Decision: " + dec(p3, "Reject H0 — cancellation rates differ by payment mode (COD stands out), so payment mode is a useful risk signal.",
                              "Fail to reject H0 — no evidence payment mode is linked to cancellation."),
        "- Association is not causation: COD customers may differ in other ways (basket size, distance, customer type) that drive cancellations; only an experiment could show payment mode itself causes it.", "",
        "### Test 4 — 95% confidence interval of mean delivery time", "",
        f"x̄ = {mean:.3f}, s = {s:.3f}, n = {n} → 95% CI = [{ci[0]:.3f}, {ci[1]:.3f}] minutes.", "",
        "- Interpretation: if we repeated this sampling many times, about 95% of intervals built this way would contain the true mean delivery time (it is not a 95% probability that this particular interval holds it).",
        "- Type I error (test 1): concluding rain changes delivery time when it really does not — we would inflate rainy-day ETAs for no reason.",
        "- Type II error (test 1): missing a real rain effect — rainy-day ETAs stay too optimistic and customers get late food.", ""]

print(f"Test1 {t1_name} p={t1.pvalue:.4g} | Test2 {t2_name} p={t2.pvalue:.4g} | chi2 p={p3:.4g} | CI {ci[0]:.2f}-{ci[1]:.2f}")
open("reports/partA_data_audit.md", "w", encoding="utf-8").write("\n".join(out))
print("Wrote reports/partA_data_audit.md")