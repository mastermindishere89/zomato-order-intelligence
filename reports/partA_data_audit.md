# Part A — Data foundation and statistical audit

All statistics after the split (fences, medians, mode, skewness, tests) are computed on the **training set only**; the test set is only transformed with those values.

## Cleaning-step log

| step | rows | missing cells (distance, prep, load, weather) |
|---|---|---|
| raw | 12400 | 1245 |
| 1. remove exact duplicates | 12000 | 1200 |
| 2. standardise strings (NA -> missing) | 12000 | 1440 |
| 3. correct types (value, timestamp) | 12000 | 1440 |
| 4. remove impossible values | 11960 | 1437 |
| 5. flag IQR outliers (train fences, kept) | 11960 | 1437 |
| 6. impute (train medians / mode) | 11960 | 0 |

Cleaned row count: **11960**. All task-3 assertions pass.

## Split, outliers and imputation

- Split 80/20, stratified on `cancelled`, seed 42: train 9568, test 2392.
- IQR fences on order_value_inr (train): [-589.0, 2059.0] INR. Flagged rows kept: train **124**, test **30**.
- Imputation values (train only): distance_km=3.56, prep_time_min=18.2, rider_load=2.0, weather=clear. Missing values after imputation: 0.

## Merged tables (imputed training set)

Left joins with indicators `_merge_restaurant` and `_merge_customer`; 0 `left_only` rows in each.

### Delivery time, orders and cancellation rate by city and weather

| city | weather | mean_delivery | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Share of orders with delivery_time_min > 60, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

### NumPy check

Boolean masks + axis sums, no row loops. Max absolute difference vs pandas: per-city % = 0.00e+00, 5x3 matrix = 1.42e-14 (both < 1e-6).

| index | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

## Exploratory analysis (training set)

### Skewness

| column | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

### Top 3 features correlated with delivery_time_min

| index | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

### Data-quality table

| dimension | defect | affected rows | fixed by |
|---|---|---|---|
| accuracy | items = 0 and distance_km < 0 | 40 | step 4 |
| completeness | missing distance/prep/load + weather stored as text 'NA' | 1245 empty cells + 246 'NA' strings (raw) | step 2 (NA -> missing); imputation in task 4 |
| consistency | two date formats; city case/space/'Bangalore'; value stored as 'INR 1,240' | 2484 dd/mm dates, 1481 city variants, 1254 text values (raw) | steps 2 and 3 |
| consistency (duplicates) | exact duplicate rows | 400 | step 1 |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future | none found, 0 rows | checked by assertion after step 3 |

## Hypothesis tests (imputed training set, α = 0.05)

### Test 1 — clear vs rain delivery time

Shapiro-Wilk (n=500 each): clear W=0.9658, p=2.175e-09; rain W=0.9823, p=9.232e-06. At least one sample rejects normality, so the non-parametric Mann-Whitney U test is used.

- H0: delivery time has the same distribution/mean in clear and rain weather.
- H1: delivery time differs between clear and rain weather.
- Test: Mann-Whitney U; statistic = 89128.5000; p-value = 3.996e-15; α = 0.05.
- Decision: Reject H0 — rainy orders genuinely take longer, so ETAs should be raised when it rains.

### Test 2 — delivery time across five cities

- H0: all five cities have the same mean (distribution of) delivery time.
- H1: at least one city differs.
- Test: Kruskal-Wallis; statistic = 2.9936; p-value = 0.5589; α = 0.05.
- Decision: Fail to reject H0 — cities deliver equally fast, so one national ETA logic is fine and city need not drive operations.

### Test 3 — payment_mode vs cancelled (chi-square)

Observed:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.2690 | 126.7310 |
| cod | 1701.8585 | 119.1415 |
| upi | 4577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

- H0: payment mode and cancellation are independent.
- H1: they are associated.
- Test: chi-square, dof=3; statistic = 182.2249; p-value = 2.917e-39; α = 0.05.
- Decision: Reject H0 — cancellation rates differ by payment mode (COD stands out), so payment mode is a useful risk signal.
- Association is not causation: COD customers may differ in other ways (basket size, distance, customer type) that drive cancellations; only an experiment could show payment mode itself causes it.

### Test 4 — 95% confidence interval of mean delivery time

x̄ = 53.917, s = 14.557, n = 9568 → 95% CI = [53.625, 54.208] minutes.

- Interpretation: if we repeated this sampling many times, about 95% of intervals built this way would contain the true mean delivery time (it is not a 95% probability that this particular interval holds it).
- Type I error (test 1): concluding rain changes delivery time when it really does not — we would inflate rainy-day ETAs for no reason.
- Type II error (test 1): missing a real rain effect — rainy-day ETAs stay too optimistic and customers get late food.
