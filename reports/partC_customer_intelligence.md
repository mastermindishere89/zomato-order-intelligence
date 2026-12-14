# Part C — Customer intelligence

## 1. Segmentation (K-Means, 10 inits, seed 42, standardised features)

| K | WCSS | dunn | WCSS_drop_% |
|---|---|---|---|
| 2 | 3587.0425 | 0.1740 | nan |
| 3 | 900.6426 | 0.3342 | 74.8918 |
| 4 | 811.7905 | 0.0108 | 9.8654 |
| 5 | 741.7513 | 0.0138 | 8.6277 |
| 6 | 702.1487 | 0.0282 | 5.3391 |
| 7 | 667.2131 | 0.0282 | 4.9755 |

Dunn index = (minimum distance between two points in different clusters) / (maximum distance between two points in the same cluster), computed from all pairwise distances.

**Chosen K = 3.** WCSS falls steeply up to K = 3 and only slowly afterwards (the elbow), and the Dunn index is highest at K = 3 too, so both columns agree.

## 2. Segment profiles (unscaled means)

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | name | action |
|---|---|---|---|---|---|---|---|
| 0 | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Late-night premium | Push late-night menus and premium bundles after 10 pm; keep riders on shift in those hours. |
| 1 | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Occasional regulars | Re-engagement push with a modest first-order-of-the-month offer to raise order frequency. |
| 2 | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Frequent deal-seekers | Loyalty / Gold subscription that rewards frequency instead of one-off coupons, to cut promo cost. |

### PCA (four standardised features)

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Sum of ratios = 1.000000. Components needed for 95% of variance: **3**.

Cluster centroids in 2-D PCA space:

| segment | name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night premium | 1.4340 | 2.2305 |
| 1 | Occasional regulars | -1.5106 | 0.0398 |
| 2 | Frequent deal-seekers | 1.2697 | -1.2700 |

Limitation: PCA only finds linear directions of maximum variance, so non-linear structure between these behaviours is lost; its components are also mixtures of all four features, which makes them harder for marketing to interpret than the original columns.

## 3. Anomaly detection (cleaned train + test orders, median-imputed)

11960 orders; 120 of the 120 injected anomalies survived cleaning and are scored.

| method | flagged | true_pos | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score |z|>3 (order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR fences (order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest c=0.01 (5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity of the isolation forest

| method | flagged | true_pos | precision | recall | f1 |
|---|---|---|---|---|---|
| Isolation forest c=0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation forest c=0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| Isolation forest c=0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment (≤120 words):** deploy **z-score |z|>3**, which has the best F1 in our table. A z-score rule fails when the data are strongly skewed and when many extreme values inflate the mean and standard deviation, masking themselves. Both conditions are present: order_value_inr has training skewness 10.58, and the 120 baskets worth INR 14k–40k pull the mean and widen the standard deviation. Here the anomalies are so extreme that z-score still catches them precisely, but the IQR rule over-flags ordinary large baskets, and the isolation forest adds the items dimension, so it would still work if values were less extreme. Re-tune contamination as the true anomaly rate changes.

## 5. Item-based collaborative filtering

- Rating panel: 19694 ratings, 2996 users × 80 restaurants → sparsity **0.9178**.
- 80/20 random hold-out of ratings (seed 42). User means and item-item cosine similarities (mean-centred columns, unrated = 0) fitted on the 80% only.
- Prediction: neighbours = restaurants the user rated in training with **positive** similarity to the target, top 10 by similarity (ties → smaller restaurant_id); prediction = user mean + Σ(sim × centred rating) / Σ|sim|. No positive neighbour → user mean; no training ratings → global training mean.

| Predictor | Test RMSE |
|---|---|
| Global training mean | 1.1751 |
| Item-based CF | **1.0055** |

Item-based CF is lower. With 91.8% of the matrix empty, each user has only a handful of ratings, but those few still reveal their taste group; item-item similarities are estimated from many users per restaurant, so they are stable even when individual users are sparse, while the global mean ignores taste entirely.

Top-5 recommendations (refit on all ratings; already-rated restaurants excluded; ties → smaller id):

| user | n_ratings | top5 | predicted |
|---|---|---|---|
| 1 | 7 | 71, 58, 56, 46, 6 | 2.469, 2.344, 2.289, 2.282, 2.279 |
| 2 | 6 | 42, 68, 10, 8, 59 | 4.782, 4.724, 4.699, 4.680, 4.645 |
| 3 | 3 | 1, 11, 12, 13, 14 | 4.000, 4.000, 4.000, 4.000, 4.000 |
