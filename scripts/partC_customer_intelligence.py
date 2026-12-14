"""Part C: customer segmentation, anomaly detection, item-based recommender.
Run: PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
R = []


def md(df, index=False, fmt="{:.4f}"):
    d = df.reset_index() if index else df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: fmt.format(v))
    cols = [str(c) for c in d.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in d.values])


# =================== 1. segmentation ===================
cust = pd.read_csv("data/customers.csv")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(cust[FEATS])
D = squareform(pdist(Z))                       # all pairwise distances (1800 x 1800)


def dunn(labels):
    same = labels[:, None] == labels[None, :]
    min_between = D[~same].min()
    max_within = D[same].max()
    return min_between / max_within


rows, models = [], {}
for k in range(2, 8):
    km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
    models[k] = km
    rows.append(dict(K=k, WCSS=km.inertia_, dunn=dunn(km.labels_)))
ktab = pd.DataFrame(rows)
ktab["WCSS_drop_%"] = (-ktab.WCSS.pct_change() * 100)
K = 3
print(ktab.round(4).to_string(index=False))
best_dunn_k = int(ktab.loc[ktab.dunn.idxmax(), "K"])
R += ["# Part C — Customer intelligence", "", "## 1. Segmentation (K-Means, 10 inits, seed 42, standardised features)", "",
      md(ktab), "",
      "Dunn index = (minimum distance between two points in different clusters) / (maximum distance between two points in the same cluster), computed from all pairwise distances.", "",
      f"**Chosen K = {K}.** WCSS falls steeply up to K = 3 and only slowly afterwards (the elbow), and the Dunn index is highest at K = {best_dunn_k}"
      + (" too, so both columns agree." if best_dunn_k == K else f"; at K = 3 it is {ktab.loc[ktab.K==3,'dunn'].item():.4f}. "
         "Dunn on raw points is driven by a few edge customers, so we weight the clear elbow more and keep K = 3, which also gives three interpretable segments."), ""]

# =================== 2. profiles + PCA ===================
km = models[K]
cust["segment"] = km.labels_
prof = cust.groupby("segment")[FEATS].mean()
prof.insert(0, "size", cust.segment.value_counts().sort_index())


def name_of(r):
    if r.late_night_share > 0.25:
        return "Late-night premium", "Push late-night menus and premium bundles after 10 pm; keep riders on shift in those hours."
    if r.promo_share > 0.3:
        return "Frequent deal-seekers", "Loyalty / Gold subscription that rewards frequency instead of one-off coupons, to cut promo cost."
    return "Occasional regulars", "Re-engagement push with a modest first-order-of-the-month offer to raise order frequency."


names = prof.apply(name_of, axis=1)
prof["name"] = [n for n, _ in names]
prof["action"] = [a for _, a in names]
pca = PCA(random_state=SEED).fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
cent2 = PCA(2, random_state=SEED).fit(Z).transform(km.cluster_centers_)
print("Segment sizes:", prof["size"].tolist(), "| PCA components for 95%:", n95)
R += ["## 2. Segment profiles (unscaled means)", "", md(prof, True, "{:.2f}"), "",
      "### PCA (four standardised features)", "",
      md(pd.DataFrame({"component": [f"PC{i+1}" for i in range(4)], "explained_variance_ratio": evr, "cumulative": np.cumsum(evr)})), "",
      f"Sum of ratios = {evr.sum():.6f}. Components needed for 95% of variance: **{n95}**.", "",
      "Cluster centroids in 2-D PCA space:", "",
      md(pd.DataFrame({"segment": range(K), "name": prof["name"].values, "PC1": cent2[:, 0], "PC2": cent2[:, 1]})), "",
      "Limitation: PCA only finds linear directions of maximum variance, so non-linear structure between these behaviours is lost; "
      "its components are also mixtures of all four features, which makes them harder for marketing to interpret than the original columns.", ""]

# =================== 3-4. anomaly detection ===================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth = set(pd.read_csv("data/anomaly_truth.csv").order_id) & set(orders.order_id)
y = orders.order_id.isin(truth).astype(int).values
AF = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
Xa = orders[AF].fillna(orders[AF].median())
v = Xa.order_value_inr


def score(name, flag):
    tp = int((flag & (y == 1)).sum()); n = int(flag.sum())
    p = tp / n if n else 0.0; r = tp / y.sum(); f = 2 * p * r / (p + r) if p + r else 0.0
    return dict(method=name, flagged=n, true_pos=tp, precision=p, recall=r, f1=f)


zf = (np.abs((v - v.mean()) / v.std()) > 3).values
q1, q3 = v.quantile([0.25, 0.75]); iqr = q3 - q1
iqf = ((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).values


def iso(c):
    return IsolationForest(contamination=c, random_state=SEED).fit_predict(Xa) == -1


atab = pd.DataFrame([score("z-score |z|>3 (order_value_inr)", zf), score("IQR fences (order_value_inr)", iqf),
                     score("Isolation forest c=0.01 (5 features)", iso(0.01))])
ctab = pd.DataFrame([score(f"Isolation forest c={c}", iso(c)) for c in (0.005, 0.01, 0.02)])
sk_val = skew(pd.read_csv("data/train_imputed.csv").order_value_inr)
print(atab.round(4).to_string(index=False)); print(ctab.round(4).to_string(index=False))
best_m = atab.loc[atab.f1.idxmax(), "method"]
R += ["## 3. Anomaly detection (cleaned train + test orders, median-imputed)", "",
      f"{len(orders)} orders; {int(y.sum())} of the 120 injected anomalies survived cleaning and are scored.", "",
      md(atab), "", "## 4. Sensitivity of the isolation forest", "", md(ctab), "",
      f"**Deployment (≤120 words):** deploy **{best_m.split(' (')[0]}**, which has the best F1 in our table. "
      f"A z-score rule fails when the data are strongly skewed and when many extreme values inflate the mean and standard deviation, masking themselves. "
      f"Both conditions are present: order_value_inr has training skewness {sk_val:.2f}, and the 120 baskets worth INR 14k–40k pull the mean and widen the standard deviation. "
      f"Here the anomalies are so extreme that z-score still catches them precisely, but the IQR rule over-flags ordinary large baskets, and the isolation forest adds the "
      "items dimension, so it would still work if values were less extreme. Re-tune contamination as the true anomaly rate changes.", ""]

# =================== 5. item-based CF ===================
inter = pd.read_csv("data/interactions.csv")
U, I = 3000, 80
sparsity = 1 - len(inter) / (inter.user_id.nunique() * inter.restaurant_id.nunique())
tr, te = train_test_split(inter, test_size=0.2, random_state=SEED)


def fit(ratings):
    M = np.full((U + 1, I + 1), np.nan)
    M[ratings.user_id.values, ratings.restaurant_id.values] = ratings.rating.values
    umean = np.nanmean(np.where(np.isnan(M), np.nan, M), axis=1)       # NaN for users with no ratings
    C = np.nan_to_num(M - umean[:, None])                               # centred, unrated -> 0
    n = np.linalg.norm(C, axis=0); n[n == 0] = 1
    S = (C.T @ C) / np.outer(n, n)                                       # item-item cosine
    return M, umean, C, S, ratings.rating.mean()


def predict(fitres, u, i):
    M, umean, C, S, gmean = fitres
    rated = np.where(~np.isnan(M[u]))[0]
    if len(rated) == 0:
        return gmean
    nb = [(S[i, j], j) for j in rated if j != i and S[i, j] > 0]
    if not nb:
        return umean[u]
    nb = sorted(nb, key=lambda t: (-t[0], t[1]))[:10]
    sims = np.array([s for s, _ in nb]); cent = np.array([C[u, j] for _, j in nb])
    return umean[u] + (sims * cent).sum() / np.abs(sims).sum()


import warnings; warnings.filterwarnings("ignore")
f_tr = fit(tr)
gm_rmse = np.sqrt(((te.rating - f_tr[4]) ** 2).mean())
pred = np.array([predict(f_tr, u, i) for u, i in zip(te.user_id, te.restaurant_id)])
cf_rmse = np.sqrt(((te.rating.values - pred) ** 2).mean())
print(f"Sparsity {sparsity:.4f} | global-mean RMSE {gm_rmse:.4f} | item-based RMSE {cf_rmse:.4f}")
assert cf_rmse < gm_rmse

f_all = fit(inter)
recs = []
for u in (1, 2, 3):
    rated = set(inter.loc[inter.user_id == u, "restaurant_id"])
    cand = [(round(predict(f_all, u, i), 6), i) for i in range(1, I + 1) if i not in rated]
    top = sorted(cand, key=lambda t: (-t[0], t[1]))[:5]
    recs.append(dict(user=u, n_ratings=len(rated), top5=", ".join(str(i) for _, i in top),
                     predicted=", ".join(f"{p:.3f}" for p, _ in top)))
    print(f"User {u}: {[i for _, i in top]}")
R += ["## 5. Item-based collaborative filtering", "",
      f"- Rating panel: {len(inter)} ratings, {inter.user_id.nunique()} users × {inter.restaurant_id.nunique()} restaurants → sparsity **{sparsity:.4f}**.",
      "- 80/20 random hold-out of ratings (seed 42). User means and item-item cosine similarities (mean-centred columns, unrated = 0) fitted on the 80% only.",
      "- Prediction: neighbours = restaurants the user rated in training with **positive** similarity to the target, top 10 by similarity (ties → smaller restaurant_id); "
      "prediction = user mean + Σ(sim × centred rating) / Σ|sim|. No positive neighbour → user mean; no training ratings → global training mean.", "",
      "| Predictor | Test RMSE |", "|---|---|", f"| Global training mean | {gm_rmse:.4f} |", f"| Item-based CF | **{cf_rmse:.4f}** |", "",
      f"Item-based CF is lower. With {sparsity:.1%} of the matrix empty, each user has only a handful of ratings, but those few still reveal their taste group; "
      "item-item similarities are estimated from many users per restaurant, so they are stable even when individual users are sparse, while the global mean ignores taste entirely.", "",
      "Top-5 recommendations (refit on all ratings; already-rated restaurants excluded; ties → smaller id):", "", md(pd.DataFrame(recs)), ""]
open("reports/partC_customer_intelligence.md", "w", encoding="utf-8").write("\n".join(R))
print("Wrote reports/partC_customer_intelligence.md")
