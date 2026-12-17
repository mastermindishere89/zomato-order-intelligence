"""Drift detection: two-sample KS test and PSI (quantile bins of the reference)."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
MODEL_FEATURES = set(NUMERIC_INPUTS)          # all six are model features (prep_time_min, rider_load kept in Part B)
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _shares(counts):
    s = counts / counts.sum()
    s = np.where(s == 0, EPS, s)
    return s


def psi_numeric(ref, cur, bins=10):
    ref, cur = pd.Series(ref).dropna().values, pd.Series(cur).dropna().values
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    inner = edges[1:-1]
    n_bins = max(1, len(edges) - 1)
    e = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=n_bins)[:n_bins].astype(float)
    a = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=n_bins)[:n_bins].astype(float)
    if n_bins == 1:
        return 0.0, 1
    pe, pa = _shares(e), _shares(a)
    return float(np.sum((pa - pe) * np.log(pa / pe))), n_bins


def psi_weather(ref, cur):
    f = lambda s: s.fillna("missing").value_counts().reindex(WEATHER_CATS, fill_value=0).values.astype(float)
    pe, pa = _shares(f(ref)), _shares(f(cur))
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(ref, cur):
    rows = []
    for c in NUMERIC_INPUTS:
        ks = ks_2samp(ref[c].dropna(), cur[c].dropna())
        psi, nb = psi_numeric(ref[c], cur[c])
        rows.append(dict(feature=c, ks_stat=ks.statistic, ks_p=ks.pvalue, psi=psi, bins=nb, flag=flag(psi),
                         note="" if c in MODEL_FEATURES else "not a model feature"))
    psi = psi_weather(ref["weather"], cur["weather"])
    rows.append(dict(feature="weather (4 categories)", ks_stat=np.nan, ks_p=np.nan, psi=psi, bins=4, flag=flag(psi), note="categorical PSI"))
    return pd.DataFrame(rows)


def shifted_copy(test, seed=42):
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    others = s.index[s["weather"].ne("heavy_rain") | s["weather"].isna()]
    need = target - int((s["weather"] == "heavy_rain").sum())
    pick = np.random.default_rng(seed).choice(others, size=need, replace=False)
    s.loc[pick, "weather"] = "heavy_rain"
    return s, need, target
