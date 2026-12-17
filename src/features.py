"""Feature engineering shared by training and serving (Part B, Part E).

build_features is the first step of every saved pipeline, wrapped as
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]   # repo root, so imports work from any directory
_REST = None

# raw input columns the model is allowed to see (see leakage register)
RAW_INPUTS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
              "prep_time_min", "rider_load", "weather", "payment_mode", "promo_used"]

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
           "rating", "avg_prep_min", "price_tier", "hour", "is_peak", "hour_sin", "hour_cos",
           "restaurant_freq", "distance_x_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
DIST_BINS = [0, 3, 7, np.inf]
DIST_LABELS = ["short", "medium", "long"]


def _restaurants():
    global _REST
    if _REST is None:
        _REST = pd.read_csv(ROOT / "data" / "restaurants.csv")
    return _REST


def build_features(df, freq_counts):
    """Raw order rows -> engineered feature frame. Uses no target and no test statistics."""
    X = df[RAW_INPUTS].copy()
    # (a) join restaurants
    X = X.merge(_restaurants(), on="restaurant_id", how="left")
    # (b) hour + peak flag (19-21 inclusive)
    ts = pd.to_datetime(X["order_ts"])
    X["hour"] = ts.dt.hour
    X["is_peak"] = X["hour"].between(19, 21).astype(int)
    # (c) cyclical hour
    X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)
    # (d) frequency encoding from training counts (unknown id -> 0)
    X["restaurant_freq"] = X["restaurant_id"].map(lambda r: freq_counts.get(int(r), 0)).astype(float)
    # (e) interaction + binned feature
    rainy = X["weather"].isin(["rain", "heavy_rain"]).astype(float)
    X["distance_x_rain"] = X["distance_km"] * rainy
    X["distance_band"] = pd.cut(X["distance_km"], DIST_BINS, labels=DIST_LABELS).astype(object)
    X["distance_band"] = X["distance_band"].where(X["distance_band"].notna(), "missing")
    X["weather"] = X["weather"].astype(object)
    return X[NUMERIC + CATEGORICAL]


def freq_counts_from(train):
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}


def make_preprocessor(linear):
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    ohe = (OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False) if linear
           else OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def make_pipeline(model, freq_counts, linear):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("pre", make_preprocessor(linear)),
        ("model", model),
    ])


def eta_validation_split(train):
    """The one ETA validation split (80/20 of the training set, seed 42)."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
