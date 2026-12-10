"""Cleaning, outlier flagging and imputation for orders.csv (Part A)."""
import numpy as np
import pandas as pd

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]


def load_raw(path="data/orders.csv"):
    # keep the text "NA" in weather until cleaning step 2
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _missing(df):
    return int(df[MISSING_COLS].isna().sum().sum())


def clean_orders(df):
    """Apply cleaning steps 1-4 in order. Returns (clean_df, log rows)."""
    log = [("raw", len(df), _missing(df))]

    # 1. exact duplicates
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append(("1. remove exact duplicates", len(df), _missing(df)))

    # 2. standardise strings
    df = df.copy()
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    log.append(("2. standardise strings (NA -> missing)", len(df), _missing(df)))

    # 3. correct types
    df["order_value_inr"] = (df["order_value_inr"].astype(str)
                             .str.replace("INR", "", regex=False)
                             .str.replace(",", "", regex=False).str.strip().astype(float))
    ts = df["order_ts"].astype(str)
    year_first = ts.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed[year_first] = pd.to_datetime(ts[year_first], format="%Y-%m-%d %H:%M")
    parsed[~year_first] = pd.to_datetime(ts[~year_first], format="%d/%m/%Y %H:%M")
    df["order_ts"] = parsed
    log.append(("3. correct types (value, timestamp)", len(df), _missing(df)))

    # 4. impossible values (NaN distance is kept)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~bad].reset_index(drop=True)
    log.append(("4. remove impossible values", len(df), _missing(df)))
    return df, log


def assert_clean(df):
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"bad cities {df.city.unique()}"
    assert (df["items"] >= 1).all(), "items < 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    lo, hi = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
    assert df["order_ts"].between(lo, hi).all(), "timestamp outside window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "value not numeric"


def flag_outliers(train, test, col="order_value_inr"):
    q1, q3 = train[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d[col] < lo) | (d[col] > hi)).astype(int)
    return train, test, (lo, hi)


def impute_train_test(train, test):
    fill = {c: train[c].median() for c in NUMERIC_IMPUTE}
    fill["weather"] = train["weather"].mode()[0]
    train, test = train.fillna(fill), test.fillna(fill)
    assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0
    return train, test, fill
