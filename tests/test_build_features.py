"""Unit checks for build_features. Run: PYTHONPATH=. python tests/test_build_features.py"""
import numpy as np
import pandas as pd

from src.features import CATEGORICAL, NUMERIC, build_features, freq_counts_from

train = pd.read_csv("data/train.csv")
fc = freq_counts_from(train)
row = train.head(3).copy()

# 1. output has exactly the engineered columns, in order
X = build_features(row, fc)
assert list(X.columns) == NUMERIC + CATEGORICAL

# 2. the target and leaky columns cannot influence features
leaky = row.copy()
leaky["delivery_time_min"] = 999; leaky["cancelled"] = 1; leaky["refund_issued"] = 1
pd.testing.assert_frame_equal(build_features(leaky, fc), X)

# 3. peak flag is 1 for 19:00-21:59 only
t = row.iloc[[0, 0, 0, 0]].copy()
t["order_ts"] = ["2026-02-01 18:59:00", "2026-02-01 19:00:00", "2026-02-01 21:59:00", "2026-02-01 22:00:00"]
assert build_features(t, fc)["is_peak"].tolist() == [0, 1, 1, 0]

# 4. cyclical hour lies on the unit circle
assert np.allclose(X.hour_sin ** 2 + X.hour_cos ** 2, 1)

# 5. unseen restaurant id gets frequency 0, never a count from request data
u = row.head(1).copy(); u["restaurant_id"] = 1
assert build_features(u, {})["restaurant_freq"].item() == 0

# 6. missing distance -> 'missing' band and NaN interaction (imputed later in the pipeline)
m = row.head(1).copy(); m["distance_km"] = np.nan
f = build_features(m, fc)
assert f["distance_band"].item() == "missing" and np.isnan(f["distance_x_rain"].item())

print("All 6 build_features checks passed")
