"""Structured prediction logging and in-process metrics (counter, gauge, latency distribution)."""
import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = os.path.join("logs", "predictions.jsonl")
_lock = threading.Lock()


class Metrics:
    def __init__(self):
        self.total_predictions = 0          # counter
        self.total_errors = 0               # counter
        self._flags = deque(maxlen=100)     # for the gauge
        self.latencies_ms = []              # distribution

    def record(self, latency_ms, flagged=None):
        with _lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if flagged is not None:
                self._flags.append(int(flagged))

    def error(self):
        with _lock:
            self.total_errors += 1

    @property
    def flagged_share_last_100(self):       # gauge
        return float(np.mean(self._flags)) if self._flags else 0.0

    def latency_percentiles(self):
        a = np.array(self.latencies_ms or [0.0])
        return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "n": len(self.latencies_ms)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share_last_100, **self.latency_percentiles()}


METRICS = Metrics()


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms):
    """One JSON line per request. Never the request body, personal data or keys."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model_version": model_version, "endpoint": endpoint, "prediction": prediction,
            "confidence": confidence, "latency_ms": round(latency_ms, 3)}
    with _lock, open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t0) * 1000
