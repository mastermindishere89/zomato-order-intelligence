# Verification log

Generated 2026-12-17 16:11 by `scripts/make_verification_log.py` (real command output).

## 1. API checks

Command: `PYTHONPATH=. python tests/api_checks.py`

Exit status: **0**

```
Both saved pipelines start with FunctionTransformer(build_features)
GET / -> 200
GET /health -> 200
GET /info -> 200

API vs offline pipeline (5 complete test rows):
order_id        eta_api    eta_offline    |diff|        p_api    p_offline    |diff|
  100376   49.541942421   49.541942421   0.0e+00  0.019492976  0.019492976   0.0e+00
  105045   57.062555954   57.062555954   0.0e+00  0.204742666  0.204742666   0.0e+00
  105272   58.741996290   58.741996290   0.0e+00  0.011552220  0.011552220   0.0e+00
  104708   35.268444823   35.268444823   0.0e+00  0.007191151  0.007191151   0.0e+00
  101619   58.474631365   58.474631365   0.0e+00  0.531685700  0.531685700   0.0e+00
Equality within 1e-9: PASSED
Example /predict/cancel-risk response: {"cancel_probability": 0.5316856999460388, "flag": 1, "threshold": 0.13, "model_version": "672dfbe9fbd3"}

Invalid body (items=0) -> 422
Invalid body (weather='snow') -> 422

POST /support/ask (valid) -> 200: refused=True sources=[]
POST /support/ask (injection) -> 200: refused=True, answer="I can't help with that request."

Latency over 200 requests (model call inside the endpoint, ms): P50=15.111 P95=18.390 P99=25.601 mean=15.659
Counter total_predictions=212 total_errors=0; gauge flagged_share_last_100=0.17

212 log lines written to logs\predictions.jsonl; first 20:
{"timestamp": "2026-12-17T10:40:55.320+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 89.5712, "confidence": 4.9, "latency_ms": 20.837}
{"timestamp": "2026-12-17T10:40:55.336+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.020677, "flag": 0}, "confidence": 0.9793, "latency_ms": 15.402}
{"timestamp": "2026-12-17T10:40:55.351+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 63.6182, "confidence": 4.9, "latency_ms": 15.384}
{"timestamp": "2026-12-17T10:40:55.367+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.05183, "flag": 0}, "confidence": 0.9482, "latency_ms": 14.984}
{"timestamp": "2026-12-17T10:40:55.383+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 39.7292, "confidence": 4.9, "latency_ms": 16.081}
{"timestamp": "2026-12-17T10:40:55.410+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.072245, "flag": 0}, "confidence": 0.9278, "latency_ms": 14.712}
{"timestamp": "2026-12-17T10:40:55.414+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 68.2805, "confidence": 4.9, "latency_ms": 14.923}
{"timestamp": "2026-12-17T10:40:55.446+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.216683, "flag": 1}, "confidence": 0.7833, "latency_ms": 15.455}
{"timestamp": "2026-12-17T10:40:55.461+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 65.5519, "confidence": 4.9, "latency_ms": 14.795}
{"timestamp": "2026-12-17T10:40:55.477+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.075334, "flag": 0}, "confidence": 0.9247, "latency_ms": 13.931}
{"timestamp": "2026-12-17T10:40:55.492+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 50.9264, "confidence": 4.9, "latency_ms": 13.678}
{"timestamp": "2026-12-17T10:40:55.510+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.013135, "flag": 0}, "confidence": 0.9869, "latency_ms": 15.064}
{"timestamp": "2026-12-17T10:40:55.524+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 42.5115, "confidence": 4.9, "latency_ms": 14.938}
{"timestamp": "2026-12-17T10:40:55.555+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.109481, "flag": 0}, "confidence": 0.8905, "latency_ms": 15.423}
{"timestamp": "2026-12-17T10:40:55.571+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 63.5237, "confidence": 4.9, "latency_ms": 15.076}
{"timestamp": "2026-12-17T10:40:55.587+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.016202, "flag": 0}, "confidence": 0.9838, "latency_ms": 14.716}
{"timestamp": "2026-12-17T10:40:55.610+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 51.9232, "confidence": 4.9, "latency_ms": 14.743}
{"timestamp": "2026-12-17T10:40:55.618+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.041901, "flag": 0}, "confidence": 0.9581, "latency_ms": 14.817}
{"timestamp": "2026-12-17T10:40:55.634+00:00", "model_version": "c5379617c8f9", "endpoint": "/predict/eta", "prediction": 46.2226, "confidence": 4.9, "latency_ms": 16.907}
{"timestamp": "2026-12-17T10:40:55.665+00:00", "model_version": "672dfbe9fbd3", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.027542, "flag": 0}, "confidence": 0.9725, "latency_ms": 13.739}

ALL API CHECKS PASSED

```

The P99 latency matters more than the average because the average hides the slow tail: at thousands of requests per minute, 1 in 100 customers waiting on a P99-slow call is a large absolute number, and SLAs are written on tail latency.

The log lines contain only timestamp, model version, endpoint, prediction, confidence and latency — no request body, identifiers, personal data or keys. For ETA, `confidence` is the ±minutes band (≈ one test RMSE); for cancel risk it is max(p, 1−p).

## 2. Docker

Docker could not be installed on this machine, so the image build could not be executed; the `Dockerfile` is provided to be graded by reading it. The same API was run locally with Uvicorn instead:

```
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
{"status":"ok"}
```

Intended commands: `docker build -t zomato-api .` then `docker run -p 8000:8000 zomato-api`.

## 3. Release gates

### Passing run

Command: `PYTHONPATH=. python mlops/pipeline_gates.py`

Exit status: **0**

```
Release gates on train=data/train.csv, test=data/test.csv (min minority share 0.05)
  data-quality gate: PASS
  model gate: PASS
  output gate: PASS
RESULT: ALL GATES PASSED (exit 0)
```

### Deliberately failing run (copy of train.csv with distance_km constant = 5.0)

Command: `PYTHONPATH=. python mlops/pipeline_gates.py --train logs/train_constant_distance.csv`

Exit status: **1**

```
Release gates on train=logs/train_constant_distance.csv, test=data/test.csv (min minority share 0.05)
  data-quality gate: FAIL
    - constant feature(s): num__distance_km, cat__distance_band_medium, cat__distance_band_missing, cat__distance_band_short
  model gate: PASS
  output gate: PASS
RESULT: GATES FAILED (exit 1)
```

The 5% minority-share threshold is a configurable argument (`--min-minority`) because the right floor depends on the problem: for a naturally rare event such as cancellation the share is set by reality, so the threshold is relaxed to the documented base rate rather than blocking every release (in this data the share is ~6.5%, so the default 5% passes).
