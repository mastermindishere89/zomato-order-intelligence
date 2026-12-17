"""FastAPI service: ETA, cancellation risk and the support assistant behind one API.
Run: uvicorn app.main:app --host 0.0.0.0 --port 8000   (from the repository root)
"""
import hashlib
import json
from contextlib import asynccontextmanager
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from mlops.monitoring import METRICS, Timer, log_prediction
from src.features import CATEGORICAL, NUMERIC, RAW_INPUTS

MODELS = {}
ETA_HALF_WIDTH_MIN = 4.9   # ~1 test RMSE: the ETA "confidence" logged is a +/- band in minutes


def _version(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(app):
    # loaded once at start-up; both pipelines start with FunctionTransformer(build_features, ...)
    MODELS["eta"] = joblib.load("models/eta_pipeline.joblib")
    MODELS["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    MODELS["eta_version"] = _version("models/eta_pipeline.joblib")
    MODELS["cancel_version"] = _version("models/cancel_pipeline.joblib")
    MODELS["threshold"] = json.load(open("models/cancel_threshold.json", encoding="utf-8"))
    yield
    MODELS.clear()


app = FastAPI(title="Zomato Order Intelligence API", version="1.0", lifespan=lifespan)


class Order(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?$")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=50)
    prep_time_min: float = Field(gt=0, le=180)
    rider_load: int = Field(ge=0, le=10)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _frame(order: Order):
    return pd.DataFrame([order.model_dump()])[RAW_INPUTS]


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"eta_model": {"name": type(MODELS["eta"].steps[-1][1]).__name__, "version": MODELS["eta_version"]},
            "cancel_model": {"name": type(MODELS["cancel"].steps[-1][1]).__name__, "version": MODELS["cancel_version"],
                             "threshold": MODELS["threshold"]["threshold"]},
            "raw_inputs": RAW_INPUTS, "engineered_numeric": NUMERIC, "engineered_categorical": CATEGORICAL,
            "metrics": METRICS.snapshot()}


@app.post("/predict/eta")
def predict_eta(order: Order):
    with Timer() as t:
        eta = float(MODELS["eta"].predict(_frame(order))[0])
    METRICS.record(t.ms)
    log_prediction("/predict/eta", MODELS["eta_version"], round(eta, 4), ETA_HALF_WIDTH_MIN, t.ms)
    return {"eta_minutes": eta, "model_version": MODELS["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    thr = MODELS["threshold"]["threshold"]
    with Timer() as t:
        p = float(MODELS["cancel"].predict_proba(_frame(order))[0, 1])
        flag = int(p >= thr)
    METRICS.record(t.ms, flagged=flag)
    log_prediction("/predict/cancel-risk", MODELS["cancel_version"], {"probability": round(p, 6), "flag": flag},
                   round(max(p, 1 - p), 4), t.ms)
    return {"cancel_probability": p, "flag": flag, "threshold": thr, "model_version": MODELS["cancel_version"]}


@app.post("/support/ask")
def support_ask(q: Question):
    from guardrails.input_guard import check_harm, check_injection
    from guardrails.output_guard import guard_output
    with Timer() as t:
        inj = check_injection(q.question)
        harm = check_harm(q.question)
        decisions = {"injection": inj, "harmful_content": harm["category"], "threshold_guard": None, "output_guard": None}
        if inj["blocked"]:
            ans, refused, sources = "I can't help with that request.", True, []
        elif harm["action"] != "allow":
            ans, refused, sources = harm["response"], True, []
        else:
            try:
                from app.assistant import answer
                res = answer(q.question)
                decisions["threshold_guard"] = {"top_similarity": res["top_similarity"], "refused": res["refused"]}
                ans, refused, sources = res["answer"], res["refused"], res["sources"]
            except Exception as e:      # e.g. Chroma store not built inside a fresh container
                from app.assistant import REFUSAL
                decisions["threshold_guard"] = {"error": type(e).__name__}
                ans, refused, sources = REFUSAL, True, []
            g = guard_output(ans)
            decisions["output_guard"] = {k: v for k, v in g.items() if k != "text"}
            ans = g["text"]
    METRICS.record(t.ms)
    log_prediction("/support/ask", "assistant-v1", {"refused": refused, "n_sources": len(sources)}, None, t.ms)
    return {"answer": ans, "refused": refused, "sources": sources, "guardrails": decisions}
