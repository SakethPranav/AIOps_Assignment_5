"""eta_app.py -- SwiftParcel ETA prediction service (Module 4, Part A).

Run:  ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --port 8000
"""
import logging
import os
import threading
import time
import uuid

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, model_validator

log = logging.getLogger("eta_app")

# --------------------------------------------------------------------------
# Model: loaded ONCE at import time (not per request -- loading a joblib file
# takes milliseconds to seconds and would dominate request latency).
# `model` is the estimator itself so tests can monkeypatch `model.predict`.
# --------------------------------------------------------------------------
MODEL_PATH = os.environ.get("ETA_MODEL", "data/eta_v1.joblib")
_bundle = joblib.load(MODEL_PATH)
model = _bundle["model"]
FEATURES = list(_bundle["feature_columns"])
MODEL_VERSION = _bundle["version"]


# --------------------------------------------------------------------------
# Request schema (ranges are inclusive unless stated; weight_kg > 0 is strict)
# --------------------------------------------------------------------------
class Instance(BaseModel):
    distance_km: float = Field(ge=0.1, le=500, allow_inf_nan=False)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1, allow_inf_nan=False)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000, allow_inf_nan=False)

    @model_validator(mode="after")
    def _feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 with n_stops > 20")
        return self


class PredictRequest(BaseModel):
    instances: list[Instance] = Field(min_length=1, max_length=500)


# --------------------------------------------------------------------------
# Hand-written Prometheus metrics (no extra dependency)
# --------------------------------------------------------------------------
BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
_lock = threading.Lock()
_requests = {}                       # (path, status) -> count
_bucket_counts = [0] * len(BUCKETS)  # per-bucket (non-cumulative) counts
_lat_sum = 0.0
_lat_count = 0


def _observe(path: str, status: int, seconds: float):
    global _lat_sum, _lat_count
    with _lock:
        _requests[(path, str(status))] = _requests.get((path, str(status)), 0) + 1
        _lat_sum += seconds
        _lat_count += 1
        for i, b in enumerate(BUCKETS):
            if seconds <= b:
                _bucket_counts[i] += 1
                break


def _render_metrics() -> str:
    lines = ["# HELP eta_requests_total Total HTTP requests.",
             "# TYPE eta_requests_total counter"]
    with _lock:
        for (path, status), n in sorted(_requests.items()):
            lines.append(f'eta_requests_total{{path="{path}",status="{status}"}} {n}')
        lines += ["# HELP eta_request_latency_seconds Request latency.",
                  "# TYPE eta_request_latency_seconds histogram"]
        cum = 0
        for b, c in zip(BUCKETS, _bucket_counts):
            cum += c
            lines.append(f'eta_request_latency_seconds_bucket{{le="{b}"}} {cum}')
        lines.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {_lat_count}')
        lines.append(f"eta_request_latency_seconds_sum {_lat_sum}")
        lines.append(f"eta_request_latency_seconds_count {_lat_count}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# App, request-id + metrics middleware
# --------------------------------------------------------------------------
app = FastAPI(title="SwiftParcel ETA service")


def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    # Echo the client's id if present, otherwise generate one.
    rid = (request.headers.get("x-request-id") or "").strip()[:128] or str(uuid.uuid4())
    request.state.request_id = rid
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # safety net: anything the route did not catch
        log.exception("unhandled error (request_id=%s)", rid)
        response = JSONResponse(status_code=500,
                                content={"error": "internal_error", "request_id": rid})
    response.headers["X-Request-ID"] = rid
    if request.url.path != "/metrics":
        route = request.scope.get("route")
        path = route.path if route is not None else "unmatched"  # bounded label cardinality
        _observe(path, response.status_code, time.perf_counter() - t0)
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        loc = [str(p) for p in e["loc"] if p != "body"]
        msg = e["msg"]
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        details.append({"field": ".".join(loc) or "body", "msg": msg})
    return JSONResponse(status_code=422,
                        content={"error": "validation_failed", "details": details,
                                 "request_id": _rid(request)})


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):
    rid = _rid(request)
    try:
        df = pd.DataFrame([i.model_dump() for i in req.instances], columns=FEATURES)
        preds = [round(float(p), 1) for p in model.predict(df)]
    except Exception:
        log.exception("inference failed (request_id=%s)", rid)
        return JSONResponse(status_code=500,
                            content={"error": "internal_error", "request_id": rid})
    return {"predictions": preds, "model_version": MODEL_VERSION, "request_id": rid}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(_render_metrics(), media_type="text/plain; version=0.0.4")
