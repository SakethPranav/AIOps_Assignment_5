"""eta_ray.py -- sticky canary on Ray Serve (Module 4, Part C).

Run (see verify_ray.py for a full demo):
    ray.init(num_cpus=2); serve.run(eta_ray.build(weight=0.2), route_prefix="/")
POST /v1/models/eta:predict  {"customer_id": "...", "instances": [ {7 features}, ... ]}
Header "X-Beta: 1" forces the candidate for that request.

CPU budget (2 CPUs): router 0.2 + prod 2 x 0.3 + candidate at most 3 x 0.3 = 1.7 <= 2.
"""
import asyncio
import hashlib
import os

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from ray import serve

PROD_PATH = os.environ.get("ETA_PROD", "data/eta_v1.joblib")
CAND_PATH = os.environ.get("ETA_CANDIDATE", "data/eta_v2.joblib")
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]


def bucket(customer_id: str) -> float:
    """Stable value in [0, 1) for a customer id. SHA-256 is identical in every process, replica and restart
    (Python's built-in hash() of a str is salted per process, so replicas would disagree)."""
    digest = hashlib.sha256(str(customer_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def choose_arm(customer_id: str, weight: float, force_candidate: bool = False) -> str:
    """Customer-level split: a customer is on the candidate iff bucket < weight.
    Raising the weight only adds customers (bucket < 0.2 is a subset of bucket < 0.5)."""
    if force_candidate:
        return "v2"
    return "v2" if bucket(customer_id) < weight else "v1"


@serve.deployment
class EtaModel:
    """Loads one bundle ONCE per replica; predicts a batch of rows."""

    def __init__(self, path: str, extra_work_ms: float = 0.0):
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.columns = list(bundle["feature_columns"])
        self.version = bundle["version"]
        self.extra_work_ms = extra_work_ms

    async def predict(self, rows: list) -> dict:
        if self.extra_work_ms:  # simulated extra model cost (for autoscaling experiments)
            await asyncio.sleep(self.extra_work_ms / 1000.0)
        df = pd.DataFrame(rows, columns=self.columns)
        preds = [round(float(p), 1) for p in self.model.predict(df)]
        return {"predictions": preds, "model_version": self.version}


api = FastAPI()


@serve.deployment(ray_actor_options={"num_cpus": 0.2})
@serve.ingress(api)
class Router:
    def __init__(self, prod, candidate, weight: float):
        self.prod, self.candidate, self.weight = prod, candidate, float(weight)

    @api.post("/v1/models/eta:predict")
    async def predict(self, request: Request):
        try:
            body = await request.json()
            cid, rows = body["customer_id"], body["instances"]
            assert isinstance(cid, str) and cid, "customer_id must be a non-empty string"
            assert isinstance(rows, list) and rows, "instances must be a non-empty list"
            for r in rows:
                missing = [f for f in FEATURES if f not in r]
                assert not missing, f"missing features: {missing}"
        except Exception as e:  # malformed request
            return JSONResponse(status_code=422, content={"error": "validation_failed", "detail": str(e)})
        arm = choose_arm(cid, self.weight, request.headers.get("x-beta") == "1")
        handle = self.candidate if arm == "v2" else self.prod
        out = await handle.predict.remote(rows)
        return {**out, "arm": arm}


def build(weight: float = 0.1, extra_work_ms: float = 0.0):
    prod = EtaModel.options(
        name="prod", num_replicas=2, ray_actor_options={"num_cpus": 0.3},
    ).bind(PROD_PATH, extra_work_ms)
    candidate = EtaModel.options(
        name="candidate", ray_actor_options={"num_cpus": 0.3},
        autoscaling_config={
            "min_replicas": 1, "max_replicas": 3,
            "target_ongoing_requests": 2,   # add a replica when each one averages > 2 in-flight requests
            "upscale_delay_s": 10,          # react to sustained load, not to a single burst
            "downscale_delay_s": 60,        # keep replicas a while: scale-down is cheap to delay, cold starts are not
        },
    ).bind(CAND_PATH, extra_work_ms)
    return Router.bind(prod, candidate, weight)
