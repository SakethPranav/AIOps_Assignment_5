"""eta_mlflow.py -- MLflow registry, promotion gate (Module 4, Part B).

  export MLFLOW_TRACKING_URI=sqlite:///mlflow.db     # default if unset
  python eta_mlflow.py register                      # log + register v1, v2; aliases prod -> v1, candidate -> v2
  python eta_mlflow.py gate [--min-rel-gain 0.6]     # evaluate candidate vs prod, print the decision
"""
import argparse
import os
import time

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

import eta_data

MODEL_NAME = "eta-model"
FEATURES = eta_data.FEATURES
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]


def _setup():
    uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(uri)
    return uri


# --------------------------------------------------------------------------
# B1: custom pyfunc wrapping a joblib bundle
# --------------------------------------------------------------------------
class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps {model, feature_columns, version}; returns eta_minutes (1 decimal) + model_version."""

    def load_context(self, context):
        bundle = joblib.load(context.artifacts["bundle"])
        self.model = bundle["model"]
        self.columns = list(bundle["feature_columns"])
        self.version = bundle["version"]

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.columns]  # fixed column order
        preds = np.round(self.model.predict(X).astype(float), 1)
        return pd.DataFrame({"eta_minutes": preds, "model_version": self.version})


def _pinned_requirements():
    import joblib as _j, sklearn
    return [f"mlflow=={mlflow.__version__}", f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pd.__version__}", f"numpy=={np.__version__}", f"joblib=={_j.__version__}"]


def register(data_dir="data"):
    """Log both bundles as pyfunc models, register as eta-model, set aliases prod -> v1, candidate -> v2."""
    _setup()
    client = mlflow.MlflowClient()
    mlflow.set_experiment("eta")
    example = eta_data.make_data(5, seed=7)[FEATURES]
    versions = {}
    for tag in ("v1", "v2"):
        path = f"{data_dir}/eta_{tag}.joblib"
        sample_out = EtaPyfunc()
        bundle = joblib.load(path)
        out_example = pd.DataFrame({"eta_minutes": np.round(bundle["model"].predict(example).astype(float), 1),
                                    "model_version": bundle["version"]})
        with mlflow.start_run(run_name=f"eta-{tag}"):
            info = mlflow.pyfunc.log_model(
                name="model", python_model=sample_out, artifacts={"bundle": path},
                signature=infer_signature(example, out_example), input_example=example,
                pip_requirements=_pinned_requirements(), registered_model_name=MODEL_NAME)
        mv = getattr(info, "registered_model_version", None)
        if mv is None:  # fall back to the newest version
            mv = max(int(m.version) for m in client.search_model_versions(f"name='{MODEL_NAME}'"))
        client.set_model_version_tag(MODEL_NAME, str(mv), "bundle_version", tag)
        versions[tag] = str(mv)
    client.set_registered_model_alias(MODEL_NAME, "prod", versions["v1"])
    client.set_registered_model_alias(MODEL_NAME, "candidate", versions["v2"])
    return versions


def registry_table():
    _setup()
    client = mlflow.MlflowClient()
    rows = ["| version | alias | bundle |", "|---|---|---|"]
    versions = sorted(int(m.version) for m in client.search_model_versions(f"name='{MODEL_NAME}'"))
    for v in versions:
        m = client.get_model_version(MODEL_NAME, str(v))  # search_model_versions does not fill in aliases
        rows.append(f"| {m.version} | {','.join(m.aliases) or '-'} | {m.tags.get('bundle_version', '-')} |")
    return "\n".join(rows)


# --------------------------------------------------------------------------
# B2: promotion gate. decide() is PURE: numbers in, verdict out.
# Slice regression is RELATIVE: cand_slice_mae <= prod_slice_mae * (1 + max_slice_regression).
# All thresholds are inclusive (a tiny tolerance absorbs floating-point noise at the boundary).
# --------------------------------------------------------------------------
_EPS = 1e-9


def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    if prod["mae"] > 0:
        rel_gain = (prod["mae"] - cand["mae"]) / prod["mae"]
    else:  # nothing to improve on; only an equally perfect candidate "gains" nothing
        rel_gain = 0.0 if cand["mae"] <= 0 else float("-inf")
    criteria = {
        "mae_gain": rel_gain >= min_rel_gain - _EPS,
        "latency": cand["p95_ms"] <= max_p95_ms + _EPS,
        "slice_rush": cand["mae_rush"] <= prod["mae_rush"] * (1 + max_slice_regression) + _EPS,
        "slice_rain": cand["mae_rain"] <= prod["mae_rain"] * (1 + max_slice_regression) + _EPS,
    }
    return {"criteria": criteria, "promote": all(criteria.values())}


def _evaluate(model, fresh, n_latency=200, warmup=10):
    X, y = fresh[FEATURES], fresh["eta_minutes"].to_numpy()
    pred = model.predict(X)["eta_minutes"].to_numpy()
    err = np.abs(pred - y)
    rush = fresh["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (fresh["rain"] == 1).to_numpy()
    for i in range(warmup):                                  # warm-up, not measured
        model.predict(X.iloc[i:i + 1])
    lat = []
    for i in range(n_latency):                               # 200 single-row predictions
        row = X.iloc[i:i + 1]
        t0 = time.perf_counter()
        model.predict(row)
        lat.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()),
            "mae_rain": float(err[rain].mean()), "p95_ms": float(np.percentile(lat, 95))}


def promotion_gate(**thresholds):
    """Load both aliases, evaluate on fresh data (make_data(2000, seed=99)), call decide()."""
    _setup()
    fresh = eta_data.make_data(2000, seed=99)
    prod = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@prod")
    cand = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@candidate")
    pm, cm = _evaluate(prod, fresh), _evaluate(cand, fresh)
    result = decide(pm, cm, **thresholds)
    result["metrics"] = {"prod": pm, "candidate": cm}
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    g = sub.add_parser("gate")
    g.add_argument("--min-rel-gain", type=float, default=0.03)
    g.add_argument("--max-p95-ms", type=float, default=10.0)
    g.add_argument("--max-slice-regression", type=float, default=0.05)
    a = ap.parse_args()
    if a.cmd == "register":
        v = register()
        print("registered:", v)
        print(registry_table())
    else:
        th = dict(min_rel_gain=a.min_rel_gain, max_p95_ms=a.max_p95_ms, max_slice_regression=a.max_slice_regression)
        r = promotion_gate(**th)
        print("thresholds:", th)
        for who in ("prod", "candidate"):
            print(f"{who:9s}", {k: round(v, 3) for k, v in r["metrics"][who].items()})
        p, c = r["metrics"]["prod"], r["metrics"]["candidate"]
        print(f"relative MAE gain: {(p['mae'] - c['mae']) / p['mae']:.3f}")
        print("criteria:", r["criteria"])
        print("promote:", r["promote"])
