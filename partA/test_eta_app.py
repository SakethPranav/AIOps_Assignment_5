"""test_eta_app.py -- tests for eta_app.py. Run from the project folder: pytest -q"""
import re
import uuid

import pytest
from fastapi.testclient import TestClient

import eta_app

client = TestClient(eta_app.app, raise_server_exceptions=False)
URL = "/v1/models/eta:predict"

GOOD = dict(distance_km=20.0, n_stops=5, hour=10, weekday=2, traffic_index=0.4, rain=0, weight_kg=12.0)


def row(**kw):
    return {**GOOD, **kw}


def post(instances, **kw):
    return client.post(URL, json={"instances": instances}, **kw)


def test_valid_request():
    r = post([GOOD])
    assert r.status_code == 200
    j = r.json()
    assert len(j["predictions"]) == 1
    assert j["predictions"][0] == round(j["predictions"][0], 1)  # one decimal
    assert j["model_version"] == eta_app.MODEL_VERSION
    assert j["request_id"] == r.headers["X-Request-ID"]


def test_batch_order_preserved():
    rows = [row(distance_km=d) for d in (5.0, 80.0, 20.0, 140.0, 1.0)]
    batch = post(rows).json()["predictions"]
    singles = [post([x]).json()["predictions"][0] for x in rows]
    assert batch == singles
    assert len(set(batch)) > 1  # rows really differ, so order is meaningful


@pytest.mark.parametrize("bad", [
    {k: v for k, v in GOOD.items() if k != "hour"},  # missing field
    row(hour=24),                                     # out of range
    row(distance_km="far"),                           # wrong type
    row(rain=2),                                      # not 0/1
    row(weight_kg=0),                                 # must be > 0
    row(traffic_index=1.5),
])
def test_invalid_inputs_422_with_standard_body(bad):
    r = post([bad])
    assert r.status_code == 422
    j = r.json()
    assert j["error"] == "validation_failed"
    assert j["details"] and {"field", "msg"} <= set(j["details"][0])
    assert j["request_id"] == r.headers["X-Request-ID"]


def test_malformed_json_is_422():
    r = client.post(URL, content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"] == "validation_failed"


def test_cross_field_infeasible_rejected():
    r = post([row(distance_km=151, n_stops=21)])
    assert r.status_code == 422
    assert "infeasible" in r.text


def test_cross_field_boundaries_accepted():
    assert post([row(distance_km=150, n_stops=21)]).status_code == 200  # distance not > 150
    assert post([row(distance_km=151, n_stops=20)]).status_code == 200  # stops not > 20


def test_batch_size_limits():
    assert post([]).status_code == 422                 # 0 rows
    assert post([GOOD] * 501).status_code == 422       # too many
    assert post([GOOD] * 500).status_code == 200       # exactly the max
    assert len(post([GOOD] * 1).json()["predictions"]) == 1  # exactly the min


def test_request_id_echoed_and_generated():
    r = post([GOOD], headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123" and r.json()["request_id"] == "abc-123"
    r = post([GOOD])
    uuid.UUID(r.headers["X-Request-ID"])               # generated value is a UUID
    assert r.json()["request_id"] == r.headers["X-Request-ID"]


def test_request_id_on_error_response():
    r = post([row(hour=99)], headers={"X-Request-ID": "err-1"})
    assert r.status_code == 422
    assert r.headers["X-Request-ID"] == "err-1" and r.json()["request_id"] == "err-1"


def _metric_lines():
    return client.get("/metrics").text.splitlines()


def test_metrics_format():
    post([GOOD])
    post([row(hour=99)])
    text = client.get("/metrics").text
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="200"}' in text
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="422"}' in text
    assert text.count("eta_request_latency_seconds_bucket{le=") >= 3
    assert 'eta_request_latency_seconds_bucket{le="+Inf"}' in text
    assert "eta_request_latency_seconds_sum" in text and "eta_request_latency_seconds_count" in text
    # buckets must be cumulative (non-decreasing)
    vals = [float(l.split()[-1]) for l in text.splitlines() if "_bucket{" in l]
    assert vals == sorted(vals)


def test_metrics_endpoint_not_counted():
    client.get("/metrics")
    before = "\n".join(_metric_lines())
    client.get("/metrics"); client.get("/metrics")
    after = "\n".join(_metric_lines())
    assert 'path="/metrics"' not in after
    assert re.search(r"_count (\d+)", before).group(1) == re.search(r"_count (\d+)", after).group(1)


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}


def test_inference_failure_returns_generic_500(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail /srv/models/x.joblib")
    monkeypatch.setattr(eta_app.model, "predict", boom)
    r = post([GOOD], headers={"X-Request-ID": "e500"})
    assert r.status_code == 500
    assert "secret" not in r.text and "joblib" not in r.text and "Traceback" not in r.text
    assert r.headers["X-Request-ID"] == "e500"
