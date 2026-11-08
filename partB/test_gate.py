"""test_gate.py -- tests for eta_mlflow.decide() using synthetic metrics (no MLflow needed)."""
import copy

import pytest

from eta_mlflow import decide

PROD = dict(mae=10.0, mae_rush=10.0, mae_rain=10.0, p95_ms=2.0)


def cand(**kw):
    return {**dict(mae=9.0, mae_rush=9.0, mae_rain=9.0, p95_ms=3.0), **kw}


def test_clear_win_promotes():
    r = decide(PROD, cand())
    assert r["promote"] is True
    assert all(r["criteria"].values())


@pytest.mark.parametrize("mae,expected", [
    (9.69, True),    # 3.1% gain: just inside the 3% threshold
    (9.70, True),    # exactly 3.0%: the threshold is inclusive
    (9.71, False),   # 2.9% gain: just outside
    (10.0, False),   # no gain
    (11.0, False),   # worse
])
def test_overall_gain_boundary(mae, expected):
    r = decide(PROD, cand(mae=mae))
    assert r["criteria"]["mae_gain"] is expected
    assert r["promote"] is expected


@pytest.mark.parametrize("p95,expected", [(9.99, True), (10.0, True), (10.01, False)])
def test_latency_boundary(p95, expected):
    r = decide(PROD, cand(p95_ms=p95))
    assert r["criteria"]["latency"] is expected
    assert r["promote"] is expected


@pytest.mark.parametrize("slice_name", ["mae_rush", "mae_rain"])
@pytest.mark.parametrize("value,expected", [(10.49, True), (10.5, True), (10.51, False)])
def test_slice_regression_boundary(slice_name, value, expected):
    r = decide(PROD, cand(**{slice_name: value}))
    crit = "slice_rush" if slice_name == "mae_rush" else "slice_rain"
    assert r["criteria"][crit] is expected
    assert r["promote"] is expected


def test_big_overall_gain_cannot_hide_a_slice_regression():
    r = decide(PROD, cand(mae=5.0, mae_rush=12.0))   # 50% better overall, 20% worse in rush hour
    assert r["criteria"]["mae_gain"] is True
    assert r["criteria"]["slice_rush"] is False
    assert r["promote"] is False


def test_custom_thresholds_change_the_verdict():
    c = cand(mae=5.1)                                 # 49% gain
    assert decide(PROD, c)["promote"] is True
    assert decide(PROD, c, min_rel_gain=0.60)["promote"] is False
    assert decide(PROD, cand(p95_ms=12.0), max_p95_ms=15.0)["promote"] is True
    assert decide(PROD, cand(mae_rain=10.9), max_slice_regression=0.10)["promote"] is True


def test_decide_is_pure_and_returns_expected_shape():
    p, c = copy.deepcopy(PROD), cand()
    c0 = copy.deepcopy(c)
    r1, r2 = decide(p, c), decide(p, c)
    assert p == PROD and c == c0                      # inputs not mutated
    assert r1 == r2                                   # same input, same output
    assert set(r1) == {"criteria", "promote"}
    assert set(r1["criteria"]) == {"mae_gain", "latency", "slice_rush", "slice_rain"}


def test_zero_prod_mae_does_not_crash():
    zero = dict(mae=0.0, mae_rush=0.0, mae_rain=0.0, p95_ms=2.0)
    assert decide(zero, cand())["promote"] is False
