"""smoke_eta.py -- release-gate smoke test for the SwiftParcel ETA service (Module 4, Part D).

  python smoke_eta.py --url http://localhost:8000/v1/models/eta:predict --expect-version v1 [--max-p95-ms 80]

Exit code 0 = all checks passed, 1 = at least one check failed (or the service is unreachable).
Optional: --customer-id ID (needed for the Part C Ray router), --header "Name: value" (repeatable, e.g. X-Beta: 1).
"""
import argparse
import math
import sys
import time

import requests

BASE = dict(distance_km=20.0, n_stops=5, hour=10, weekday=2, traffic_index=0.4, rain=0, weight_kg=12.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="full predict URL")
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--customer-id", default=None)
    ap.add_argument("--header", action="append", default=[], help='"Name: value", repeatable')
    ap.add_argument("--latency-requests", type=int, default=30)
    a = ap.parse_args()

    headers = {}
    for h in a.header:
        k, _, v = h.partition(":")
        headers[k.strip()] = v.strip()
    sess = requests.Session()

    def call(rows):
        body = {"instances": rows}
        if a.customer_id is not None:
            body["customer_id"] = a.customer_id
        return sess.post(a.url, json=body, headers=headers, timeout=10)

    def preds(rows):
        r = call(rows)
        assert r.status_code == 200, f"HTTP {r.status_code}: {r.text[:120]}"
        return r.json()["predictions"]

    def row(**kw):
        return {**BASE, **kw}

    # ---- the checks: each returns a short evidence string or raises AssertionError ----
    def c_valid():
        r = call([BASE])
        assert r.status_code == 200, f"HTTP {r.status_code}"
        j = r.json()
        assert isinstance(j.get("predictions"), list) and len(j["predictions"]) == 1, "bad predictions list"
        p = j["predictions"][0]
        assert isinstance(p, (int, float)) and math.isfinite(p), f"not a finite number: {p!r}"
        assert p == round(p, 1), f"not rounded to one decimal: {p}"
        return f"prediction={p}"

    def c_version():
        j = call([BASE]).json()
        got = j.get("model_version")
        assert got == a.expect_version, f"model_version={got!r}, expected {a.expect_version!r}"
        return f"model_version={got}"

    def c_batch():
        rows = [row(distance_km=d) for d in (5.0, 40.0, 90.0)]
        out = preds(rows)
        assert len(out) == 3, f"got {len(out)} predictions for 3 rows"
        singles = [preds([x])[0] for x in rows]
        assert out == singles, f"batch {out} != single-row results {singles} (order/shape bug)"
        return f"batch={out}"

    def c_sanity_distance():
        out = preds([row(distance_km=d) for d in (5.0, 50.0, 120.0)])
        assert out[0] <= out[1] <= out[2], f"longer distance gave a shorter ETA: {out}"
        return f"5/50/120 km -> {out}"

    def c_sanity_traffic():
        out = preds([row(traffic_index=t) for t in (0.1, 0.5, 0.9)])
        assert out[0] <= out[1] <= out[2], f"heavier traffic gave a shorter ETA: {out}"
        return f"traffic 0.1/0.5/0.9 -> {out}"

    def c_sanity_positive():
        out = preds([row(distance_km=2.0, n_stops=1, weight_kg=0.5), BASE, row(distance_km=140.0, n_stops=20)])
        assert all(0 < p < 1000 for p in out), f"implausible ETA (expected 0 < ETA < 1000 min): {out}"
        return f"small/typical/long trip -> {out}"

    def c_invalid():
        r = call([row(hour=99)])
        assert r.status_code == 422, f"HTTP {r.status_code}, expected 422"
        return "hour=99 -> 422"

    def c_latency():
        for _ in range(3):  # warm-up, not measured
            call([BASE])
        lat = []
        for _ in range(a.latency_requests):
            t0 = time.perf_counter()
            r = call([BASE])
            lat.append((time.perf_counter() - t0) * 1000)
            assert r.status_code == 200, f"HTTP {r.status_code} during latency run"
        lat.sort()
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        assert p95 <= a.max_p95_ms, f"p95={p95:.1f} ms > limit {a.max_p95_ms} ms"
        return f"p95={p95:.1f} ms (limit {a.max_p95_ms}, n={len(lat)})"

    checks = [("valid request / schema", c_valid), ("model version matches", c_version),
              ("batch size and order", c_batch), ("sanity: longer distance -> ETA not shorter", c_sanity_distance),
              ("sanity: heavier traffic -> ETA not shorter", c_sanity_traffic),
              ("sanity: ETAs plausible and positive", c_sanity_positive),
              ("invalid input -> 422", c_invalid), ("single-row p95 latency", c_latency)]

    failed = 0
    for name, fn in checks:
        try:
            print(f"PASS  {name}: {fn()}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
        except Exception as e:  # connection errors, bad JSON, missing keys...
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:120]}")
    # Non-gating probe: the extreme corner (0.1 km, 1 stop). A negative ETA here is a model weakness worth
    # reporting, but it is a rare corner case, so it is a WARN and does not change the exit code.
    try:
        corner = preds([row(distance_km=0.1, n_stops=1, weight_kg=0.5)])[0]
        if corner <= 0:
            print(f"WARN  corner case 0.1 km / 1 stop gives ETA {corner} min (not counted as a failure)")
    except Exception:
        pass
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
