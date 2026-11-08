"""shadow_compare.py -- send the same single-row requests to prod (5101) and candidate (5102).

  python shadow_compare.py [--n 200] [--prod http://127.0.0.1:5101] [--cand http://127.0.0.1:5102]

Requests alternate prod/candidate for each row so both servers see the same conditions.
"""
import argparse
import time

import numpy as np
import pandas as pd
import requests

import eta_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--prod", default="http://127.0.0.1:5101")
    ap.add_argument("--cand", default="http://127.0.0.1:5102")
    ap.add_argument("--data", default="data/eta_fresh.csv")
    a = ap.parse_args()

    df = pd.read_csv(a.data).head(a.n)
    rows = df[eta_data.FEATURES].to_dict("records")
    actual = df["eta_minutes"].to_numpy() if "eta_minutes" in df else None
    sess = requests.Session()

    def call(base, row):
        t0 = time.perf_counter()
        r = sess.post(f"{base}/invocations", json={"dataframe_records": [row]}, timeout=30)
        ms = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        p = r.json()["predictions"][0]
        return float(p["eta_minutes"]), p["model_version"], ms

    for row in rows[:5]:  # warm-up, not measured
        call(a.prod, row); call(a.cand, row)

    pp, cp, pl, cl, pv, cv = [], [], [], [], set(), set()
    for row in rows:
        p, v1, t1 = call(a.prod, row)
        c, v2, t2 = call(a.cand, row)
        pp.append(p); cp.append(c); pl.append(t1); cl.append(t2); pv.add(v1); cv.add(v2)

    pp, cp = np.array(pp), np.array(cp)
    diff = np.abs(pp - cp)
    print(f"requests: {len(rows)} (same rows to both, one row per request)")
    print(f"prod servers reports version(s): {sorted(pv)} | candidate: {sorted(cv)}")
    print(f"(i)   mean absolute difference: {diff.mean():.2f} min")
    print(f"(ii)  requests differing by > 10 min: {(diff > 10).mean() * 100:.1f}% ({int((diff > 10).sum())}/{len(rows)})")
    print(f"(iii) p95 latency  prod: {np.percentile(pl, 95):.1f} ms | candidate: {np.percentile(cl, 95):.1f} ms")
    print(f"      p50 latency  prod: {np.percentile(pl, 50):.1f} ms | candidate: {np.percentile(cl, 50):.1f} ms")
    if actual is not None:
        print(f"extra: MAE vs actual on these rows  prod: {np.abs(pp - actual).mean():.2f} | candidate: {np.abs(cp - actual).mean():.2f}")
        print(f"extra: mean signed difference (candidate - prod): {(cp - pp).mean():+.2f} min")


if __name__ == "__main__":
    main()
