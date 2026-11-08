"""verify_ray.py -- deploys eta_ray on a 2-CPU Ray and checks the sticky canary (Module 4, Part C2).

    python verify_ray.py 2>/dev/null | tee verify_output.txt
Run from the project folder (needs data/eta_v1.joblib and data/eta_v2.joblib).
"""
import os
import subprocess
import sys

import ray
import requests
from ray import serve

import eta_ray

PORT = 8001
URL = f"http://127.0.0.1:{PORT}/v1/models/eta:predict"
ROW = dict(distance_km=20.0, n_stops=5, hour=10, weekday=2, traffic_index=0.4, rain=0, weight_kg=12.0)
N = 1000
IDS = [f"cust-{i:04d}" for i in range(N)]
S = requests.Session()


def call(cid, headers=None):
    r = S.post(URL, json={"customer_id": cid, "instances": [ROW]}, headers=headers or {}, timeout=30)
    r.raise_for_status()
    return r.json()["arm"]


def arms(ids):
    return {c: call(c) for c in ids}


def deploy(weight):
    serve.run(eta_ray.build(weight=weight), name="eta", route_prefix="/")


def main():
    ray.init(num_cpus=2, include_dashboard=False, logging_level="ERROR")
    serve.start(http_options={"host": "127.0.0.1", "port": PORT})
    try:
        print(f"Ray CPUs: {ray.cluster_resources().get('CPU')}")
        deploy(0.2)
        free = ray.available_resources().get("CPU", 0.0)
        print(f"CPUs reserved by the app at start: {2.0 - free:.1f} of 2.0 "
              f"(worst case with candidate at 3 replicas: 0.2 + 2*0.3 + 3*0.3 = 1.7)")
        assert ray.cluster_resources().get("CPU") == 2.0 and free >= 0.3

        # (a) share of customers routed to the candidate at weight 0.2
        first = arms(IDS)
        share = sum(a == "v2" for a in first.values()) / N
        print(f"(a) weight=0.2: {sum(a == 'v2' for a in first.values())}/{N} customers on candidate = {share:.3f} "
              f"(allowed 0.160-0.240)")
        assert abs(share - 0.2) <= 0.04

        # (b) 200 customers get the same arm on a second call
        sample = IDS[:200]
        second = arms(sample)
        diff = [c for c in sample if second[c] != first[c]]
        print(f"(b) second call for 200 customers: {len(diff)} changed arm")
        assert not diff

        # (c) identical redeploy: same assignment for all 1000
        deploy(0.2)
        again = arms(IDS)
        diff = [c for c in IDS if again[c] != first[c]]
        print(f"(c) after redeploying the identical app: {len(diff)} of {N} customers changed arm")
        assert not diff

        # (d) raise the weight 0.2 -> 0.5: nobody on the candidate moves back to prod
        deploy(0.5)
        later = arms(IDS)
        moved_back = [c for c in IDS if first[c] == "v2" and later[c] == "v1"]
        newly = sum(first[c] == "v1" and later[c] == "v2" for c in IDS)
        share2 = sum(a == "v2" for a in later.values()) / N
        print(f"(d) weight 0.2 -> 0.5: candidate share {share2:.3f}; {newly} customers newly on candidate; "
              f"{len(moved_back)} moved back to prod")
        assert not moved_back

        # (e) X-Beta: 1 forces the candidate (50 customers that are on prod without the header)
        on_prod = [c for c in IDS if later[c] == "v1"][:50]
        forced = [call(c, {"X-Beta": "1"}) for c in on_prod]
        plain = [call(c) for c in on_prod]
        print(f"(e) 50 prod customers with X-Beta: 1 -> {forced.count('v2')}/50 on candidate; "
              f"same customers without the header -> {plain.count('v1')}/50 still on prod")
        assert forced.count("v2") == 50 and plain.count("v1") == 50

        # extra evidence for C3.1: hash() is salted per process, SHA-256 bucketing is not
        code = "from eta_ray import bucket; print(hash('cust-0001'), bucket('cust-0001'))"
        outs = []
        for seed in ("1", "2"):
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               env={**os.environ, "PYTHONHASHSEED": seed})
            outs.append(r.stdout.split())
        print(f"extra: two processes -> hash() = {outs[0][0]} vs {outs[1][0]} (differ), "
              f"bucket() = {outs[0][1]} vs {outs[1][1]} (same)")
        assert outs[0][0] != outs[1][0] and outs[0][1] == outs[1][1]
        print("\nALL CHECKS PASSED")
    finally:
        serve.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
