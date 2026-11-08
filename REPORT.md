# Module 4, Assignment 5: SwiftParcel ETA service

**Name / roll no:** Saketh Pranav / DA24B042

## 0. Machine and how to run

**Machine:** AMD Ryzen AI 5 330 (8 logical CPUs), 14 GiB RAM, Linux 7.0.0-38-generic (bare-metal dual boot), Python 3.12.5, Ray 2.60.0, MLflow >= 3 (as required by `requirements.txt`; exact version not recorded). The power profile and plugged-in state during measurements were not recorded. A browser, GNOME and Grafana were running; each showed only a few percent CPU in `top`.

**Run from a clean checkout:**
```bash
# in a folder containing the starter files eta_data.py, load_test.py, requirements.txt
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python eta_data.py
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"
cp partA/*.py partB/*.py partC/*.py partD/*.py .        # the code is run from the starter folder
pytest -q test_eta_app.py test_gate.py                  # A2, B2
# Parts A and D: server in terminal 1, the commands below in terminal 2
uvicorn eta_app:app --port 8000                         # ETA_MODEL=data/eta_v2.joblib for v2; --workers 2 for A3.4
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4 --out loadtest_results.json
python smoke_eta.py --url http://localhost:8000/v1/models/eta:predict --expect-version v1   # D
# Part B (export MLFLOW_TRACKING_URI in every terminal that runs MLflow)
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
python eta_mlflow.py register; python eta_mlflow.py gate; python eta_mlflow.py gate --min-rel-gain 0.60
mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local        # own terminal
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local   # own terminal
python shadow_compare.py                                # B3, once both servers answer /ping
# Part C
python verify_ray.py 2>/dev/null
```
`eta_data.py` and `load_test.py` are the provided starter files, used unmodified. No code or text was taken from the lecture notebooks.

## Part A: REST service

**A1.** `eta_app.py` loads the model once at import (path from `ETA_MODEL`; `model` is the estimator). Pydantic models enforce the ranges, batch size 1-500 and the cross-field rule (`distance_km > 150` with `n_stops > 20` gives 422 containing "infeasible"). A middleware echoes or generates `X-Request-ID` on every response and records request counts and latency; a custom handler produces the `validation_failed` body. Inference errors are logged server-side and return a generic 500. `/metrics` is hand-written Prometheus text (no extra dependency), does not count itself, and labels `path` with the route template so cardinality stays bounded. Choices: ranges are inclusive except `weight_kg > 0`; unknown extra fields are ignored.

**A2.** `test_eta_app.py`: 18 test cases, all passing on my machine. They cover a valid request, batch order (batch equals single-row results), six invalid inputs plus malformed JSON, the cross-field rule and its boundaries, both batch limits, request-id echo/generation (also on a 422), the metrics text, `/healthz`, and a generic 500 via `monkeypatch`.

**A3.** v1 served by uvicorn, 4 s per level, 0 errors in every row. Cells are rps (p95 ms). `loadtest_results.json` is the one-worker run 1 (first column of the table); the table also shows a second run of each setup.

| conc. | 1 worker, run 1 | 1 worker, run 2 | 2 workers, run 1 | 2 workers, run 2 |
|---|---|---|---|---|
| 1 | 365.2 (3.3) | 353.0 (3.8) | 357.2 (3.5) | 354.0 (3.6) |
| 2 | 372.5 (9.6) | 438.0 (6.3) | 520.8 (5.5) | 562.8 (4.7) |
| 4 | **466.0** (11.8) | **439.5** (12.8) | 567.2 (10.6) | 655.8 (8.3) |
| 8 | 398.5 (26.7) | 423.8 (25.2) | 677.8 (24.1) | 684.5 (15.7) |
| 16 | 359.2 (59.8) | 394.0 (56.4) | **724.2** (29.0) | 651.0 (34.5) |
| 24 | - | - | 700.2 (47.5) | - |
| 32 | - | - | 680.5 (59.5) | - |

**Saturation and capacity.** One worker peaks at about 440-466 rps around concurrency 2-4; beyond that throughput falls while latency rises (p99 107 ms in run 1 and 94 ms in run 2 at concurrency 16). The numbers agree with Little's Law (mean latency about concurrency/throughput): in run 2 at concurrency 16, 16/394 = 40.6 ms against a measured p50 of 39.2 ms. p95 stayed below 80 ms at every tested level (maximum 59.8 ms), so under the SLO p95 <= 80 ms the capacity is the saturation throughput, about 440-466 rps; the SLO itself was not reached for one worker and I did not extrapolate beyond concurrency 16. In a `top` snapshot taken during a one-worker load run, the uvicorn process was at about 104% CPU (one core) and the machine was 78% idle, which suggests a single Python process is the limit (the concurrency of that run was not recorded).

**Cost per row (concurrency 1).**

| batch | rps | p50 ms | ms/row = 1000/(rps x batch) |
|---|---|---|---|
| 1 | 348.8 | 2.7 | 2.867 |
| 100 | 274.8 | 3.6 | 0.036 |

A row is about 80x cheaper at batch 100 (not 100x). From these two points a request costs about 2.87 ms at batch 1 and 3.64 ms at batch 100, so most of a single-row request is fixed per-request cost (HTTP, JSON, validation setup, DataFrame creation, one `predict` call) that batching shares. The implied marginal cost is about 0.008 ms per extra row; this is an estimate from two measurements, not a profile.

**Change: 2 uvicorn workers.** Proposal: the one-worker server is limited by a single Python process (about one core in `top`), so a second worker process should use a second core and roughly double capacity. Measured: peak throughput rose from 466/440 rps to 724/685 rps: about 1.55x in both run pairs, not 2x. At concurrency 16 the ratio is 2.02x, but only because the single worker degraded there, so I report the peak-to-peak figure. Throughput was flat around concurrency 8-16 and slightly lower at 24-32, so the plateau looks real. Run-to-run variation at equal concurrency is roughly 10%. In a `top` snapshot during a two-worker load run, two python processes were at about 104% and 103.5% and a third at about 75%; the third is probably the load generator (not confirmed from the command line), and 60.8% of the machine was idle. This suggests the workers were CPU-bound and the generator was probably not the limit. Why the gain is below 2x is not verified; possible causes are logical CPUs sharing physical cores and kernel/network overhead. Caveat: each worker keeps its own in-memory `/metrics` counters.

**p95/p99 instead of the mean.** The mean hides the slow tail, which is what users and SLOs experience: a few very slow requests barely move the mean but ruin those users' experience. Percentiles also stay meaningful for skewed latency, and p99 exposes queueing and contention (107 ms against a 44 ms p50 at concurrency 16) that the mean smooths away.

## Part B: MLflow

**B1.** `eta_mlflow.py` defines a pyfunc that wraps a bundle and returns `eta_minutes` (one decimal) and `model_version`. Both models are logged with a signature, an input example and pinned `pip_requirements`, and registered as `eta-model` in a SQLite store:

| version | alias | bundle |
|---|---|---|
| 1 | prod | v1 (Ridge) |
| 2 | candidate | v2 (gradient boosting) |

**B2.** `decide()` is pure and returns `{"criteria": {mae_gain, latency, slice_rush, slice_rain}, "promote": bool}`. Slice regression is interpreted as relative (candidate slice MAE <= prod slice MAE x 1.05), and all thresholds are inclusive (a 1e-9 tolerance absorbs floating-point noise). `test_gate.py`: 19 test cases (just inside, exactly on and just outside each threshold; a large overall gain cannot hide a slice regression; custom thresholds; purity; prod MAE of zero), all passing. `promotion_gate` loads both aliases, evaluates on `make_data(2000, seed=99)` and times 200 single-row pyfunc predictions after 10 warm-ups. Output (`gate_output.txt`):

| | MAE | MAE rush | MAE rain | p95 ms |
|---|---|---|---|---|
| prod (v1) | 11.955 | 19.680 | 11.623 | 1.225 |
| candidate (v2) | 6.105 | 8.580 | 6.285 | 1.264 |

Relative MAE gain 0.489. With the default thresholds all four criteria hold: **promote = True**. With `min_rel_gain=0.60`, `mae_gain` is False (0.489 < 0.60) and the other three stay True: **promote = False**.

**B3.** Prod and candidate were served with `mlflow models serve` on ports 5101 and 5102, and the same 200 rows of `eta_fresh.csv` were sent to both, one row per request, alternating (`shadow_compare.py`).

| metric | value |
|---|---|
| (i) mean absolute difference | 9.48 min |
| (ii) requests differing by more than 10 min | 35.0% (70/200) |
| (iii) p95 latency, prod / candidate | 7.2 ms / 7.7 ms |
| extra: MAE vs actual, prod / candidate | 11.42 / 6.11 |

*Decision.* I would promote. The 35% disagreement is large, but it mainly reflects v1 being less accurate: against the actual values v1 has an MAE of 11.42 and v2 of 6.11, and the mean signed difference is only +0.09 min, so v2 shows no systematic offset. Latency is equivalent and the offline gate passed on all four criteria. In a real shadow test labels arrive later, so I would keep tracking MAE as deliveries complete and use the abort criteria in Part D during the rollout.

*Why moving an alias does not change a running server.* An alias is a pointer in the registry database. `mlflow models serve` resolves `models:/eta-model@prod` once at startup to a concrete version and loads that model into memory; re-pointing the alias changes a database row, which the running process never reads again. *Two ways to pick up a new version without dropping requests:* (1) blue-green or rolling restart: start a new server that resolves the alias, wait for its health check, switch the load balancer to it, then drain the old one; (2) hot reload: the service re-resolves the alias periodically or on a signal, loads the new model in the background, then swaps its in-memory reference in one step so in-flight requests finish on the old model.

## Part C: Ray Serve sticky canary

**C1.** `eta_ray.py`: `EtaModel` loads one bundle once per replica and predicts a batch; prod runs 2 replicas and the candidate uses `autoscaling_config` (min 1, max 3). A FastAPI-ingress `Router` takes `{"customer_id", "instances"}` and returns the model output plus `"arm"`. A customer is on `v2` iff `bucket(customer_id) < weight`, where `bucket` maps the SHA-256 of the id to [0, 1); `X-Beta: 1` forces the candidate for that request only. CPU budget: router 0.2, each model replica 0.3, so 1.1 at start (observed) and at most 0.2 + 2x0.3 + 3x0.3 = 1.7 of 2 (arithmetic).

**C2.** `verify_ray.py` (2-CPU Ray, 1000 customer ids, weight 0.2); output in `verify_output.txt`:

| check | evidence |
|---|---|
| (a) share on candidate | 203/1000 = 0.203 (allowed 0.16-0.24) |
| (b) same arm on a second call | 0 of 200 changed |
| (c) identical redeploy | 0 of 1000 changed |
| (d) weight 0.2 -> 0.5 | share 0.513; 310 newly on candidate; 0 moved back to prod |
| (e) `X-Beta: 1`, 50 requests | 50/50 on candidate; 50/50 still on prod without the header |

The line `(raylet) ... graceful_shutdown failed ... ray.kill` printed after all checks passed is shutdown noise from stopping Serve.

**C3.**
1. Python's `hash()` of a string is salted per process (`PYTHONHASHSEED`), so different replicas, restarts or redeploys would assign the same customer to different arms. Measured: `hash('cust-0001')` was 5419359202567474308 in one process and 1168065927376501085 in another, while the SHA-256 bucket was 0.02308034238386035 in both.
2. For an ETA product, a customer whose estimate jumps between two models loses trust in it, so each customer should see one consistent model. For analysis, assignment must be per customer and constant: if a customer saw both arms their outcomes could not be attributed to either arm, and repeated observations of one customer would not be independent samples of one arm.
3. `target_ongoing_requests=2` treats a replica as busy at two in-flight requests, which keeps latency low for a model that predicts in milliseconds. `upscale_delay_s=10` reacts to sustained load rather than a single burst, while `downscale_delay_s=60` is longer because removing a replica and reloading the model later costs more than holding it briefly. `max_replicas=3` follows from the CPU budget (1.7 of 2 CPUs at maximum). These values are reasoned, not tuned, because autoscaling was not tested under load.

## Part D: release gate

`smoke_eta.py --url ... --expect-version ... [--max-p95-ms 80]` exits 0 if every check passes and 1 otherwise. 8 checks: valid request and schema; model version matches; batch size and order; **sanity: longer distance does not shorten the ETA**; **sanity: heavier traffic does not shorten it**; sanity: ETAs positive and plausible; **invalid input returns 422**; single-row p95 latency (30 requests after 3 warm-ups). A non-gating WARN reports the extreme corner (0.1 km, 1 stop), where v1 returns -2.0 min; the gating plausibility check therefore uses a 2 km, 1 stop trip.

Against the Part A server (v1): `--expect-version v1` gave 8/8 PASS, exit 0 (batch [33.7, 124.0, 253.0]; distance 5/50/120 km gives [33.7, 149.8, 330.3]; traffic 0.1/0.5/0.9 gives [59.6, 76.7, 93.8]; p95 3.4 ms). `--expect-version v2` against the same server gave 7/8, FAIL on "model version matches", exit 1.

**Abort criteria for a 10% canary of v2** (proposed thresholds):
1. 5xx rate above 1% over a 5-minute window, or above 3x the prod arm's rate.
2. p95 latency above 80 ms (the SLO) for 3 consecutive 1-minute windows, or p99 above 2x prod's p99 over 5 minutes.
3. Rolling MAE on delivered orders more than 10% worse than prod over 1 hour, or rush-hour or rain slice MAE more than 5% worse (the gate's slices).
4. Any non-finite or negative ETA, or more than 1% of canary predictions outside 0-1000 minutes or more than 30 minutes from the prod arm on the same inputs, over 15 minutes.

## Not tested

- Section 0 was re-run from a freshly unzipped folder (new venv, starter files copied in) in shortened form: tests, smoke test, a short load test (concurrency 1 and 4), register and gate with default thresholds, shadow comparison and Ray verification all passed. The full load tables, batch and two-worker runs and the gate run with `--min-rel-gain 0.60` were not repeated there.
- Autoscaling under load (replicas actually going from 1 to 3), the `extra_work_ms` option, the 1.7-CPU worst case (arithmetic only) and the router's 422 path.
- `smoke_eta.py` against the MLflow servers (different API, `/invocations`) and against the Ray app; its `--customer-id` and `--header` options were never run.
- Why 2 workers give about 1.55x rather than 2x (hypotheses only); the number of physical cores was not checked; the concurrency of the CPU snapshots was not recorded.
- Alias moves on a running server (explained, not demonstrated); abort-criteria thresholds against real canary traffic; one-worker load beyond concurrency 16; any other machine or OS.
