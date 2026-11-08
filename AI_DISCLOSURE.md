# AI disclosure

**Student:** Saketh Pranav (DA24B042) | **Assignment:** Module 4, Assignment 5 (SwiftParcel ETA service)

**Tool used:** Claude (Anthropic), in one extended chat conversation.

## What the AI did
- Explained the assignment, planned the steps and pointed out ambiguities in the specification.
- Wrote the code: `eta_app.py`, `test_eta_app.py`, `eta_mlflow.py`, `test_gate.py`, `shadow_compare.py`, `eta_ray.py`, `verify_ray.py`, `smoke_eta.py`.
- Drafted `REPORT.md`, including the written answers (A3, B3, C3) and the abort criteria, from results I supplied.
- Gave the shell commands for setup, measurements, note-taking and packaging, and helped debug setup problems (for example a read-only folder copied from an NTFS drive).

## What I did
- Set up the environment and ran every command on my own machine (Linux, bare-metal dual boot): tests, load tests, the MLflow registration, gate and shadow comparison, the Ray verification and the smoke test.
- Recorded the outputs. All measurements in `REPORT.md` come from my runs, not from the AI's environment (the AI also ran the code in its own sandbox during development; none of those numbers are used).
- Checked the report's numbers against my notes, and had the wording softened where a claim was not confirmed.
- Chose what to submit, and filled in my name and roll number.

## Other
- No code or text was taken from the lecture notebooks. `eta_data.py` and `load_test.py` are the provided starter files, unmodified.
- The code and most of the report prose were AI-generated; I am responsible for the submission.
