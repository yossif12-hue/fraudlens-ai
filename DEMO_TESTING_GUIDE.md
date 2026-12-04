# FraudLens AI — Demo and Testing Guide

These tests verify the educational demo and its API contract. They do **not** validate real-world fraud detection, fairness, loss reduction, or production readiness.

## A. Automated checks

Activate the project's virtual environment and install `requirements.txt`, then run:

```bash
python -m pytest
python -m compileall -q app tests
node --check static/app.js
```

Expected: all five current pytest test functions pass; Python compilation and the JavaScript syntax check exit with status 0. A dependency deprecation warning may appear; report warnings, but distinguish them from test failures.

## B. Start the sample dashboard

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Confirm the risk-operations dashboard loads, synthetic demo rows appear, summary cards populate, validation precision/recall are shown, and review/monitor/normal filters change the visible rows. Expand a flagged transaction and verify a human-readable feature contribution is shown. Confirm the interface explicitly says the outputs are review signals rather than automatic declines.

Click **Export report** and verify a JSON file downloads with summary, synthetic validation metrics, current alerts and a non-automation warning. Click **Restore demo dataset** and confirm the initial eight synthetic demo transactions return.

## C. Test a synthetic CSV upload

The checked-in `sample_transactions.csv` is safe synthetic data. In the dashboard choose **Analyze transactions** and select it. Expected: success notification, five transaction rows in the queue, counts totaling five and a risk status/explanation per row. Exporting the report should include the upload's result with `demo` set to false.

A command-line smoke test can submit the same sample:

```bash
curl -F 'file=@sample_transactions.csv;type=text/csv' http://127.0.0.1:8000/api/analyze
```

Expected: JSON with five alerts, a summary, model metrics and `"demo":false`.

## D. API health and documentation

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/demo
```

Expected health status is `ok`; the demo response contains eight illustrative synthetic transactions and `demo:true`. Open `/docs` to review the FastAPI OpenAPI documentation.

## E. Invalid-input tests

Try uploading a `.txt` file, a blank CSV, a CSV missing required feature fields, a row with a nonnumeric value, `hour=25`, `device_risk=1.4`, or a negative amount. Expected: a clear HTTP 400/input message, with no results saved. A request above 8 MB should return HTTP 413. Files over 20,000 transaction rows should fail validation. The API caps uploads and the app does not persist submitted rows.

## F. Interpretation checks

- The supervised model and Isolation Forest produce separate signals; an anomaly is not automatically fraud.
- `Review`, `Monitor`, and `Normal` are example triage bands only.
- Explanations are model-feature contributions, not causal evidence or a complete reason for an adverse decision.
- The held-out metrics describe only a synthetic validation set. They are not a benchmark for any bank or customer population.
- Never use the demo to automatically block, deny, freeze, or report a real person's financial activity.
