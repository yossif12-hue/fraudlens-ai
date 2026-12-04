# FraudLens AI — Fraud Detection & Anomaly Monitoring

**An explainable transaction-risk triage demo by Yossif Alkfas**

FraudLens AI is a standalone Python application for analyzing financial transaction records. It combines a supervised logistic-regression fraud-risk classifier trained with class weighting for imbalanced labels, an unsupervised Isolation Forest anomaly detector, and local explanations based on positive standardized feature contributions. A browser dashboard presents a human-review queue and report export.

> **Critical limitation:** This repository ships a deterministic **synthetic-data demonstration**, not a bank-ready or validated fraud model. Its training labels, feature distributions, and validation metrics are synthetic and must not be interpreted as evidence of real-world fraud-detection performance. Do not use this output to block payments, deny services, freeze accounts, or make adverse decisions. Treat all alerts as hypotheses for qualified human review.

## Features

- Upload a CSV of transactions and validate columns, data types, numeric ranges, row count and file size.
- Score each transaction using a class-imbalance-aware supervised Logistic Regression classifier.
- Detect unusual feature combinations with Isolation Forest.
- Show risk-review status, model probability, anomaly flag and the largest positive feature contributions behind a flagged score.
- Filter the transaction queue; view risk distribution and summary metrics.
- Export current results as JSON.
- Run a clearly labelled built-in synthetic demo dataset.
- Do not persist analyzed rows in the application database or application files. Starlette's multipart parser may temporarily spool larger uploads to OS-managed temporary storage; see the privacy section before handling any sensitive data.

## Quick start

Requirements: Python 3.10 or newer and pip.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. API documentation is available at <http://127.0.0.1:8000/docs>.

![FraudLens local dashboard](./docs/screenshots/fraudlens-desktop.png)

Run validation and tests:

```bash
python -m pytest
```

An illustrated Arabic setup, run and verification guide is available in [docs/RUNBOOK_AR.md](./docs/RUNBOOK_AR.md).

For Windows/macOS/Linux setup, virtual-environment activation, dependency installation and server startup, see [INSTALL_AND_RUN.md](./INSTALL_AND_RUN.md). For an illustrated Arabic computer setup/run guide and the verified test record, see [docs/RUNBOOK_AR.md](./docs/RUNBOOK_AR.md). For a repeatable manual demo, sample CSV/API checks, invalid-input cases and expected outcomes, see [DEMO_TESTING_GUIDE.md](./DEMO_TESTING_GUIDE.md).

## Using the dashboard

1. Open the dashboard and review the synthetic sample transactions.
2. Select **Analyze transactions**, then choose a UTF-8 CSV up to 8 MB.
3. Inspect priority review, monitor and normal rows; open model explanations in the row.
4. Use status filters to focus triage and **Export report** to download a JSON snapshot.
5. The Restore demo dataset action returns to the built-in synthetic example.

Uploads are not retained by the application after a request. Multipart parsing may transiently place upload bytes in the operating system's temporary directory (framework-managed spool); no application-level transaction database or persistent upload folder is configured. Do not use this demo with sensitive financial records. The classifier is fitted on startup using a seeded synthetic dataset and does not learn from the uploaded file. Uploaded CSVs without `fraud_label` are scored, not used for supervised training.

## CSV schema

Required numeric feature columns:

| Column | Meaning | Constraints |
|---|---|---|
| `amount` | Transaction amount | Non-negative |
| `hour` | Local transaction hour | 0–23 |
| `distance_km` | Distance from usual location | Non-negative |
| `country_mismatch` | Country differs from profile | 0 or 1 |
| `card_present` | Card-present indicator | 0 or 1 |
| `account_age_days` | Account age in days | Non-negative |
| `velocity_1h` | Transaction count in last hour | Non-negative |
| `past_chargebacks` | Historical chargeback count | Non-negative |
| `device_risk` | Normalized device-risk feature | 0–1 |

Optional `transaction_id` is displayed in the queue; otherwise IDs are generated for the current upload. A sample CSV is provided at `sample_transactions.csv`. Amounts are displayed in USD for this demo and are not currency-converted.

## Model methodology

- **Classifier:** StandardScaler + LogisticRegression with `class_weight="balanced"`. It is trained on generated synthetic labels using a stratified train/validation split. Reported precision, recall, F1 and average precision are from the held-out synthetic validation slice, not from a real-world test set.
- **Anomaly detector:** Isolation Forest trained on the synthetic feature matrix. Its outlier flag is independent of classifier probability.
- **Risk bands:** `Review` when model probability ≥ 0.65 or Isolation Forest marks an outlier; `Monitor` when model probability ≥ 0.35; otherwise `Normal`. These are demo triage thresholds and are not calibrated to financial loss or operational capacity.
- **Explanations:** Top positive standardized logistic-regression contributions. These are local model attributions, not causal explanations, proof, or a complete rationale for a decision.
- **Imbalanced data:** `class_weight="balanced"` compensates for class frequency during training. It does not resolve label bias, representation gaps, concept drift, base-rate mismatch, or performance disparities.

## Privacy and security

The application does not persist uploads or transaction records to its own files or database. FastAPI/Starlette parses multipart uploads before the route reads them; larger parts may be temporarily spooled to OS-managed temporary storage and should be treated as transient disk exposure until request cleanup. Do not upload real or sensitive financial records to this demo. Use only synthetic or authorized, minimized, de-identified samples. HTTPS, access control, retention policy, audit logging, fairness review, hardened infrastructure and regulatory review are required before any real deployment. This application is not a financial institution's fraud-control system.

## Project layout

- `app/main.py` — FastAPI UI/API routes, CSV upload and health endpoint.
- `app/detector.py` — validation, deterministic synthetic training, classification, anomaly detection and feature contributions.
- `static/` — standalone English-language dashboard.
- `tests/test_detector.py` — model, API, validation and upload-limit tests.
- `sample_transactions.csv` — synthetic schema example.

## Attribution

Created by **Yossif Alkfas**. Site developer: **Yossif Alkfas**.

## License

MIT License. See `LICENSE`.
