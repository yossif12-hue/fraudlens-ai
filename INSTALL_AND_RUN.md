# FraudLens AI — Installation and Run Guide

## Requirements

- Python 3.10 or newer (Python 3.12 is supported).
- `pip` and Python virtual-environment support (`venv`).
- 1 GB free RAM recommended for installing scientific Python packages and initializing the demo model.
- A modern browser for the dashboard.
- Internet access is required only to install dependencies; the application itself needs no API keys or external model downloads.

## Clone and create an isolated environment

```bash
git clone https://github.com/yossif12-hue/fraudlens-ai.git
cd fraudlens-ai
python --version
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# Windows Command Prompt
.venv\\Scripts\\activate.bat
```

Upgrade pip and install the pinned dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Start the dashboard

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. API documentation and interactive endpoint calls: <http://127.0.0.1:8000/docs>. Stop the server with Ctrl+C. To expose the app to another device on a trusted private network, use `--host 0.0.0.0` only after adding suitable network controls; do not expose it publicly with financial records.

The API fits a deterministic demo model when the application starts. The CSV upload endpoint processes up to 20,000 rows and 8 MB per request. It does not save transaction rows to disk or a database.

## Test commands

```bash
python -m pytest
python -m compileall -q app tests
node --check static/app.js
```

`pytest` exercises column/range validation, model training and class weighting, scoring/explanations, API health/demo, successful CSV upload, invalid input and the upload-size limit. A detailed sequence with expected responses is in [DEMO_TESTING_GUIDE.md](./DEMO_TESTING_GUIDE.md).

## CSV format

Use a UTF-8 CSV with these required columns: `amount`, `hour`, `distance_km`, `country_mismatch`, `card_present`, `account_age_days`, `velocity_1h`, `past_chargebacks`, `device_risk`. The optional `transaction_id` appears in the table. See `sample_transactions.csv` for a valid, synthetic example. All numeric constraints and field meanings are listed in the README.

## Troubleshooting

- If activation is blocked in PowerShell, use Command Prompt or review your local PowerShell execution policy; do not weaken a managed organization's security policy.
- If pip fails, verify Python version, network access, and that the virtual environment is active.
- If port 8000 is occupied, stop the other process or choose an unused port and use the matching local URL.
- A CSV error lists the missing/invalid columns or constraints; compare it against the schema and synthetic sample file.
- The model is trained on generated synthetic data, not on uploaded CSV labels. Do not interpret validation metrics as real-world bank performance.
