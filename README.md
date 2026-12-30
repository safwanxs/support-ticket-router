# Support Ticket Router

A multi-class customer support ticket triage and priority routing service comparing a **TF-IDF + Logistic Regression** baseline against **Calibrated LinearSVC**, exposed via FastAPI.

## Problem

Manual ticket triage slows down response times—especially for urgent security or outage reports. Automated routing assigns each ticket to the right queue (`Billing`, `Technical`, `Account`, `Security`, `Feature Request`) and priority (`High`, `Medium`, `Low`).

## Project Structure

```text
support-ticket-router/
├── src/
│   ├── __init__.py
│   ├── data.py        # Synthetic 5-class ticket generator & priority rules
│   ├── train.py       # Logistic Regression baseline vs LinearSVC training
│   └── api.py         # FastAPI service (/health, /route)
├── tests/
│   └── test_router.py
├── requirements.txt
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. **Train and evaluate:**
   ```bash
   python -m src.train
   ```

2. **Run tests:**
   ```bash
   python -m pytest -v
   ```

3. **Start FastAPI:**
   ```bash
   uvicorn src.api:app --reload
   ```

## Real Results

Evaluated on an 80/20 split of 1,000 synthetic support tickets (`800` train / `200` test):

| Model | Accuracy | Macro F1 |
| :--- | :---: | :---: |
| Logistic Regression (Baseline) | 1.0000 | 1.0000 |
| Calibrated LinearSVC | 1.0000 | 1.0000 |

Tests: `4 passed in 4.93s` via `python -m pytest -v`.

## Limitations

- Trained on template-generated tickets with clear category keywords, producing `1.0000` test accuracy; real customer tickets often span multiple categories.
- Priority assignment uses deterministic keyword rules rather than a learned SLA predictor.
