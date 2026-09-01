# Real-Time E-Commerce Anomaly Detection — API

A FastAPI backend that detects anomalous e-commerce transactions in real time using per-customer behavioral baselines and an Isolation Forest model, streamed live to clients over WebSocket.

## Problem This Solves

Most fraud/anomaly detection demos apply one global rule to every transaction. In reality, a $500 purchase is completely normal for one customer and highly suspicious for another. This project builds a system that learns each customer's own typical behavior — spend level, usual hour, usual location — and flags transactions that deviate from *that specific customer's* pattern, not a one-size-fits-all threshold.

## Dataset

A synthetic e-commerce transaction dataset (3,000 customers, ~42,000 transactions) generated specifically for this project to guarantee genuine repeat-customer purchase history — a real prerequisite for per-customer baselining that off-the-shelf fraud datasets (which are typically single-transaction-per-customer) don't provide. 150 transactions were deliberately injected with realistic fraud patterns (elevated amount, odd hour, unfamiliar location) tied to real customer profiles, giving a ground-truth label to validate the model against.

## Model

An unsupervised **Isolation Forest**, trained on five engineered features per transaction:
- `amount_deviation` — how many standard deviations this transaction's amount is from the customer's own historical average (floored to prevent instability for customers with limited history)
- `is_unusual_hour` — whether the transaction falls outside a ±2 hour window of the customer's typical shopping time
- `is_unusual_location` — whether the transaction location differs from the customer's last known location
- `is_new_device` — whether this is a device not previously seen for this customer
- `Transaction Amount` — the raw amount, included alongside the deviation score

**Validated performance:** 100% recall on all 123 known injected fraud cases in the held-out evaluation, with a clean score separation between normal transactions (mean anomaly score ≈0.45) and fraud transactions (mean ≈0.80).

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/simulate/start` | POST | Starts a background loop replaying transactions and scoring them live |
| `/simulate/stop` | POST | Stops the live stream |
| `/threshold` | POST | Adjusts the anomaly score cutoff in real time |
| `/replay-attack` | POST | Injects a known fraud-pattern transaction into the stream on demand, for live demos |
| `/stats` | GET | Returns running totals: transactions processed, anomalies flagged, estimated loss prevented |
| `/stream` | WebSocket | Live feed of scored transactions, pushed to connected clients as they're processed |

Interactive docs available at `/docs` once deployed.

## Tech Stack

Python, scikit-learn, FastAPI, Uvicorn (with WebSocket support via `uvicorn[standard]` + `websockets`), joblib, deployed on Railway.

## Running Locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then visit `http://localhost:8000/docs` for the interactive API explorer.

## Live Demo

Deployed at: `https://web-production-015c9.up.railway.app`

Paired with a live dashboard: [ecommerce-anomaly-detection-ui](https://github.com/saqijani-lab/ecommerce-anomaly-detection-ui)

## Notes on Design Trade-offs

- Per-customer baseline statistics are precomputed and stored as a lookup table (`customer_baselines.json`) rather than queried from a live database, keeping the demo simple — a production system would use a proper database with continuously updating baselines.
- Runtime state (active threshold, running totals, request log) is held in memory rather than persisted, so it resets on service restart — a known and acceptable limitation for a demo/portfolio deployment, documented here rather than hidden.
