from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
import joblib, json, asyncio, random
import pandas as pd
import numpy as np
from datetime import datetime

app = FastAPI(title="E-Commerce Anomaly Detection Stream")

# --- Load artifacts saved from Colab ---
model = joblib.load("isolation_forest_model.pkl")
scaler = joblib.load("scaler.pkl")

with open("customer_baselines.json") as f:
    baselines_list = json.load(f)
customer_baselines = {b["Customer ID"]: b for b in baselines_list}

# --- Load a pool of transactions to replay as the "live stream" ---
# (a CSV export of held-out rows from your dataset, uploaded alongside this API)
stream_pool = pd.read_csv("stream_pool.csv")
stream_pool["Transaction Date"] = pd.to_datetime(stream_pool["Transaction Date"])

# --- Runtime state ---
state = {
    "running": False,
    "threshold": 0.55,          # anomaly score cutoff — adjustable live
    "total_processed": 0,
    "total_flagged": 0,
    "loss_prevented": 0.0,
    "connections": []            # active WebSocket clients
}

class ThresholdInput(BaseModel):
    threshold: float

def compute_features(row: dict):
    """Turn one raw transaction into the same deviation features the model was trained on."""
    cust_id = row["Customer ID"]
    baseline = customer_baselines.get(cust_id)

    if baseline is None:
        # Unknown customer — no history, treat conservatively as moderate deviation
        avg_amount, std_amount = row["Transaction Amount"], row["Transaction Amount"] * 0.2
        common_hour, common_location = row["Transaction Hour"], row["Customer Location"]
    else:
        avg_amount = baseline["cust_avg_amount"]
        std_amount = baseline["cust_std_amount"]
        common_hour = baseline["cust_common_hour"]
        common_location = baseline["cust_common_location"]

    amount_floor = avg_amount * 0.15
    safe_std = max(std_amount, amount_floor, 1e-3)
    amount_deviation = np.clip((row["Transaction Amount"] - avg_amount) / safe_std, -15, 15)

    hour_diff = abs(row["Transaction Hour"] - common_hour)
    hour_diff = min(hour_diff, 24 - hour_diff)
    is_unusual_hour = int(hour_diff > 2)

    is_unusual_location = int(row["Customer Location"] != common_location)
    is_new_device = 0  # simplified for live stream — device history not tracked per-session here

    return {
        "amount_deviation": amount_deviation,
        "is_unusual_hour": is_unusual_hour,
        "is_unusual_location": is_unusual_location,
        "is_new_device": is_new_device,
        "Transaction Amount": row["Transaction Amount"]
    }

def score_transaction(row: dict):
    """Run the full pipeline: features -> scale -> model -> anomaly score."""
    features = compute_features(row)
    X = pd.DataFrame([features])[["amount_deviation", "is_unusual_hour", "is_unusual_location", "is_new_device", "Transaction Amount"]]
    X_scaled = scaler.transform(X)
    score = float(-model.score_samples(X_scaled)[0])
    return score, features

async def broadcast(message: dict):
    """Send a message to every connected WebSocket client."""
    dead = []
    for ws in state["connections"]:
        try:
            await ws.send_json(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        state["connections"].remove(ws)

async def stream_loop():
    """Background task: replays transactions one at a time, scoring each live."""
    idx = 0
    while state["running"]:
        row = stream_pool.iloc[idx % len(stream_pool)].to_dict()
        row["Transaction Hour"] = pd.to_datetime(row["Transaction Date"]).hour

        score, features = score_transaction(row)
        is_anomaly = score > state["threshold"]

        state["total_processed"] += 1
        if is_anomaly:
            state["total_flagged"] += 1
            state["loss_prevented"] += row["Transaction Amount"]

        await broadcast({
            "type": "transaction",
            "transaction_id": row.get("Transaction ID", f"TXN{idx}"),
            "customer_id": row["Customer ID"],
            "amount": row["Transaction Amount"],
            "location": row["Customer Location"],
            "timestamp": datetime.utcnow().isoformat(),
            "anomaly_score": round(score, 4),
            "is_anomaly": is_anomaly,
            "threshold": state["threshold"],
            "total_processed": state["total_processed"],
            "total_flagged": state["total_flagged"],
            "loss_prevented": round(state["loss_prevented"], 2)
        })

        idx += 1
        await asyncio.sleep(1.0)   # one transaction per second — adjustable pace

@app.post("/simulate/start")
async def start_simulation():
    if not state["running"]:
        state["running"] = True
        asyncio.create_task(stream_loop())
    return {"status": "started"}

@app.post("/simulate/stop")
async def stop_simulation():
    state["running"] = False
    return {"status": "stopped"}

@app.post("/threshold")
async def set_threshold(data: ThresholdInput):
    state["threshold"] = data.threshold
    return {"threshold": state["threshold"]}

@app.post("/replay-attack")
async def replay_attack():
    """Injects one of the known fraud-pattern transactions into the stream immediately, for a live demo."""
    fraud_rows = stream_pool[stream_pool["Is Fraudulent"] == 1]
    if fraud_rows.empty:
        return {"status": "no fraud samples available in stream pool"}

    row = fraud_rows.sample(1).iloc[0].to_dict()
    row["Transaction Hour"] = pd.to_datetime(row["Transaction Date"]).hour
    score, features = score_transaction(row)
    is_anomaly = score > state["threshold"]

    state["total_processed"] += 1
    if is_anomaly:
        state["total_flagged"] += 1
        state["loss_prevented"] += row["Transaction Amount"]

    await broadcast({
        "type": "injected_attack",
        "transaction_id": row.get("Transaction ID", "INJECTED"),
        "customer_id": row["Customer ID"],
        "amount": row["Transaction Amount"],
        "location": row["Customer Location"],
        "timestamp": datetime.utcnow().isoformat(),
        "anomaly_score": round(score, 4),
        "is_anomaly": is_anomaly,
        "threshold": state["threshold"],
        "total_processed": state["total_processed"],
        "total_flagged": state["total_flagged"],
        "loss_prevented": round(state["loss_prevented"], 2)
    })

    return {"status": "injected", "was_caught": is_anomaly, "score": score}

@app.get("/stats")
async def get_stats():
    return {
        "running": state["running"],
        "threshold": state["threshold"],
        "total_processed": state["total_processed"],
        "total_flagged": state["total_flagged"],
        "loss_prevented": round(state["loss_prevented"], 2)
    }

@app.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    state["connections"].append(websocket)
    try:
        while True:
            await websocket.receive_text()   # keep connection alive, ignore incoming pings
    except WebSocketDisconnect:
        state["connections"].remove(websocket)
