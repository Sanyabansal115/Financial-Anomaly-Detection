# Financial Anomaly Detection

Unsupervised fraud detection on transaction data — end to end from raw CSV to a live REST API.

An **Isolation Forest** trained on behavioral and semantic features flags anomalous transactions at inference time. The model runs inside a Docker container and exposes a single `POST /predict` endpoint that returns a prediction and a continuous anomaly score in under 100 ms.

---

## The problem

Most fraud datasets are either labeled after the fact or heavily imbalanced. This project treats detection as an unsupervised problem: no ground-truth fraud labels are required. The model learns what "normal" looks like across a customer's transaction history and flags deviations — unusual amounts, sudden device or location switches, burst transaction rates.

---

## Architecture

```
Raw CSV transactions
       │
       ▼
 Feature Engineering          ← per-customer z-score, txn/hour, merchant & category frequency,
 (Databricks pipeline)           device-change flag, location-change flag
       │
       ▼
 Text Embeddings              ← merchant + category → all-MiniLM-L6-v2 → 384-dim → first 32 kept
 (SentenceTransformers)
       │
       ▼
 Isolation Forest             ← 200 trees, contamination = 0.02, trained on 39 features
 (scikit-learn)
       │
       ├──► isolation_forest.pkl   (served by the API)
       └──► FAISS L2 index         (nearest-neighbour lookup on embeddings)
                                        │
                                        ▼
                                 FastAPI service
                                 POST /predict  →  { prediction, anomaly_score }
```

---

## Repository layout

```
financial-anomaly-detection/     ML pipeline (training, embeddings, monitoring)
│   databricks/
│   │   ingestion.py             load and clean raw CSVs
│   │   feature_engineering.py  engineer 7 behavioral features per transaction
│   │   embedding_udf.py        encode merchant+category text with MiniLM
│   model/
│   │   train_model.py          fit Isolation Forest, save .pkl + feature list
│   vector_db/
│   │   build_index.py          build FAISS index over embeddings
│   monitoring/
│       drift_monitoring.py     compare feature means: baseline vs current window

financial-anomaly-api/           Serving layer (FastAPI + Docker)
│   app/
│   │   main.py                 FastAPI app, health check
│   │   routers/predict.py      POST /predict endpoint
│   │   models/model_loader.py  load .pkl and feature columns at startup
│   │   schemas/request.py      Pydantic request schema
│   │   utils/preprocess.py     request → DataFrame for model
│   model/
│   │   feature_columns.json    39 feature names saved at training time
│   Dockerfile                  python:3.10-slim, uvicorn on port 8000
```

---

## Features the model uses

| Feature | What it captures |
|---|---|
| `amount` | Raw transaction value |
| `amount_zscore` | How many std-devs this amount is from the customer's own mean |
| `txn_per_hour` | Burst rate — unusually high volumes in a short window |
| `merchant_usage` | How often this customer has transacted with this merchant |
| `category_usage` | How often this customer has used this spending category |
| `device_changed` | 1 if the device ID differs from the customer's previous transaction |
| `location_changed` | 1 if the location differs from the customer's previous transaction |
| `emb_0 … emb_31` | 32 dims from a MiniLM embedding of "merchant - category" text |

Z-score and frequency features are computed per-customer, not globally — so the model is sensitive to what's abnormal *for that individual*, not just what's rare across all users.

---

## Model choice

**Isolation Forest** works by randomly partitioning the feature space and measuring how few splits it takes to isolate a point. Anomalies, being sparse and different, are isolated in fewer steps — they get a high score without any labels.

Configuration used:
- `n_estimators = 200` — enough trees for stable scores
- `contamination = 0.02` — assumes roughly 2% of transactions are anomalous
- Trained on 39 features (7 behavioral + 32 embedding dims)

---

## Run the API

Requires Docker Desktop.

```bash
cd financial-anomaly-api
docker build -t anomaly-api .
docker run -p 8000:8000 anomaly-api
```

Interactive docs at **http://localhost:8000/docs**

### Predict endpoint

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 4200.00,
    "amount_zscore": 3.8,
    "txn_per_hour": 12,
    "merchant_usage": 1,
    "category_usage": 2,
    "device_changed": 1,
    "location_changed": 1
  }'
```

Response:

```json
{
  "prediction": -1,
  "anomaly_score": 0.312
}
```

`prediction` is `−1` for anomaly, `1` for normal (raw Isolation Forest convention).  
`anomaly_score` is the negated `score_samples` value — higher means more anomalous.

---

## Drift monitoring

`monitoring/drift_monitoring.py` compares per-feature means between a historical baseline window and a current production window, reporting relative change for `amount`, `txn_per_hour`, and `amount_zscore`. This catches distribution shift that would degrade model performance over time without retraining.

---

## Stack

- **scikit-learn** — Isolation Forest
- **sentence-transformers** — all-MiniLM-L6-v2 for merchant/category embeddings
- **FAISS** — vector index for embedding-based similarity lookup
- **FastAPI + Uvicorn** — async REST API
- **Pydantic** — request validation
- **Docker** — containerised deployment (python:3.10-slim)
- **Databricks-compatible pipeline** — ingestion and feature engineering written to run on Databricks
