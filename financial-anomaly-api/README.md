# Financial Anomaly Detection API

This project is a small FastAPI service that predicts whether a transaction looks anomalous using a trained Isolation Forest model.

## What it does

- Starts a web API with FastAPI
- Exposes a health check at `/health`
- Exposes a prediction endpoint at `/predict`
- Loads the saved model from `model/isolation_forest.pkl`

## Requirements

- Docker Desktop running on your machine
- Or Python 3.10 if you want to run it locally

## Run with Docker

From the `financial-anomaly-api` folder, run:

```bash
docker build -t anomaly-api .
docker run -p 8000:8000 anomaly-api
```

Then open:

- http://localhost:8000/docs
- http://localhost:8000/health

## Test the prediction endpoint

Send this JSON body to `POST /predict`:

```json
{
	"amount": 120.5,
	"amount_zscore": 2.1,
	"txn_per_hour": 5,
	"merchant_usage": 1,
	"category_usage": 3,
	"device_changed": 0,
	"location_changed": 1
}
```

Example with PowerShell:

```powershell
curl.exe -X POST "http://localhost:8000/predict" `
	-H "Content-Type: application/json" `
	-d '{"amount":120.5,"amount_zscore":2.1,"txn_per_hour":5,"merchant_usage":1,"category_usage":3,"device_changed":0,"location_changed":1}'
```

## Expected response

The API returns a small JSON payload with the prediction and anomaly score.

```json
{
	"prediction": 0,
	"anomaly_score": 0.123,
	"is_anomaly": false
}
```

## Project structure

- `app/main.py` starts the FastAPI app
- `app/routers/predict.py` defines the prediction route
- `app/models/model_loader.py` loads the saved model
- `app/schemas/request.py` defines the request body
- `app/utils/preprocess.py` converts the request to a dataframe

