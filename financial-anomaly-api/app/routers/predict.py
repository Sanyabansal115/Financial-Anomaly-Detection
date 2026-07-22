from fastapi import APIRouter
from app.schemas.request import TransactionRequest
from app.models.model_loader import model_loader
from app.utils.preprocess import to_dataframe

router = APIRouter(prefix="/predict", tags=["Prediction"])

@router.post("/")
def predict(req: TransactionRequest):
    df = to_dataframe(req, model_loader.feature_columns)
    pred, score = model_loader.predict(df)
    return {
        "prediction": int(pred[0]),
        "anomaly_score": float(score[0])
    }
