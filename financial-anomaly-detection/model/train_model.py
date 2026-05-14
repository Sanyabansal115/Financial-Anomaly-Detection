import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from databricks.feature_engineering import engineer_features
from databricks.embedding_udf import add_text_embeddings

def train_isolation_forest(df: pd.DataFrame, feature_cols: list[str]) -> IsolationForest:
    X = df[feature_cols].values
    model = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)
    return model

if __name__ == "__main__":
    raw = pd.read_csv("data/transactions.csv")
    fe, base_feature_cols = engineer_features(raw)
    fe = add_text_embeddings(fe)

    # choose a subset of embedding dims for speed
    emb_cols = [c for c in fe.columns if c.startswith("emb_")][:32]

    feature_cols = base_feature_cols + emb_cols

    model = train_isolation_forest(fe, feature_cols)

    # save artifacts
    joblib.dump(model, "model/isolation_forest.pkl")
    with open("model/feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    print("Saved model/isolation_forest.pkl and model/feature_columns.json")
