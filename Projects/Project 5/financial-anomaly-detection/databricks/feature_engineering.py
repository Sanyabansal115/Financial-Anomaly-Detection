import pandas as pd
import numpy as np

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # sort by customer + time
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["customer_id", "timestamp"])

    # transaction count per hour
    df["hour"] = df["timestamp"].dt.floor("H")
    df["txn_per_hour"] = df.groupby(["customer_id", "hour"])["amount"].transform("count")

    # z-score of amount per customer
    df["amount_mean"] = df.groupby("customer_id")["amount"].transform("mean")
    df["amount_std"] = df.groupby("customer_id")["amount"].transform("std").replace(0, np.nan)
    df["amount_zscore"] = (df["amount"] - df["amount_mean"]) / df["amount_std"]
    df["amount_zscore"] = df["amount_zscore"].fillna(0)

    # simple frequency features
    df["merchant_usage"] = df.groupby(["customer_id", "merchant"])["amount"].transform("count")
    df["category_usage"] = df.groupby(["customer_id", "category"])["amount"].transform("count")

    # device / location change flags
    df["prev_device"] = df.groupby("customer_id")["device_id"].shift(1)
    df["prev_location"] = df.groupby("customer_id")["location"].shift(1)

    df["device_changed"] = (df["device_id"] != df["prev_device"]).astype(int)
    df["location_changed"] = (df["location"] != df["prev_location"]).astype(int)

    feature_cols = [
        "amount",
        "amount_zscore",
        "txn_per_hour",
        "merchant_usage",
        "category_usage",
        "device_changed",
        "location_changed",
    ]

    return df, feature_cols


if __name__ == "__main__":
    raw = pd.read_csv("data/transactions.csv")
    fe, feature_cols = engineer_features(raw)
    print(fe[feature_cols].head())
