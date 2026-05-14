import pandas as pd

def load_raw_transactions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # basic sanity checks
    df = df.dropna(subset=["amount", "customer_id", "merchant", "category", "timestamp"])
    return df


if __name__ == "__main__":
    df = load_raw_transactions("data/transactions.csv")
    print(df.head())
