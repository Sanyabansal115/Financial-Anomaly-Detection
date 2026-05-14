import pandas as pd

def compare_feature_means(baseline: pd.DataFrame, current: pd.DataFrame, feature_cols: list[str]):
    report = []
    for col in feature_cols:
        base_mean = baseline[col].mean()
        curr_mean = current[col].mean()
        diff = curr_mean - base_mean
        rel = diff / (abs(base_mean) + 1e-6)
        report.append({"feature": col, "baseline_mean": base_mean, "current_mean": curr_mean, "relative_change": rel})
    return pd.DataFrame(report)


if __name__ == "__main__":
    baseline = pd.read_csv("data/transactions_baseline.csv")
    current = pd.read_csv("data/transactions_current.csv")

    feature_cols = ["amount", "txn_per_hour", "amount_zscore"]
    report = compare_feature_means(baseline, current, feature_cols)
    print(report)
