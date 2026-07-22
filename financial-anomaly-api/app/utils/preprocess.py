import pandas as pd


def to_dataframe(req, feature_cols):
    data = {column: [getattr(req, column)] for column in feature_cols}
    return pd.DataFrame(data, columns=feature_cols)
