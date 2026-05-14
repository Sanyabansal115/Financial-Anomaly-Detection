from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def compute_text_embedding(text: str) -> np.ndarray:
    model = get_model()
    emb = model.encode([text])[0]
    return emb

def add_text_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # combine merchant + category as a simple semantic field
    df["text"] = df["merchant"].astype(str) + " - " + df["category"].astype(str)
    embeddings = df["text"].apply(compute_text_embedding)
    emb_array = np.vstack(embeddings.values)
    for i in range(emb_array.shape[1]):
        df[f"emb_{i}"] = emb_array[:, i]
    return df


if __name__ == "__main__":
    df = pd.read_csv("data/transactions.csv").head(10)
    df_emb = add_text_embeddings(df)
    print(df_emb.filter(like="emb_").head())
