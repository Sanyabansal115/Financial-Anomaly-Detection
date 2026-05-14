import faiss
import numpy as np
import pandas as pd

from databricks.embedding_udf import add_text_embeddings

def build_vector_index(df: pd.DataFrame, index_path: str = "vector_db/transactions.index"):
    df = add_text_embeddings(df)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    X = df[emb_cols].values.astype("float32")

    index = faiss.IndexFlatL2(X.shape[1])
    index.add(X)

    faiss.write_index(index, index_path)
    print(f"Saved FAISS index to {index_path}")


if __name__ == "__main__":
    df = pd.read_csv("data/transactions.csv")
    build_vector_index(df)
