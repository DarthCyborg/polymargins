"""Text embedding features for market questions.

Markets about similar topics (elections, crypto, sports) may have
different calibration patterns. We embed each unique market question
using a sentence-transformer model and reduce to 16 PCA components.

Usage:
    python -m src.ml.text_features          # generate embeddings
    from src.ml.text_features import load_market_embeddings
"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.decomposition import PCA
from ..utils.logging import setup_logger

logger = setup_logger("text_features")

MARKETS_PATH = Path("data/processed/markets_clean.parquet")
EMBEDDINGS_PATH = Path("data/processed/market_embeddings.parquet")
MODEL_NAME = "all-MiniLM-L6-v2"
PCA_DIM = 16
BATCH_SIZE = 256


def build_market_embeddings() -> pd.DataFrame:
    """Embed unique market questions and save as parquet.

    Steps:
        1. Load markets_clean.parquet, extract unique questions per market_id
        2. Embed each unique question string with sentence-transformers
        3. Reduce 384-d embeddings to 16-d via PCA
        4. Save {market_id, emb_0 .. emb_15} to market_embeddings.parquet
    """
    from sentence_transformers import SentenceTransformer

    logger.info(f"Loading markets from {MARKETS_PATH}")
    markets = pd.read_parquet(MARKETS_PATH, columns=["market_id", "question"])

    # One embedding per unique question text -- many market_ids share the same
    # question (e.g. Yes/No outcomes of the same event).
    question_lookup = markets.drop_duplicates("market_id").set_index("market_id")["question"]
    unique_questions = question_lookup.unique()
    logger.info(f"  {len(question_lookup)} market_ids, {len(unique_questions)} unique questions")

    # --- Embed ---
    logger.info(f"Loading sentence-transformer model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    logger.info("Encoding questions...")
    embeddings_raw = model.encode(
        unique_questions.tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    # embeddings_raw: (n_unique, 384)

    # Map question text -> raw embedding
    q_to_emb = {q: emb for q, emb in zip(unique_questions, embeddings_raw)}

    # Build full embedding matrix aligned to market_ids
    market_ids = question_lookup.index.tolist()
    full_matrix = np.stack([q_to_emb[question_lookup[mid]] for mid in market_ids])
    logger.info(f"Full embedding matrix: {full_matrix.shape}")

    # --- PCA reduction ---
    logger.info(f"Reducing {full_matrix.shape[1]}d -> {PCA_DIM}d via PCA")
    pca = PCA(n_components=PCA_DIM, random_state=42)
    reduced = pca.fit_transform(full_matrix)
    variance_explained = pca.explained_variance_ratio_.sum()
    logger.info(f"  PCA variance explained: {variance_explained:.3f}")

    # --- Save ---
    emb_cols = [f"emb_{i}" for i in range(PCA_DIM)]
    df_out = pd.DataFrame(reduced, columns=emb_cols)
    df_out.insert(0, "market_id", market_ids)

    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(EMBEDDINGS_PATH, index=False)
    logger.info(f"Saved embeddings to {EMBEDDINGS_PATH}  ({len(df_out)} rows)")

    return df_out


def load_market_embeddings() -> pd.DataFrame:
    """Load pre-computed market embeddings from parquet.

    Returns DataFrame with columns: market_id, emb_0 .. emb_15
    """
    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Market embeddings not found at {EMBEDDINGS_PATH}. "
            "Run `python -m src.ml.text_features` to generate them."
        )
    return pd.read_parquet(EMBEDDINGS_PATH)


if __name__ == "__main__":
    build_market_embeddings()
