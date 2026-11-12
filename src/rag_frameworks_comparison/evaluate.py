import json
from pathlib import Path

import numpy as np

from config import CORPUS_PATH, EMBEDDINGS_PATH


def load_corpus_and_embeds() -> tuple[list[dict], list[dict], np.ndarray, np.ndarray]:

    chunks = json.loads((Path(CORPUS_PATH) / "chunks.json").read_text(encoding="utf-8"))
    gt = json.loads(
        (Path(CORPUS_PATH) / "ground_truth.json").read_text(encoding="utf-8")
    )

    chunk_embeddings: np.ndarray = np.load(EMBEDDINGS_PATH / "embeddings.npy")
    query_embeddings: np.ndarray = np.load(EMBEDDINGS_PATH / "query_embeddings.npy")

    if len(chunks) != chunk_embeddings.shape[0] or len(gt) != query_embeddings.shape[0]:
        raise ValueError("Embeddings shape does not match the length of corpus")

    return chunks, gt, chunk_embeddings, query_embeddings


def retrieve(
    question_id: int, n: int, chunk_embeddings: np.ndarray, query_embeddings: np.ndarray
) -> list[int]:
    """Return indices of n chunks. Indices are sorted based on cosinus sim"""
    scores = chunk_embeddings @ query_embeddings[question_id]
    return np.argsort(-scores)[:n].tolist()
