import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from langchain_huggingface import HuggingFaceEmbeddings

from rag_frameworks_comparison.cache import inputs_fingerprint
from rag_frameworks_comparison.config import (
    CORPUS_PATH,
    DATASETS,
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
)

logger = logging.getLogger(__name__)

def create_embeddings(
    chunks: list[dict],
    questions: list[str],
    output_dir: str,
    dataset_name: str,
    embedding_model: str = EMBEDDING_MODEL,
):
    logger.info(f"Creating embeddings for chunks and questions in dataset {dataset_name}")
    model = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={"model_kwargs": {"dtype": torch.float32}},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )

    t0 = time.perf_counter()
    doc_vecs = np.asarray(
        model.embed_documents([c["text"] for c in chunks]), dtype=np.float32
    )
    doc_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    q_vecs = np.asarray([model.embed_query(q) for q in questions], dtype=np.float32)
    q_time = time.perf_counter() - t0

    out = Path(output_dir) / embedding_model / dataset_name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", doc_vecs)
    np.save(out / "query_embeddings.npy", q_vecs)
    (out / "embedding_meta.json").write_text(
        json.dumps(
            {
                "model": embedding_model,
                "inputs_sha256": inputs_fingerprint(chunks, questions),
                "dim": int(doc_vecs.shape[1]),
                "n_chunks": len(chunks),
                "doc_embed_s": doc_time,
                "n_queries": len(questions),
                "query_embed_s": q_time,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=EMBEDDING_MODEL, help="Embedding model.")
    model_name = parser.parse_args().model

    for name in DATASETS:
        chunks = json.loads(
            (Path(CORPUS_PATH) / name / "chunks.json").read_text(encoding="utf-8")
        )
        gt = json.loads(
            (Path(CORPUS_PATH) / name / "ground_truth.json").read_text(encoding="utf-8")
        )
        q_ids = list(gt)
        create_embeddings(
            chunks, [gt[q]["question"] for q in q_ids], EMBEDDINGS_PATH, name, model_name
        )
