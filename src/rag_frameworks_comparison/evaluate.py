from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, astuple, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from rag_frameworks_comparison.cache import inputs_fingerprint
from rag_frameworks_comparison.config import (
    CORPUS_PATH,
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    RESULTS_PATH,
    RetrieverConfig,
)

if TYPE_CHECKING:
    from rag_frameworks_comparison.retrievers.base import (
        BaseNativeRetriever,
        BaseRetriever,
    )

logger = logging.getLogger(__name__)


@dataclass
class Corpus:
    chunks: list[dict]
    ground_truth: dict
    titles: list[str]


@dataclass
class Docs:
    documents: list[dict]
    ground_truth: dict


@dataclass
class MyEmbeddings:
    chunk_embeds: np.ndarray
    query_embeds: np.ndarray


@dataclass
class Metrics:
    recall_at_k: float
    all_gold_at_k: float
    hit_at_k: float
    rr: float


METRIC_NAMES = [f.name for f in fields(Metrics)]


def load_corpus_and_embeds(
    dataset_name: str, embedding_model: str = EMBEDDING_MODEL
) -> tuple[Corpus, MyEmbeddings]:

    chunks = json.loads(
        (Path(CORPUS_PATH) / dataset_name / "chunks.json").read_text(encoding="utf-8")
    )
    gt = json.loads(
        (Path(CORPUS_PATH) / dataset_name / "ground_truth.json").read_text(encoding="utf-8")
    )

    titles = [c["title"] for c in chunks]

    chunk_embeddings: np.ndarray = np.load(
        Path(EMBEDDINGS_PATH) / embedding_model / dataset_name / "embeddings.npy"
    )
    query_embeddings: np.ndarray = np.load(
        Path(EMBEDDINGS_PATH) / embedding_model / dataset_name / "query_embeddings.npy"
    )

    if len(chunks) != chunk_embeddings.shape[0] or len(gt) != query_embeddings.shape[0]:
        raise ValueError("Embeddings shape does not match the length of corpus")

    meta_file = (
        Path(EMBEDDINGS_PATH) / embedding_model / dataset_name / "embedding_meta.json"
    )
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    questions = [item["question"] for item in gt.values()]
    if meta.get("inputs_sha256") != inputs_fingerprint(chunks, questions):
        raise ValueError(
            f"Embeddings in {meta_file.parent} were not built from the current corpus, "
            "run embedding.py again"
        )

    return (
        Corpus(chunks, gt, titles),
        MyEmbeddings(chunk_embeddings, query_embeddings),
    )


def load_docs_and_gt(dataset_name: str) -> Docs:
    corpus_dir = Path(CORPUS_PATH) / dataset_name
    docs = json.loads((corpus_dir / "docs.json").read_text(encoding="utf-8"))
    gt = json.loads((corpus_dir / "ground_truth.json").read_text(encoding="utf-8"))
    return Docs(docs, gt)


def retrieve(
    query_idx: int, n: int, chunk_embeddings: np.ndarray, query_embeddings: np.ndarray
) -> list[int]:
    """Return indices of n chunks. Indices are sorted based on cosinus sim"""
    scores = chunk_embeddings @ query_embeddings[query_idx]
    return np.argsort(-scores)[:n].tolist()


def chunks_to_titles(chunk_idxs: list[int], titles: list[str], k: int) -> list[str]:
    unique_titles_sorted = []
    seen_titles = set()
    for i in chunk_idxs:
        t = titles[i]
        if t in seen_titles:
            continue
        seen_titles.add(t)
        unique_titles_sorted.append(t)
        if len(unique_titles_sorted) == k:
            break

    return unique_titles_sorted


def score(retrieved_k_titles: list[str], gt_titles: list[str]) -> Metrics:
    gt_set = set(gt_titles)
    common = set(retrieved_k_titles) & gt_set

    recall = len(common) / len(gt_set) if gt_titles else 0.0
    all_gold = 1.0 if gt_set and common == gt_set else 0.0
    hit = 1.0 if common else 0.0
    rr = next(
        (1 / (r + 1) for r, t in enumerate(retrieved_k_titles) if t in gt_set), 0.0
    )
    return Metrics(recall_at_k=recall, all_gold_at_k=all_gold, hit_at_k=hit, rr=rr)


def query_record(
    qid: str, item: dict, top_titles: list[str], metrics: Metrics, latency_s: float
) -> dict:
    return {
        "qid": qid,
        "question": item["question"],
        "type": item.get("type"),
        "gold_titles": item["supporting_titles"],
        "retrieved_titles": top_titles,
        **asdict(metrics),
        "latency_s": latency_s,
    }


def save_per_query(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def unit_level_record(chunks: list[dict], gt_titles: list[str]) -> dict:
    """Score everything inside the retrieved units, without the cut to k titles"""
    titles = [c["title"] for c in chunks]
    return {
        **asdict(score(titles, gt_titles)),
        "n_titles": len(titles),
        "n_tokens": sum(c["n_tokens"] for c in chunks),
    }


def run(
    retriever: BaseRetriever,
    framework_name: str,
    dataset_name: str,
    embedding_model: str,
    corpus: Corpus,
    k: int = RetrieverConfig.K,
    n_chunks: int = RetrieverConfig.N_CHUNKS,
):
    qids = list(corpus.ground_truth)
    res, latencies, records = [], [], []
    for qi, q in enumerate(qids):
        t0 = time.perf_counter()
        chunks_idxs = retriever.retrieve(qi, n_chunks)
        latencies.append(time.perf_counter() - t0)
        top_titles = chunks_to_titles(chunks_idxs, corpus.titles, k)
        item = corpus.ground_truth[q]
        metrics = score(top_titles, item["supporting_titles"])
        res.append(astuple(metrics))
        record = query_record(q, item, top_titles, metrics, latencies[-1])
        record["retrieved_chunks"] = [
            {"chunk_id": i, "title": corpus.titles[i]} for i in chunks_idxs
        ]
        records.append(record)
    res = np.array(res)
    latencies = np.array(latencies)
    results_dir = Path(RESULTS_PATH) / embedding_model / dataset_name / "controlled"
    results_dir.mkdir(parents=True, exist_ok=True)
    np.save(results_dir / f"{framework_name}.npy", res)
    np.save(results_dir / f"{framework_name}_latency.npy", latencies)
    save_per_query(results_dir / f"{framework_name}_per_query.jsonl", records)

    logger.info(f"{framework_name}, {dict(zip(METRIC_NAMES, res.mean(0).round(3)))}")
    logger.info(
        f"latency: mean={latencies.mean() * 1000:.2f} ms, "
        f"p95={np.percentile(latencies, 95) * 1000:.2f} ms"
    )
    return res


def run_native(
    retriever: BaseNativeRetriever,
    framework_name: str,
    dataset_name: str,
    embedding_model: str,
    docs: Docs,
    k: int = RetrieverConfig.K,
):
    qids = list(docs.ground_truth)
    res, latencies, records = [], [], []
    for q in qids:
        query = docs.ground_truth[q]["question"]
        t0 = time.perf_counter()
        chunks = retriever.retrieve(query, k)
        titles = [c["title"] for c in chunks]
        top_titles = chunks_to_titles(range(len(titles)), titles, k)
        latencies.append(time.perf_counter() - t0)

        item = docs.ground_truth[q]
        metrics = score(top_titles, item["supporting_titles"])
        res.append(astuple(metrics))
        record = query_record(q, item, top_titles, metrics, latencies[-1])
        record["retrieved_chunks"] = chunks
        # only retrievers that return whole units (LongRAG) set unit_id
        if chunks and "unit_id" in chunks[0]:
            record["unit_level"] = unit_level_record(chunks, item["supporting_titles"])
        records.append(record)
    res = np.array(res)
    latencies = np.array(latencies)
    results_dir = Path(RESULTS_PATH) / embedding_model / dataset_name / "native"
    results_dir.mkdir(parents=True, exist_ok=True)
    np.save(results_dir / f"{framework_name}.npy", res)
    np.save(results_dir / f"{framework_name}_latency.npy", latencies)
    save_per_query(results_dir / f"{framework_name}_per_query.jsonl", records)

    logger.info(f"{framework_name}, {dict(zip(METRIC_NAMES, res.mean(0).round(3)))}")
    logger.info(
        f"latency: mean={latencies.mean() * 1000:.2f} ms, "
        f"p95={np.percentile(latencies, 95) * 1000:.2f} ms"
    )
    unit_records = [r["unit_level"] for r in records if "unit_level" in r]
    if unit_records:
        means = {
            key: round(float(np.mean([u[key] for u in unit_records])), 3)
            for key in unit_records[0]
        }
        logger.info(f"{framework_name}, whole units (not cut to {k} titles): {means}")
    return res
