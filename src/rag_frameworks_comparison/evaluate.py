import json
import time
from collections.abc import Callable
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy as np

from config import CORPUS_PATH, EMBEDDINGS_PATH, RESULTS_PATH, RetrieverConfig


@dataclass
class Corpus:
    chunks: list[dict]
    ground_truth: dict
    titles: list[str]


@dataclass
class Embeddings:
    chunk_embeds: np.ndarray
    query_embeds: np.ndarray


@dataclass
class Metrics:
    recall_at_k: float
    all_gold_at_k: float
    hit_at_k: float
    rr: float


METRIC_NAMES = [f.name for f in fields(Metrics)]


def load_corpus_and_embeds() -> tuple[Corpus, Embeddings]:

    chunks = json.loads((Path(CORPUS_PATH) / "chunks.json").read_text(encoding="utf-8"))
    gt = json.loads(
        (Path(CORPUS_PATH) / "ground_truth.json").read_text(encoding="utf-8")
    )
    titles = [c["title"] for c in chunks]

    chunk_embeddings: np.ndarray = np.load(Path(EMBEDDINGS_PATH) / "embeddings.npy")
    query_embeddings: np.ndarray = np.load(
        Path(EMBEDDINGS_PATH) / "query_embeddings.npy"
    )

    if len(chunks) != chunk_embeddings.shape[0] or len(gt) != query_embeddings.shape[0]:
        raise ValueError("Embeddings shape does not match the length of corpus")
    return Corpus(chunks, gt, titles), Embeddings(chunk_embeddings, query_embeddings)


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


def run(
    retrieve_func: Callable[[int, int], list[int]],
    framework_name: str,
    corpus: Corpus,
    k: int = RetrieverConfig.K,
    n_chunks: int = RetrieverConfig.N_CHUNKS,
):
    qids = list(corpus.ground_truth)
    res, latencies = [], []
    for qi, q in enumerate(qids):
        t0 = time.perf_counter()
        chunks_idxs = retrieve_func(qi, n_chunks)
        latencies.append(time.perf_counter() - t0)
        top_titles = chunks_to_titles(chunks_idxs, corpus.titles, k)
        gt = corpus.ground_truth[q]["supporting_titles"]
        res.append(astuple(score(top_titles, gt)))
    res = np.array(res)
    latencies = np.array(latencies)
    results_dir = Path(RESULTS_PATH)
    results_dir.mkdir(exist_ok=True)
    np.save(results_dir / f"{framework_name}.npy", res)
    np.save(results_dir / f"{framework_name}_latency.npy", latencies)

    print(framework_name, dict(zip(METRIC_NAMES, res.mean(0).round(3))))
    print(
        f"latency: mean={latencies.mean() * 1000:.2f} ms, "
        f"p95={np.percentile(latencies, 95) * 1000:.2f} ms"
    )
    return res


if __name__ == "__main__":
    corpus, embeds = load_corpus_and_embeds()

    run(
        lambda qi, n: retrieve(qi, n, embeds.chunk_embeds, embeds.query_embeds),
        "numpy_baseline",
        corpus,
    )
