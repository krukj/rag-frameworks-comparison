"""LongRAG long retriever (https://github.com/TIGER-AI-Lab/LongRAG), retrieval only.

Deviations from the original:
- the shared embedding model is used instead of bge-large-en-v1.5 with Tevatron,
- HotpotQA grouping is taken from the released corpus and restricted to our documents,
  QASPER and NQ use one document per unit,
- passages do not cross document boundaries, so titles can be ranked inside a unit.
"""

import html
import json
import logging
from pathlib import Path

import numpy as np
from datasets import load_dataset
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from rag_frameworks_comparison.cache import fingerprint
from rag_frameworks_comparison.config import (
    CORPUS_PATH,
    EMBEDDING_MODEL,
    LONGRAG_CORPUS,
    DataConfig,
    RetrieverConfig,
)
from rag_frameworks_comparison.retrievers.base import BaseNativeRetriever

logger = logging.getLogger(__name__)


def _normalize_title(title: str) -> str:
    return html.unescape(title).replace("_", " ").strip()


def load_unit_ids(dataset: str, titles: list[str]) -> list[int]:
    """Return the unit of every title. Titles with equal numbers share a unit"""
    if dataset not in LONGRAG_CORPUS.configs:
        return list(range(len(titles)))

    units_file = Path(CORPUS_PATH) / dataset / "longrag_units.json"
    expected = fingerprint(LONGRAG_CORPUS.revision, *titles)
    if units_file.exists():
        cached = json.loads(units_file.read_text(encoding="utf-8"))
        if cached["inputs_sha256"] == expected:
            return cached["unit_ids"]

    released = load_dataset(
        LONGRAG_CORPUS.path,
        LONGRAG_CORPUS.configs[dataset],
        split="train",
        revision=LONGRAG_CORPUS.revision,
    ).select_columns(["corpus_id", "titles"])
    wanted = {_normalize_title(t) for t in titles}
    found = {}
    for row in released:
        for title in row["titles"]:
            key = _normalize_title(title)
            if key in wanted:
                found[key] = row["corpus_id"]

    unit_ids = [
        found.get(_normalize_title(t), -(i + 1)) for i, t in enumerate(titles)
    ]
    logger.info(
        f"{len(found)}/{len(titles)} documents found in the LongRAG corpus, "
        f"{len(set(unit_ids))} units"
    )
    units_file.parent.mkdir(parents=True, exist_ok=True)
    units_file.write_text(
        json.dumps({"inputs_sha256": expected, "unit_ids": unit_ids}), encoding="utf-8"
    )
    return unit_ids


def rank_units(
    passage_scores: np.ndarray,
    passage_docs: np.ndarray,
    unit_ids: list[int],
    n_units: int,
) -> list[list[int]]:
    """Score a unit by its best passage. Return document indices of the n_units best
    units, the documents of each unit ordered by their own best passage"""
    doc_scores = np.full(len(unit_ids), -np.inf)
    np.maximum.at(doc_scores, passage_docs, passage_scores)

    units: dict[int, list[int]] = {}
    for doc in np.argsort(-doc_scores, kind="stable").tolist():
        units.setdefault(unit_ids[doc], []).append(doc)
    return list(units.values())[:n_units]


class NativeLongRAGRetriever(BaseNativeRetriever):
    def __init__(
        self, docs: list[dict], dataset: str, embedding_model: str = EMBEDDING_MODEL
    ):
        super().__init__(docs, dataset)
        self.unit_ids = load_unit_ids(dataset, [d["title"] for d in docs])
        self.model = SentenceTransformer(embedding_model)

        splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            self.model.tokenizer,
            chunk_size=DataConfig.LONGRAG_PASSAGE_TOKENS,
            chunk_overlap=0,
        )
        passages, passage_docs = [], []
        self.doc_tokens = []
        for i, d in enumerate(docs):
            for passage in splitter.split_text(d["text"]):
                passages.append(f"Title: {d['title']}\nText: {passage}")
                passage_docs.append(i)
            self.doc_tokens.append(
                len(self.model.tokenizer.encode(d["text"], add_special_tokens=False))
            )

        self.passage_docs = np.array(passage_docs)
        self.passage_embeds = self.model.encode(
            passages,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=True,
        ).astype(np.float32)

    def retrieve(self, query: str, k: int) -> list[dict]:
        """Return every document of the k best units, best unit first. The caller cuts
        the list to k titles; the whole list is what the unit-level metrics use"""
        query_embed = self.model.encode(query, normalize_embeddings=True).astype(
            np.float32
        )
        units = rank_units(
            self.passage_embeds @ query_embed,
            self.passage_docs,
            self.unit_ids,
            RetrieverConfig.K,
        )
        return [
            {
                "title": self.docs[doc]["title"],
                "text": self.docs[doc]["text"],
                "unit_id": self.unit_ids[doc],
                "n_tokens": self.doc_tokens[doc],
            }
            for unit in units
            for doc in unit
        ]
