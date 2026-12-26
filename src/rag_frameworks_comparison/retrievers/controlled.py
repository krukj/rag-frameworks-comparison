import json
import re
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np
from flashrag.config import Config
from flashrag.utils import get_retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import QueryBundle, TextNode
from rank_bm25 import BM25Okapi

from rag_frameworks_comparison.cache import fingerprint, is_fresh
from rag_frameworks_comparison.config import (
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    RetrieverConfig,
)
from rag_frameworks_comparison.evaluate import MyEmbeddings
from rag_frameworks_comparison.retrievers.base import BaseRetriever


class NumpyRetriever(BaseRetriever):
    def __init__(self, embeds: MyEmbeddings, dataset: str):
        super().__init__(embeds, dataset)

    def retrieve(self, query_idx: int, n: int) -> list[int]:
        scores = self.chunk_embeds @ self.query_embeds[query_idx]
        return np.argsort(-scores)[:n].tolist()


class LlamaRetriever(BaseRetriever):
    def __init__(self, embeds: MyEmbeddings, dataset: str, chunks: list[dict]):
        super().__init__(embeds, dataset)
        self.nodes: list[TextNode] = []

        for i, chunk in enumerate(chunks):
            node = TextNode(
                text=chunk["text"], metadata={"chunk_idx": i, "title": chunk["title"]}
            )
            node.embedding = self.chunk_embeds[i].tolist()
            self.nodes.append(node)

        self.embed_model = MockEmbedding(self.chunk_embeds.shape[1])
        self.index = VectorStoreIndex(self.nodes, embed_model=self.embed_model)

        self.retriever = None

    def retrieve(self, query_idx: int, n: int) -> list[int]:
        if self.retriever is None or self.retriever.similarity_top_k != n:
            self.retriever = self.index.as_retriever(similarity_top_k=n)

        query_embed = self.query_embeds[query_idx]

        bundle = QueryBundle(query_str="", embedding=query_embed)
        nodes_retrieved = self.retriever.retrieve(bundle)

        chunk_idxs = [node.metadata["chunk_idx"] for node in nodes_retrieved]

        return chunk_idxs


class PrecomputedEmbeddings(Embeddings):
    def __init__(self, documents, chunk_embeds):
        self.vectors = {
            doc.page_content: vector.tolist()
            for doc, vector in zip(documents, chunk_embeds)
        }

    def embed_documents(self, texts):
        return [self.vectors[text] for text in texts]

    def embed_query(self, text):
        raise NotImplementedError("Use precomputed query embeddings instead.")


class LangChainRetriever(BaseRetriever):
    def __init__(self, embeds: MyEmbeddings, dataset: str, chunks: list[dict]):
        super().__init__(embeds, dataset)
        self.documents = [
            Document(
                page_content=chunk["text"],
                metadata={"chunk_idx": i, "title": chunk["title"]},
            )
            for i, chunk in enumerate(chunks)
        ]
        self.embed_model = PrecomputedEmbeddings(self.documents, self.chunk_embeds)
        self.vector_store = InMemoryVectorStore(embedding=self.embed_model)

        self.vector_store.add_documents(self.documents)

    def retrieve(self, query_idx: int, n: int) -> list[int]:
        results = self.vector_store.similarity_search_by_vector(
            embedding=self.query_embeds[query_idx].tolist(),
            k=n,
        )

        return [doc.metadata["chunk_idx"] for doc in results]


class PrecomputedFlashRAGEncoder:
    """Instead of STEncoder in FlashRAG. Return vectors instead of running the model"""

    def __init__(self, query_embeds: np.ndarray):
        self.query_embeds = query_embeds.astype(np.float32)

    def encode(self, query_list: str | list[str], is_query: bool = True) -> np.ndarray:
        if isinstance(query_list, str):
            query_list = [query_list]
        idxs = [int(q) for q in query_list]
        return self.query_embeds[idxs]


class FlashRAGRetriever(BaseRetriever):
    def __init__(
        self,
        embeds: MyEmbeddings,
        dataset: str,
        chunks: list[dict],
        embedding_model: str = EMBEDDING_MODEL,
    ):
        super().__init__(embeds, dataset)
        cache_dir = Path(EMBEDDINGS_PATH) / embedding_model / dataset
        corpus_file = cache_dir / "chunks_flashrag.jsonl"
        index_file = cache_dir / "flat_ip.index"
        self._prepare_files(chunks, self.chunk_embeds, corpus_file, index_file)

        config_dict = {
            "index_path": str(index_file),
            "corpus_path": str(corpus_file),
            "retrieval_method": embedding_model,
            "model2path": {embedding_model: embedding_model},
            "retrieval_topk": RetrieverConfig.K,
            "use_sentence_transformer": True,
            "retrieval_use_fp16": False,
        }

        config = Config(config_dict=config_dict)
        fake_encoder = PrecomputedFlashRAGEncoder(self.query_embeds)
        with patch("flashrag.retriever.retriever.STEncoder", return_value=fake_encoder):
            self.retriever = get_retriever(config)

    @staticmethod
    def _prepare_files(
        chunks: list[dict],
        chunk_embeds: np.ndarray,
        corpus_file: Path,
        index_file: Path,
    ):
        embeds = chunk_embeds.astype(np.float32)
        stamp = index_file.with_suffix(".sha256")
        expected = fingerprint(
            *[part for c in chunks for part in (c["title"], c["text"])],
            embeds.tobytes(),
        )
        if is_fresh(stamp, expected, corpus_file, index_file):
            return

        # an interrupted rebuild must not look up to date
        stamp.unlink(missing_ok=True)
        corpus_file.parent.mkdir(parents=True, exist_ok=True)
        with corpus_file.open("w", encoding="utf-8") as f:
            for i, c in enumerate(chunks):
                row = {"id": str(i), "contents": c["text"], "title": c["title"]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        index = faiss.IndexFlatIP(embeds.shape[1])
        index.add(embeds)
        faiss.write_index(index, str(index_file))
        stamp.write_text(expected, encoding="utf-8")

    def retrieve(self, query_idx: int, n: int) -> list[int]:
        docs = self.retriever.search(str(query_idx), num=n)
        return [int(d["id"]) for d in docs]

class BM25Retriever:
    def __init__(self, chunks: list[dict], questions: list[str], dataset: str):
        self.dataset = dataset
        self.questions = questions
        tokenized_corpus = [self.tokenize(chunk["text"])for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def retrieve(self, query_idx: int, n: int) -> list[int]:
        query = self.questions[query_idx]
        scores = self.bm25.get_scores(self.tokenize(query))

        return np.argsort(-scores)[:n].tolist()
