import json
from pathlib import Path

import faiss
import numpy as np
from flashrag.config import Config
from flashrag.utils import get_retriever
from sentence_transformers import SentenceTransformer

from rag_frameworks_comparison.cache import fingerprint, is_fresh
from rag_frameworks_comparison.config import (
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    DataConfig,
    RetrieverConfig,
)
from rag_frameworks_comparison.retrievers.base import BaseNativeRetriever


class NativeFlashRAGRetriever(BaseNativeRetriever):
    def __init__(
        self,
        docs: list[dict],
        dataset: str,
        embedding_model: str = EMBEDDING_MODEL,
        chunk_words: int = DataConfig.CHUNK_WORDS,
    ):
        super().__init__(docs, dataset)

        cache_dir = Path(EMBEDDINGS_PATH) / embedding_model / dataset
        corpus_file = cache_dir / "native_chunks_flashrag.jsonl"
        index_file = cache_dir / "native_flat_ip.index"
        self._prepare_files(docs, corpus_file, index_file, chunk_words, embedding_model)

        config_dict = {
            "index_path": str(index_file),
            "corpus_path": str(corpus_file),
            # FlashRAG picks the query instruction (e5, bge) from this name
            "retrieval_method": embedding_model,
            "model2path": {embedding_model: embedding_model},
            "retrieval_topk": RetrieverConfig.K,
            "use_sentence_transformer": True,
            "retrieval_use_fp16": False,
        }

        config = Config(config_dict=config_dict)
        self.retriever = get_retriever(config)

    @staticmethod
    def _chunk_words(text: str, max_words: int) -> list[str]:
        words = text.split()
        if not words:
            return []
        return [
            " ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)
        ]

    @classmethod
    def _prepare_files(
        cls,
        docs: list[dict],
        corpus_file: Path,
        index_file: Path,
        chunk_size: int,
        embedding_model: str,
    ) -> None:
        stamp = index_file.with_suffix(".sha256")
        expected = fingerprint(
            embedding_model,
            str(chunk_size),
            *[part for d in docs for part in (d["title"], d["text"])],
        )
        if not is_fresh(stamp, expected, corpus_file, index_file):
            # an interrupted rebuild must not look up to date
            stamp.unlink(missing_ok=True)
            rows = []
            for d in docs:
                for chunk_text in cls._chunk_words(d["text"], chunk_size):
                    rows.append(
                        {
                            "id": str(len(rows)),
                            "contents": f"{d['title']}\n{chunk_text}",
                            "title": d["title"],
                        }
                    )

            corpus_file.parent.mkdir(parents=True, exist_ok=True)
            with corpus_file.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            embed_model = SentenceTransformer(embedding_model)
            embeds = embed_model.encode(
                [r["contents"] for r in rows],
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=True,
            ).astype(np.float32)
            index_file.parent.mkdir(parents=True, exist_ok=True)
            index = faiss.IndexFlatIP(embeds.shape[1])
            index.add(embeds)
            faiss.write_index(index, str(index_file))
            stamp.write_text(expected, encoding="utf-8")

    def retrieve(self, query: str, k: int) -> list[dict]:
        docs = self.retriever.search(query, num=RetrieverConfig.K)
        return [{"title": d["title"], "text": d["contents"]} for d in docs]
