import logging
import time

from rag_frameworks_comparison.evaluate import load_corpus_and_embeds, run
from rag_frameworks_comparison.retrievers import (
    FlashRAGRetriever,
    LangChainRetriever,
    LlamaRetriever,
    NumpyRetriever,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def main():
    corpus, embeds = load_corpus_and_embeds()
    chunks = corpus.chunks

    retriever_builders = {
        "numpy": lambda: NumpyRetriever(embeds),
        "llama_index": lambda: LlamaRetriever(embeds, chunks),
        "langchain": lambda: LangChainRetriever(embeds, chunks),
        "flashrag": lambda: FlashRAGRetriever(embeds, chunks),
    }

    for name, build in retriever_builders.items():
        t0 = time.perf_counter()
        retriever = build()
        init_s = time.perf_counter() - t0
        logger.info(f"{name} (init time: {init_s:.3f}s)")
        retriever.retrieve(0, 5)
        run(retriever.retrieve, name, corpus)

if __name__ == "__main__":
    main()