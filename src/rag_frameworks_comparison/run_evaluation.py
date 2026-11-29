import logging
import time

from rag_frameworks_comparison.evaluate import (
    load_corpus_and_embeds,
    load_docs_and_gt,
    run,
    run_native,
)
from rag_frameworks_comparison.retrievers.controlled import (
    FlashRAGRetriever,
    LangChainRetriever,
    LlamaRetriever,
    NumpyRetriever,
    BM25Retriever,
)
from rag_frameworks_comparison.retrievers.native import *

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def main():
    dataset = "HOTPOTQA"
    corpus, embeds = load_corpus_and_embeds(dataset)
    questions = [item["question"] for item in corpus.ground_truth.values()]
    chunks = corpus.chunks
    docs = load_docs_and_gt(dataset)

    retrievers = {
        "numpy": NumpyRetriever(embeds, dataset),
        "llama_index": LlamaRetriever(embeds, dataset, chunks),
        "langchain": LangChainRetriever(embeds, dataset, chunks),
        "flashrag": FlashRAGRetriever(embeds, dataset, chunks),
        "bm25": BM25Retriever(chunks, questions, dataset),
    }

    for name, retriever in retrievers.items():
        t0 = time.perf_counter()
        init_s = time.perf_counter() - t0
        logger.info(f"{name} (init time: {init_s:.3f}s)")
        retriever.retrieve(0, 5)
        run(retriever, name, dataset, corpus)

    # native_retrievers = {
    #     "llama_index": NativeLlamaRetriver(docs, dataset),
    #     "langchain": NativeLangChainRetriever(docs, dataset),
    #     "flashrag": NativeFlashRAGRetriever(docs, dataset),
    # }

    # for name, retriever in native_retrievers.items():
    #     t0 = time.perf_counter()
    #     init_s = time.perf_counter() - t0
    #     logger.info(f"{name} (init time: {init_s:.3f}s)")
    #     retriever.retrieve(0, 5)
    #     run_native(retriever, name, dataset, docs)


if __name__ == "__main__":
    main()
