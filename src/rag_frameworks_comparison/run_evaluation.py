import argparse
import logging
import time

from rag_frameworks_comparison.config import DATASETS, FRAMEWORKS, BASELINES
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


def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["controlled", "native"],
        required=True,
        help="Mode in which you want to run experiments.",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        choices=list(DATASETS.keys()),
        required=True,
        help="Dataset to run experiment on.",
    )
    parser.add_argument(
        "-fr",
        "--framework",
        choices=FRAMEWORKS + BASELINES,
        nargs="+",
        help="Framework(s) to run experiment on",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = args.dataset

    if args.mode == "controlled":
        corpus, embeds = load_corpus_and_embeds(dataset)
        chunks = corpus.chunks
        questions = [item["question"] for item in corpus.ground_truth.values()]
        builders = {
            "numpy": lambda: NumpyRetriever(embeds, dataset),
            "llama_index": lambda: LlamaRetriever(embeds, dataset, chunks),
            "langchain": lambda: LangChainRetriever(embeds, dataset, chunks),
            "flashrag": lambda: FlashRAGRetriever(embeds, dataset, chunks),
            "bm25": lambda: BM25Retriever(chunks, questions, dataset),
        }
        selected = args.framework or list(builders.keys())

        for name in selected:
            if name not in builders:
                continue
            t0 = time.perf_counter()
            retriever = builders[name]()
            init_s = time.perf_counter() - t0
            logger.info(f"{name} (init time: {init_s:.3f}s)")
            retriever.retrieve(0, 5)
            run(retriever, name, dataset, corpus)

    elif args.mode == "native":
        docs = load_docs_and_gt(dataset)
        builders = {
            "llama_index": lambda: NativeLlamaRetriver(docs.documents, dataset),
            "langchain": lambda: NativeLangChainRetriever(docs.documents, dataset),
            "flashrag": lambda: NativeFlashRAGRetriever(docs.documents, dataset),
        }
        selected = args.framework or list(builders.keys())

        for name in selected:
            if name not in builders:
                continue
            t0 = time.perf_counter()
            retriever = builders[name]()
            init_s = time.perf_counter() - t0
            logger.info(f"{name} (init time: {init_s:.3f}s)")
            retriever.retrieve("warmup query", 5)
            run_native(retriever, name, dataset, docs)


if __name__ == "__main__":
    main()
