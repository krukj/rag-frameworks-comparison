import json
from pathlib import Path

from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_frameworks_comparison.config import CORPUS_PATH, SEED, DataConfig


def build_corpus(
    corpus_dir: str | None, dataset: str = "HOTPOTQA"
) -> tuple[list[Document], dict]:
    ds = load_dataset(
        path=DataConfig.HOTPOTQA["path"],
        name=DataConfig.HOTPOTQA["name"],
        split=DataConfig.HOTPOTQA["split"],
    )
    ds_sample = ds.shuffle(seed=SEED).select(range(DataConfig.QUESTIONS_N))

    docs = []
    ground_truth = {}
    source = DataConfig.HOTPOTQA["path"]
    seen = {}
    for item in ds_sample:
        q_id = item["id"]
        context = item["context"]
        ground_truth[q_id] = {
            "question": item["question"],
            "type": item["type"],
            "supporting_titles": sorted(set(item["supporting_facts"]["title"])),
        }
        for title, sentences in zip(context["title"], context["sentences"]):
            if title not in seen:
                seen[title] = Document(
                    page_content=" ".join(sentences),
                    metadata={"source": source, "title": title},
                )

    docs = list(seen.values())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=DataConfig.CHUNK_SIZE,
        chunk_overlap=DataConfig.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)

    for i, c in enumerate(chunks):
        c.page_content = f"Title: {c.metadata['title']}\n{c.page_content}"
        c.metadata["chunk_id"] = i

    if corpus_dir:
        out = Path(corpus_dir)
        out = out / dataset
        out.mkdir(parents=True, exist_ok=True)
        (out / "chunks.json").write_text(
            json.dumps(
                [{"text": c.page_content, **c.metadata} for c in chunks],
                ensure_ascii=False,
                indent=3,
            )
        )
        (out / "ground_truth.json").write_text(
            json.dumps(ground_truth, ensure_ascii=False, indent=3)
        )
        (out / "docs.json").write_text(
            json.dumps(
                [{"text": d.page_content, "title": d.metadata["title"]} for d in docs],
                ensure_ascii=False,
                indent=2,
            )
        )
    print(f"Unique paragraphs: {len(docs)}")
    print(f"Chunks: {len(chunks)}")
    return chunks, ground_truth


if __name__ == "__main__":
    build_corpus(CORPUS_PATH)
