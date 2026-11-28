import json
import logging
from pathlib import Path

from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_frameworks_comparison.config import (
    CORPUS_PATH,
    DATASETS,
    SEED,
    DataConfig,
)

logger = logging.getLogger(__name__)


def build_corpus(
    corpus_dir: str | None, dataset_name: str
) -> tuple[list[Document], dict]:

    logger.info(
        f"Building corpus and saving questions + answers for dataset {dataset_name}"
    )
    dataset = DATASETS[dataset_name]
    ds = load_dataset(
        path=dataset.path,
        name=dataset.name,
        split=dataset.split,
        revision=dataset.revision,
    )
    # TODO add stratified sampling for HOTPOTQA
    ds_sample = ds.shuffle(seed=SEED).select(range(DataConfig.QUESTIONS_N))

    docs = []
    ground_truth = {}
    source = dataset.path
    seen = {}
    if source == "hotpotqa/hotpot_qa":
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
    elif source == "allenai/qasper":
        for item in ds_sample:
            title = item["title"]
            if title in seen:
                continue

            sections = []
            if abstract := item.get("abstract"):
                sections.append(abstract)
            for sec_name, paragraphs in zip(
                item["full_text"]["section_name"], item["full_text"]["paragraphs"]
            ):
                body = "\n".join(p for p in paragraphs if p)
                if body:
                    sections.append(f"{sec_name}\n{body}" if sec_name else body)
            seen[title] = Document(
                page_content=" ".join(sections),
                metadata={"source": source, "title": title},
            )

            for q_id, q in zip(item["qas"]["question_id"], item["qas"]["question"]):
                ground_truth[q_id] = {
                    "question": q,
                    "type": "qasper",
                    "supporting_titles": [title],
                }
            if len(ground_truth) >= DataConfig.QUESTIONS_N:
                break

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
        out = out / dataset_name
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
    logger.info(f"Unique paragraphs: {len(docs)}")
    logger.info(f"Chunks: {len(chunks)}")
    return chunks, ground_truth


if __name__ == "__main__":
    for name in DATASETS:
        build_corpus(CORPUS_PATH, name)
