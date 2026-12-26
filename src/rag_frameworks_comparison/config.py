from __future__ import annotations

from dataclasses import dataclass

SEED = 42
CORPUS_PATH = "corpus"
EMBEDDING_MODEL = "alphaedge-ai/Qwen3-Embedding-eng-16384"
EMBEDDINGS_PATH = "embeddings"
RESULTS_PATH = "results"
FRAMEWORKS = ["llama_index", "langchain", "flashrag", "longrag"]
BASELINES = ["numpy", "bm25"]


@dataclass
class HFDataset:
    path: str
    split: str
    name: str | None = None
    revision: str | None = None


@dataclass
class BeirDataset:
    path: str
    qrels_path: str
    qrels_split: str


DatasetConfig = HFDataset | BeirDataset

@dataclass
class LongRAGCorpus:
    path: str
    revision: str
    configs: dict[str, str]


LONGRAG_CORPUS = LongRAGCorpus(
    path="TIGER-Lab/LongRAG",
    revision="d3983d83a3bf90cd3c489303fe392f0a426b3b73",
    configs={"HOTPOTQA": "hotpot_qa_corpus"},
)

DATASETS: dict[str | DatasetConfig] = {
    "HOTPOTQA": HFDataset( 
        path="hotpotqa/hotpot_qa",
        split="validation",
        name="distractor",
    ),
    "QASPER": HFDataset(
        path="allenai/qasper", split="train", revision="refs/convert/parquet"
    ),
    "NQ": BeirDataset(path="BeIR/nq", qrels_path="BeIR/nq-qrels", qrels_split="test"),
}


@dataclass
class DataConfig:
    QUESTIONS_N = 500
    CHUNK_SIZE = 300
    CHUNK_OVERLAP = 50
    CHUNK_WORDS = 100
    LONGRAG_PASSAGE_TOKENS = 512


@dataclass
class RetrieverConfig:
    K = 3
    N_CHUNKS = 9
