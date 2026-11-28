from dataclasses import dataclass
from typing import ClassVar

SEED = 42
CORPUS_PATH = "corpus"
EMBEDDING_MODEL = "alphaedge-ai/Qwen3-Embedding-eng-16384"
EMBEDDINGS_PATH = "embeddings"
RESULTS_PATH = "results"
FRAMEWORKS = ["llama_index", "langchain", "flashrag"]

@dataclass
class MyDataset:
    path: str
    split: str
    name: str | None = None
    revision: str | None = None


DATASETS = {
    "HOTPOTQA": MyDataset(
        path="hotpotqa/hotpot_qa",
        split="train",
        name="distractor",
    ),
    "QASPER": MyDataset(
        path="allenai/qasper", split="train", revision="refs/convert/parquet"
    ),
}


@dataclass
class DataConfig:
    QUESTIONS_N = 500
    CHUNK_SIZE = 300
    CHUNK_OVERLAP = 50
    CHUNK_WORDS = 100


@dataclass
class RetrieverConfig:
    K = 3
    N_CHUNKS = 9
