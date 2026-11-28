from dataclasses import dataclass
from typing import ClassVar

SEED = 42
CORPUS_PATH = "corpus"
EMBEDDING_MODEL = "alphaedge-ai/Qwen3-Embedding-eng-16384"
EMBEDDINGS_PATH = "embeddings"
RESULTS_PATH = "results"


@dataclass
class DataConfig:
    QUESTIONS_N = 500
    HOTPOTQA: ClassVar = {
        "path": "hotpotqa/hotpot_qa",
        "name": "distractor",
        "split": "train",
    }
    CHUNK_SIZE = 300
    CHUNK_OVERLAP = 50
    CHUNK_WORDS = 100


@dataclass
class RetrieverConfig:
    K = 3
    N_CHUNKS = 9
