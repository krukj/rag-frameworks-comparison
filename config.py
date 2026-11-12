from dataclasses import dataclass
from typing import ClassVar

SEED = 42
CORPUS_PATH = "corpus"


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
