"""Fingerprints that tell whether files on disk were built from the current inputs."""

import hashlib
from pathlib import Path


def fingerprint(*parts: str | bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        data = part.encode("utf-8") if isinstance(part, str) else part
        # length prefix keeps ("ab", "c") different from ("a", "bc")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def inputs_fingerprint(chunks: list[dict], questions: list[str]) -> str:
    return fingerprint(*[c["text"] for c in chunks], "questions", *questions)


def is_fresh(stamp: Path, expected: str, *files: Path) -> bool:
    return (
        all(f.exists() for f in (stamp, *files))
        and stamp.read_text(encoding="utf-8") == expected
    )
