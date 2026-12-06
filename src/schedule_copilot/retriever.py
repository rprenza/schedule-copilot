"""Lightweight document retrieval over project documents.

Locally this uses TF-IDF (no downloads, fully reproducible). On Databricks the
same interface can be backed by Mosaic AI Vector Search; see the notebook.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_DOCS = Path(__file__).resolve().parents[2] / "data" / "docs"


@dataclass
class Chunk:
    chunk_id: str  # e.g. progress_report_nov.md#2
    text: str


def chunk_markdown(path: Path) -> list[Chunk]:
    """Split on headings / blank lines into paragraph-sized chunks, keeping the heading as context."""
    chunks, heading, buf, i = [], "", [], 0
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        if line.startswith("#"):
            heading = line.lstrip("# ").strip()
            continue
        if line.strip():
            buf.append(line.strip())
        elif buf:
            chunks.append(Chunk(f"{path.name}#{i}", f"[{heading}] " + " ".join(buf)))
            buf, i = [], i + 1
    return chunks


class Retriever:
    def __init__(self, docs_dir: Path | str = DEFAULT_DOCS):
        self.chunks = [c for p in sorted(Path(docs_dir).glob("*.md")) for c in chunk_markdown(p)]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vec.fit_transform([c.text for c in self.chunks])

    def search(self, query: str, k: int = 3, min_score: float = 0.05) -> list[tuple[Chunk, float]]:
        q = self.vec.transform([re.sub(r"\s+", " ", query)])
        scores = cosine_similarity(q, self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]
