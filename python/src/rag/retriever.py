"""Small local RAG retriever for advertising playbooks and policy notes.

This module intentionally uses only the Python standard library. It keeps the
first RAG version easy to run in mock mode: documents live on disk, chunks are
indexed in memory, and agents can retrieve relevant business context without a
separate vector database service.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

try:
    import structlog
except ImportError:  # pragma: no cover - keeps the retriever usable standalone.
    structlog = None

logger = structlog.get_logger() if structlog else None

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
SUPPORTED_EXTENSIONS = {".md", ".txt", ".csv"}


@dataclass(frozen=True)
class RetrievedContext:
    """One retrieved knowledge chunk with source metadata."""

    source: str
    text: str
    score: float


@dataclass(frozen=True)
class _Chunk:
    source: str
    text: str
    vector: Counter[str]
    norm: float


class LocalRagRetriever:
    """In-memory local retriever backed by files under a knowledge directory."""

    def __init__(
        self,
        knowledge_dir: str | Path | None = None,
        chunk_size: int = 900,
        chunk_overlap: int = 120,
    ) -> None:
        self.knowledge_dir = Path(knowledge_dir) if knowledge_dir else self.default_knowledge_dir()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._chunks: list[_Chunk] = []
        self.reload()

    @staticmethod
    def default_knowledge_dir() -> Path:
        configured = os.getenv("RAG_KNOWLEDGE_DIR")
        if configured:
            return Path(configured)
        return Path(__file__).resolve().parents[3] / "knowledge_base"

    @property
    def is_ready(self) -> bool:
        return bool(self._chunks)

    def reload(self) -> None:
        """Reload local knowledge files and rebuild the in-memory index."""
        self._chunks = []
        if not self.knowledge_dir.exists():
            if logger:
                logger.warning("rag_knowledge_dir_missing", path=str(self.knowledge_dir))
            return

        for path in sorted(self.knowledge_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                self._index_file(path)

        if logger:
            logger.info(
                "rag_index_ready",
                path=str(self.knowledge_dir),
                chunks=len(self._chunks),
            )

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedContext]:
        """Return the most relevant local chunks for a query."""
        if not query.strip() or not self._chunks:
            return []

        query_vector = self._vectorize(query)
        query_norm = self._norm(query_vector)
        if query_norm == 0:
            return []

        scored: list[RetrievedContext] = []
        for chunk in self._chunks:
            score = self._cosine(query_vector, query_norm, chunk.vector, chunk.norm)
            if score > 0:
                scored.append(RetrievedContext(chunk.source, chunk.text, round(score, 4)))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def format_context(self, query: str, top_k: int = 4) -> str:
        """Format retrieved chunks for LLM prompts or audit messages."""
        contexts = self.retrieve(query, top_k=top_k)
        if not contexts:
            return ""

        parts = []
        for idx, item in enumerate(contexts, start=1):
            parts.append(f"[{idx}] Source: {item.source} | score={item.score}\n{item.text}")
        return "\n\n".join(parts)

    def _index_file(self, path: Path) -> None:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="ignore")

        rel_source = str(path.relative_to(self.knowledge_dir)).replace("\\", "/")
        for idx, chunk_text in enumerate(self._chunk_text(text)):
            source = f"{rel_source}#chunk-{idx + 1}"
            vector = self._vectorize(chunk_text)
            norm = self._norm(vector)
            if norm > 0:
                self._chunks.append(_Chunk(source=source, text=chunk_text, vector=vector, norm=norm))

    def _chunk_text(self, text: str) -> list[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks: list[str] = []
        current = ""

        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(current)
            current = paragraph

            while len(current) > self.chunk_size:
                chunks.append(current[: self.chunk_size])
                current = current[self.chunk_size - self.chunk_overlap :]

        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _vectorize(text: str) -> Counter[str]:
        tokens = [token.lower() for token in TOKEN_RE.findall(text)]
        return Counter(tokens)

    @staticmethod
    def _norm(vector: Counter[str]) -> float:
        return math.sqrt(sum(value * value for value in vector.values()))

    @staticmethod
    def _cosine(
        left: Counter[str],
        left_norm: float,
        right: Counter[str],
        right_norm: float,
    ) -> float:
        if left_norm == 0 or right_norm == 0:
            return 0.0
        if len(left) > len(right):
            left, right = right, left
        dot = sum(value * right.get(token, 0) for token, value in left.items())
        return dot / (left_norm * right_norm)
