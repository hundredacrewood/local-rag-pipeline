"""Minimal Naive RAG utilities using Ollama embeddings (bge-m3)."""

from __future__ import annotations

import math
from io import BytesIO
from pathlib import Path

import ollama
from pypdf import PdfReader


def extract_text(filename: str, raw_bytes: bytes) -> str:
    """Extract UTF-8 text from txt/md/csv or PDF bytes."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    return raw_bytes.decode("utf-8", errors="replace").strip()


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start += step
    return chunks


def embed_texts(texts: list[str], model: str = "bge-m3:latest") -> list[list[float]]:
    """Generate embeddings via Ollama."""
    if not texts:
        return []
    res = ollama.embed(model=model, input=texts)
    return [list(vec) for vec in res.embeddings]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_index(
    files: list[tuple[str, bytes]],
    embed_model: str = "bge-m3:latest",
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[dict]:
    """Chunk uploaded files and compute embeddings."""
    records: list[dict] = []
    for filename, raw_bytes in files:
        text = extract_text(filename, raw_bytes)
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for idx, chunk in enumerate(chunks, start=1):
            records.append(
                {
                    "source": filename,
                    "chunk_id": idx,
                    "text": chunk,
                }
            )

    if not records:
        return []

    embeddings = embed_texts([r["text"] for r in records], model=embed_model)
    for rec, vec in zip(records, embeddings):
        rec["embedding"] = vec
    return records


def retrieve_top_k(
    query: str,
    index: list[dict],
    top_k: int = 3,
    embed_model: str = "bge-m3:latest",
) -> list[dict]:
    """Return top-k most similar chunks for the query."""
    if not index or not query.strip():
        return []

    query_vec = embed_texts([query], model=embed_model)[0]
    scored = []
    for rec in index:
        score = cosine_similarity(query_vec, rec["embedding"])
        scored.append(
            {
                "source": rec["source"],
                "chunk_id": rec["chunk_id"],
                "text": rec["text"],
                "score": score,
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]
