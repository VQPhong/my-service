"""Reranking strategies for chatbot_agent retrieved chunks.

mmr_rerank  - Maximum Marginal Relevance (default): balances relevance and diversity
              using retrieved embedding vectors. O(k²) - fast, no extra LLM calls.

llm_rerank  - LLM pointwise scoring: each chunk gets a 0-10 relevance score from the
              language model. Higher quality but adds N×LLM_call latency.
"""
from __future__ import annotations

import math

from shared.services.chatbot_agent.retriever import DocumentChunk


def _cosine(a: list[float], b: list[float]) -> float:
    dot   = sum(x * y for x, y in zip(a, b))
    norm  = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return dot / (norm + 1e-9)


def mmr_rerank(
    chunks:   list[DocumentChunk],
    top_k:    int,
    lambda_:  float = 0.5,
) -> list[DocumentChunk]:
    """Select top_k chunks maximizing λ·relevance - (1-λ)·redundancy.

    Requires chunks[i].vector to be populated (fetch with with_vectors=True).
    Falls back to score-order when vectors are unavailable.
    """
    if not chunks:
        return []
    if not chunks[0].vector:
        return chunks[:top_k]

    selected:  list[DocumentChunk] = []
    remaining: list[DocumentChunk] = list(chunks)

    while len(selected) < top_k and remaining:
        best_score, best_chunk = -float("inf"), remaining[0]
        for c in remaining:
            relevance = c.score
            redundancy = (
                max(_cosine(c.vector, s.vector) for s in selected)
                if selected else 0.0
            )
            mmr_score = lambda_ * relevance - (1 - lambda_) * redundancy
            if mmr_score > best_score:
                best_score, best_chunk = mmr_score, c
        selected.append(best_chunk)
        remaining.remove(best_chunk)

    return selected


def llm_rerank(
    chunks:        list[DocumentChunk],
    query:         str,
    ollama_client,
    model:         str,
    top_k:         int,
) -> list[DocumentChunk]:
    """Score each chunk with an LLM relevance call, return top_k by score.

    Warning: adds N extra LLM calls - use only when latency budget allows.
    """
    scored: list[tuple[float, DocumentChunk]] = []
    for c in chunks:
        prompt = (
            f"Câu hỏi: {query}\n"
            f"Đoạn văn: {c.content[:400]}\n"
            "Đánh giá độ liên quan của đoạn văn với câu hỏi trên. "
            "Chỉ trả lời một số nguyên từ 0 đến 10, không giải thích."
        )
        resp = ollama_client.chat(model=model, messages=[{"role": "user", "content": prompt}])
        try:
            score = float((resp.message.content or "0").strip().split()[0])
        except (ValueError, IndexError):
            score = 0.0
        scored.append((score, c))

    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:top_k]]
