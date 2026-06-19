from __future__ import annotations

from .models import RetrievalHit


def reciprocal_rank_fusion(
    dense_hits: list[RetrievalHit],
    sparse_hits: list[RetrievalHit],
    *,
    k: int = 60,
) -> list[RetrievalHit]:
    fused: dict[str, RetrievalHit] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        item = fused.setdefault(hit.point_id, hit.copy())
        item.dense_rank = rank
        item.dense_score = hit.dense_score
        item.rrf_score = (item.rrf_score or 0.0) + 1.0 / (k + rank)
        if "dense" not in item.stages:
            item.stages.append("dense")

    for rank, hit in enumerate(sparse_hits, start=1):
        item = fused.setdefault(hit.point_id, hit.copy())
        item.sparse_rank = rank
        item.sparse_score = hit.sparse_score
        item.rrf_score = (item.rrf_score or 0.0) + 1.0 / (k + rank)
        if "sparse" not in item.stages:
            item.stages.append("sparse")

    ranked = sorted(fused.values(), key=lambda hit: hit.rrf_score or 0.0, reverse=True)
    for rank, hit in enumerate(ranked, start=1):
        hit.final_rank = rank
    return ranked
