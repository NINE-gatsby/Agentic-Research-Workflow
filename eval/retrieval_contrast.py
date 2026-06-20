from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterable

from retrieval.evidence import EvidenceChunk, EvidenceSource
from retrieval.vector import QdrantVectorStore, SentenceTransformerEmbedder, VectorRetrievalConfig


DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(frozen=True)
class ContrastDocument:
    source_id: str
    text: str


@dataclass(frozen=True)
class ContrastQuery:
    case: str
    query: str
    expected_focus: str


DOCUMENTS = [
    ContrastDocument(
        "D1",
        "Road crash protection systems, airbags, and driver assistance reduce injuries in traffic accidents.",
    ),
    ContrastDocument(
        "D2",
        "Automobile financing, car loan interest rates, and insurance premium pricing for vehicle buyers.",
    ),
    ContrastDocument(
        "D3",
        "QDR-7391 authentication outage root cause analysis and mitigation timeline for the identity service.",
    ),
    ContrastDocument(
        "D4",
        "Authentication reliability, login service monitoring, and incident response practices for enterprise systems.",
    ),
    ContrastDocument(
        "D5",
        "Revenue forecast, market demand, and customer growth assumptions for enterprise SaaS products.",
    ),
    ContrastDocument(
        "D6",
        "API key rotation, secret storage, and permission governance for production AI agent tools.",
    ),
]

QUERIES = [
    ContrastQuery("dense_semantic", "automobile safety measures", "D1"),
    ContrastQuery("bm25_exact", "QDR-7391", "D3"),
    ContrastQuery("hybrid_mixed", "authentication outage mitigation", "D3"),
]


def _source(source_id: str) -> EvidenceSource:
    return EvidenceSource(
        source_id=source_id,
        title=source_id,
        url=f"https://example.com/{source_id}",
        domain="example.com",
        provider="contrast",
        published_at=None,
        retrieved_at="2026-06-20T00:00:00+00:00",
        author=None,
        fetch_status="success",
        content_hash=source_id,
    )


def _chunk(document: ContrastDocument) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=f"{document.source_id}-C1",
        source_id=document.source_id,
        text=document.text,
        position=1,
        title=document.source_id,
        url=f"https://example.com/{document.source_id}",
        published_at=None,
        retrieved_at="2026-06-20T00:00:00+00:00",
    )


def _rank_rows(hits: Iterable) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    for hit in hits:
        score = hit.dense_score or hit.sparse_score or hit.rrf_score or 0.0
        rows.append((hit.chunk.source_id, round(float(score), 4)))
    return rows


def run_contrast(args: argparse.Namespace) -> None:
    embedder = SentenceTransformerEmbedder(args.embedding_model)
    print(
        {
            "embedding_model": embedder.model_name,
            "embedding_loader": embedder.__class__.__name__,
            "dimension": embedder.dimension,
        }
    )
    config = VectorRetrievalConfig(
        vector_store="qdrant",
        qdrant_mode="server",
        qdrant_url=args.qdrant_url,
        qdrant_collection=args.collection,
        embedding_model=args.embedding_model,
        retrieval_mode="hybrid",
        sparse_backend="qdrant_bm25",
        bm25_model=args.bm25_model,
        bm25_tokenizer=args.bm25_tokenizer,
        hybrid_fusion="rrf",
    )
    store = QdrantVectorStore(config, embedder)
    try:
        chunks = [_chunk(document) for document in DOCUMENTS]
        sources = {document.source_id: _source(document.source_id) for document in DOCUMENTS}
        upsert = store.upsert_chunks(
            chunks,
            run_id=args.run_id,
            task_id=args.task_id,
            sources=sources,
        )
        print({"upsert": upsert.to_dict(), "collection": store.collection_info()})
        filters = {"run_id": args.run_id, "task_id": args.task_id, "memory_type": "raw_evidence"}
        for query in QUERIES:
            dense = store.search(query.query, top_k=args.top_k, filters=filters)
            bm25 = store.sparse_search(query.query, top_k=args.top_k, filters=filters)
            hybrid = store.hybrid_search(
                query.query,
                dense_top_n=args.top_k,
                sparse_top_n=args.top_k,
                final_top_k=args.top_k,
                filters=filters,
            )
            print(
                {
                    "case": query.case,
                    "query": query.query,
                    "expected_focus": query.expected_focus,
                    "dense": _rank_rows(dense),
                    "bm25": _rank_rows(bm25),
                    "hybrid": _rank_rows(hybrid),
                }
            )
    finally:
        store.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run small Dense/BM25/Hybrid retrieval contrast samples.")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="stage25_distinct_retrieval_samples")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--bm25-model", default="qdrant/bm25")
    parser.add_argument("--bm25-tokenizer", default="multilingual")
    parser.add_argument("--run-id", default="stage25_distinct")
    parser.add_argument("--task-id", default="contrast")
    parser.add_argument("--top-k", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    run_contrast(parse_args())