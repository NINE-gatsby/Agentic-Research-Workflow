from retrieval.evidence import EvidenceChunk, EvidenceSource


def test_evidence_source_and_chunk_serialize_round_trip():
    source = EvidenceSource(
        source_id="S1",
        title="Title",
        url="https://example.com",
        domain="example.com",
        provider="mock",
        published_at=None,
        retrieved_at="2026-01-01T00:00:00+00:00",
        author=None,
        fetch_status="success",
        content_hash="abc",
    )
    chunk = EvidenceChunk(
        chunk_id="S1-C1",
        source_id="S1",
        text="Evidence text",
        position=1,
        title="Title",
        url="https://example.com",
        published_at=None,
        retrieved_at=source.retrieved_at,
    )

    assert EvidenceSource.from_dict(source.to_dict()) == source
    assert EvidenceChunk.from_dict(chunk.to_dict()) == chunk
