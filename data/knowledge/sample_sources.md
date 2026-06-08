# Local Sample Sources

This lightweight knowledge base is intentionally small so the project can run
without network access or external retrieval infrastructure.

## DeepResearch Agent Prototype Notes

- A planner can decompose a broad research question into a small DAG of
  executable tasks.
- DAG scheduling makes dependencies explicit and allows independent tasks to
  run concurrently.
- Shared memory should store task outputs, source labels, confidence scores,
  and lightweight embeddings for later retrieval.
- Red-Blue review is useful for interview demos because it shows a visible
  quality-improvement loop: critique, patch, verify, and evaluate.
- Mock mode should be deterministic and require no API key.

