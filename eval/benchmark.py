from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import compute_rule_metrics  # noqa: E402
from main import run_pipeline  # noqa: E402


def load_benchmark(path: Path) -> list[dict[str, Any]]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


async def run_benchmark(
    benchmark_path: Path,
    provider: str = "mock",
    concurrency: int = 3,
    limit: int | None = None,
) -> pd.DataFrame:
    rows = []
    items = load_benchmark(benchmark_path)
    for item in items[:limit]:
        result = await run_pipeline(
            question=item["question"],
            provider=provider,
            concurrency=concurrency,
            enable_red_blue=True,
            enable_memory=True,
            save_outputs=False,
        )
        metrics = compute_rule_metrics(
            result["final_report"],
            expected_points=item.get("expected_points", []),
            red_reviews=result.get("red_reviews", []),
        )
        rows.append(
            {
                "id": item.get("id"),
                "question": item["question"],
                "overall": result["evaluation"].get("overall"),
                "key_point_coverage": metrics["key_point_coverage"],
                "citation_coverage": metrics["citation_coverage"],
                "hallucination_risk": metrics["hallucination_risk"],
                "issue_count": metrics["issue_count"],
                "characters": metrics["report_length"]["characters"],
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DeepResearch-Agent benchmark.")
    parser.add_argument("--path", default=str(ROOT / "data" / "researchbench.jsonl"))
    parser.add_argument("--provider", default="mock", choices=["mock", "openai", "deepseek"])
    parser.add_argument("--concurrency", default=3, type=int)
    parser.add_argument("--limit", default=None, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = asyncio.run(
        run_benchmark(
            benchmark_path=Path(args.path),
            provider=args.provider,
            concurrency=args.concurrency,
            limit=args.limit,
        )
    )
    output_dir = ROOT / "outputs" / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print(f"Benchmark saved to: {output_path}")


if __name__ == "__main__":
    main()

