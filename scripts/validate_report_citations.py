from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

CITATION_RE = re.compile(r"\[(S\d+)\]")
REFERENCE_HEADING_RE = re.compile(r"\n##\s+(参考来源|Sources|References)\n", re.IGNORECASE)


def _body(report: str) -> str:
    match = REFERENCE_HEADING_RE.search(report or "")
    return report[: match.start()].strip() if match else (report or "").strip()


def validate_run(run_dir: Path) -> dict[str, Any]:
    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"Validation run directory not found: {run_dir}")
    report_path = run_dir / "report.md"
    summary_path = run_dir / "run_summary.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing report.md in {run_dir}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing run_summary.json in {run_dir}")
    report = report_path.read_text(encoding="utf-8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    allowed = {str(item) for item in summary.get("synthesizer_used_source_ids", []) if item}
    report_citations = sorted(set(CITATION_RE.findall(_body(report))), key=_sort_key)
    illegal = [source_id for source_id in report_citations if source_id not in allowed]
    result = {
        "run_dir": str(run_dir),
        "report_citations": report_citations,
        "synthesizer_used_source_ids": sorted(allowed, key=_sort_key),
        "illegal_citations": illegal,
        "citation_validation_passed": not illegal,
    }
    output_path = run_dir / "citation_validation.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _sort_key(source_id: str) -> int:
    try:
        return int(str(source_id).lstrip("S"))
    except ValueError:
        return 10_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate citations for one explicit validation run directory.")
    parser.add_argument("--run-dir", required=True, help="Path to outputs/validation/<run_id>. No latest-file lookup is performed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = validate_run(Path(args.run_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
