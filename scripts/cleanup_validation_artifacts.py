from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from qdrant_client import QdrantClient
except Exception:  # pragma: no cover - qdrant-client is an optional runtime dependency for listing.
    QdrantClient = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_OUTPUT_DIRS = {
    ROOT / "outputs" / "logs",
    ROOT / "outputs" / "reports",
    ROOT / "outputs" / "context_packages",
    ROOT / "outputs" / "validation",
    ROOT / "outputs" / "debug",
}
FORBIDDEN_NAMES = {".env", ".venv", ".git", "agents", "retrieval", "workflow", "memory", "llm", "tests"}
FORBIDDEN_PATHS = {ROOT / "data" / "qdrant"}
ALLOWED_COLLECTION_PREFIXES = (
    "acceptance_",
    "interview_",
    "stage3_manual_",
    "stage3_validation_",
    "pytest_",
)
PROTECTED_COLLECTIONS = {"research_evidence"}


@dataclass(slots=True)
class CleanupRecord:
    action: str
    path: str | None = None
    archive_path: str | None = None
    collection: str | None = None
    size_bytes: int = 0
    dry_run: bool = True
    skipped: bool = False
    reason: str = ""


def is_allowed_artifact_path(path: Path) -> bool:
    resolved = path.resolve()
    if resolved.name in FORBIDDEN_NAMES:
        return False
    if any(resolved == forbidden.resolve() or forbidden.resolve() in resolved.parents for forbidden in FORBIDDEN_PATHS):
        return False
    if resolved.name.startswith(".pytest_tmp") and resolved.parent == ROOT:
        return True
    return any(resolved == allowed.resolve() or allowed.resolve() in resolved.parents for allowed in ALLOWED_OUTPUT_DIRS)


def is_deletable_collection(name: str) -> bool:
    return name not in PROTECTED_COLLECTIONS and name.startswith(ALLOWED_COLLECTION_PREFIXES)


def collect_paths() -> list[Path]:
    paths = [path for path in ALLOWED_OUTPUT_DIRS if path.exists()]
    paths.extend(ROOT.glob(".pytest_tmp*"))
    return sorted(paths)


def archive_paths(paths: list[Path], *, delete_after_archive: bool, dry_run: bool) -> list[CleanupRecord]:
    timestamp = datetime.now().strftime("cleanup_%Y%m%d_%H%M%S")
    archive_root = ROOT / "outputs" / "archive" / timestamp
    records: list[CleanupRecord] = []
    for path in paths:
        if not is_allowed_artifact_path(path):
            raise RuntimeError(f"Refusing to process non-whitelisted path: {path}")
        size = _path_size(path)
        archive_path = archive_root / path.relative_to(ROOT)
        records.append(
            CleanupRecord(
                action="archive" if not delete_after_archive else "archive_delete_original",
                path=str(path),
                archive_path=str(archive_path),
                size_bytes=size,
                dry_run=dry_run,
            )
        )
        if dry_run:
            continue
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_dir():
            shutil.copytree(path, archive_path, dirs_exist_ok=True)
        else:
            shutil.copy2(path, archive_path)
        if delete_after_archive:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    return records


def list_collections(qdrant_url: str) -> list[dict[str, Any]]:
    if QdrantClient is None:
        raise RuntimeError("qdrant-client is not installed")
    client = QdrantClient(url=qdrant_url, timeout=10)
    try:
        collections = client.get_collections().collections
        rows: list[dict[str, Any]] = []
        for collection in collections:
            name = collection.name
            try:
                count = client.count(name, exact=True).count
            except Exception:
                count = None
            rows.append({"name": name, "points_count": count, "deletable": is_deletable_collection(name)})
        return rows
    finally:
        close = getattr(client, "close", None)
        if close:
            close()


def delete_test_collections(qdrant_url: str, pattern: str, *, dry_run: bool) -> list[CleanupRecord]:
    rows = list_collections(qdrant_url)
    regex = re.compile(pattern)
    records: list[CleanupRecord] = []
    if QdrantClient is None:
        raise RuntimeError("qdrant-client is not installed")
    client = QdrantClient(url=qdrant_url, timeout=10)
    try:
        for row in rows:
            name = str(row["name"])
            if not regex.search(name):
                continue
            if not is_deletable_collection(name):
                records.append(
                    CleanupRecord(action="delete_collection", collection=name, dry_run=dry_run, skipped=True, reason="protected_or_not_whitelisted")
                )
                continue
            records.append(CleanupRecord(action="delete_collection", collection=name, dry_run=dry_run))
            if not dry_run:
                client.delete_collection(name)
    finally:
        close = getattr(client, "close", None)
        if close:
            close()
    return records


def write_manifest(records: list[CleanupRecord]) -> Path:
    manifest_path = ROOT / "outputs" / "cleanup_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps([asdict(record) for record in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def _path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safely archive or list validation artifacts.")
    parser.add_argument("--dry-run", action="store_true", help="Preview actions. This is the default when no mutating flag is supplied.")
    parser.add_argument("--archive", action="store_true", help="Archive whitelisted output artifacts.")
    parser.add_argument("--delete-after-archive", action="store_true", help="Delete originals after a successful archive copy.")
    parser.add_argument("--list-qdrant-collections", action="store_true")
    parser.add_argument("--delete-test-collections", action="store_true")
    parser.add_argument("--collection-pattern", default=r"^(acceptance_|interview_|stage3_manual_|stage3_validation_|pytest_)")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dry_run = args.dry_run or not (args.archive or args.delete_test_collections)
    records: list[CleanupRecord] = []
    if args.archive:
        records.extend(archive_paths(collect_paths(), delete_after_archive=args.delete_after_archive, dry_run=dry_run))
    if args.list_qdrant_collections:
        print(json.dumps(list_collections(args.qdrant_url), ensure_ascii=False, indent=2))
    if args.delete_test_collections:
        records.extend(delete_test_collections(args.qdrant_url, args.collection_pattern, dry_run=dry_run))
    manifest = write_manifest(records)
    print(f"cleanup_manifest={manifest}")
    print(json.dumps([asdict(record) for record in records], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
