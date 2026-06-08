from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .embedding import LightweightEmbedder


class MemoryStore:
    def __init__(self, db_path: str | Path = "outputs/logs/memory.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = LightweightEmbedder()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    source TEXT,
                    confidence REAL DEFAULT 0.7,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def add_memory(
        self,
        task_id: str,
        agent_name: str,
        content: str,
        source: str = "local",
        confidence: float = 0.7,
    ) -> int:
        embedding = json.dumps(self.embedder.embed(content), ensure_ascii=False)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO memories (task_id, agent_name, content, embedding, source, confidence)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (task_id, agent_name, content, embedding, source, confidence),
            )
            return int(cursor.lastrowid)

    def _all_memories(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, task_id, agent_name, content, embedding, source, confidence, created_at
                FROM memories
                ORDER BY id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def search_memory(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        rows = self._all_memories()
        if not rows:
            return []

        query_embedding = self.embedder.embed(query)
        scored = []
        for row in rows:
            try:
                embedding = json.loads(row["embedding"])
            except json.JSONDecodeError:
                embedding = []
            similarity = self.embedder.cosine_similarity(query_embedding, embedding)
            item = dict(row)
            item["similarity"] = similarity
            scored.append(item)

        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:top_k]

    def deduplicate(self, threshold: float = 0.97) -> int:
        rows = self._all_memories()
        to_delete: set[int] = set()

        for left_index, left in enumerate(rows):
            if left["id"] in to_delete:
                continue
            left_embedding = json.loads(left["embedding"])
            for right in rows[left_index + 1 :]:
                if right["id"] in to_delete:
                    continue
                right_embedding = json.loads(right["embedding"])
                similarity = self.embedder.cosine_similarity(left_embedding, right_embedding)
                if similarity >= threshold:
                    to_delete.add(int(right["id"]))

        if not to_delete:
            return 0

        with self._connect() as conn:
            conn.executemany("DELETE FROM memories WHERE id = ?", [(memory_id,) for memory_id in to_delete])
        return len(to_delete)

    def detect_conflict(self) -> list[dict[str, Any]]:
        rows = self._all_memories()
        conflicts: list[dict[str, Any]] = []
        positive_markers = ("支持", "可行", "提升", "优势", "recommend", "benefit")
        negative_markers = ("反对", "不可行", "下降", "风险", "risk", "limitation")

        for left_index, left in enumerate(rows):
            left_text = left["content"].lower()
            for right in rows[left_index + 1 :]:
                right_text = right["content"].lower()
                left_positive = any(marker.lower() in left_text for marker in positive_markers)
                left_negative = any(marker.lower() in left_text for marker in negative_markers)
                right_positive = any(marker.lower() in right_text for marker in positive_markers)
                right_negative = any(marker.lower() in right_text for marker in negative_markers)
                if (left_positive and right_negative) or (left_negative and right_positive):
                    similarity = self.embedder.cosine_similarity(
                        json.loads(left["embedding"]),
                        json.loads(right["embedding"]),
                    )
                    if similarity > 0.35:
                        conflicts.append(
                            {
                                "left_id": left["id"],
                                "right_id": right["id"],
                                "similarity": similarity,
                                "description": "Potential semantic conflict detected by marker heuristic.",
                            }
                        )
        return conflicts

