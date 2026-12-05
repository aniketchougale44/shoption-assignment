"""SQLite persistence: classified complaints, manual-review queue and the
human-feedback loop (reviewed complaints can be fed back as training data)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS complaints (
    id              TEXT PRIMARY KEY,
    created_at      REAL NOT NULL,
    text            TEXT NOT NULL,
    customer_id     TEXT,
    channel         TEXT,
    language        TEXT,
    category        TEXT,
    confidence      REAL,
    sentiment       TEXT,
    priority        TEXT,
    status          TEXT NOT NULL,          -- auto_classified | needs_review | reviewed
    result_json     TEXT NOT NULL,
    reviewed_category_ids TEXT,             -- JSON list, set by a human reviewer
    reviewer        TEXT,
    review_notes    TEXT,
    reviewed_at     REAL,
    use_for_training INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_status ON complaints(status);
CREATE INDEX IF NOT EXISTS idx_created ON complaints(created_at);
"""


class ComplaintStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)

    def add(self, result: dict, customer_id: str | None = None, channel: str | None = None) -> str:
        cid = "CMP-" + uuid.uuid4().hex[:10].upper()
        result.update(id=cid, created_at=time.time(), customer_id=customer_id, channel=channel)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO complaints (id, created_at, text, customer_id, channel, language, category, confidence,"
                " sentiment, priority, status, result_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    cid, result["created_at"], result["original_text"], customer_id, channel,
                    result["detected_language"]["name"], result["predicted_category"], result["confidence"],
                    result["sentiment"]["label"], result["priority"]["level"], result["status"],
                    json.dumps(result, ensure_ascii=False),
                ),
            )
        return cid

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = json.loads(r["result_json"])
        d["id"] = r["id"]
        d["created_at"] = r["created_at"]
        d["customer_id"] = r["customer_id"]
        d["channel"] = r["channel"]
        d["status"] = r["status"]
        if r["reviewed_category_ids"]:
            d["review"] = {
                "category_ids": json.loads(r["reviewed_category_ids"]),
                "reviewer": r["reviewer"],
                "notes": r["review_notes"],
                "reviewed_at": r["reviewed_at"],
                "used_for_training": bool(r["use_for_training"]),
            }
        return d

    def get(self, cid: str) -> dict | None:
        r = self._conn.execute("SELECT * FROM complaints WHERE id=?", (cid,)).fetchone()
        return self._row(r) if r else None

    def list(self, status: str | None = None, category: str | None = None, limit: int = 50, offset: int = 0) -> list[dict]:
        q, args = "SELECT * FROM complaints WHERE 1=1", []
        if status:
            q += " AND status=?"
            args.append(status)
        if category:
            q += " AND category=?"
            args.append(category)
        q += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        args += [limit, offset]
        return [self._row(r) for r in self._conn.execute(q, args).fetchall()]

    def review(self, cid: str, category_ids: list[str], category_name: str, reviewer: str | None, notes: str | None, use_for_training: bool) -> dict | None:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE complaints SET status='reviewed', category=?, reviewed_category_ids=?, reviewer=?, review_notes=?,"
                " reviewed_at=?, use_for_training=? WHERE id=?",
                (category_name, json.dumps(category_ids), reviewer, notes, time.time(), int(use_for_training), cid),
            )
        return self.get(cid) if cur.rowcount else None

    def training_feedback(self) -> list[tuple[str, str]]:
        rows = self._conn.execute(
            "SELECT text, reviewed_category_ids FROM complaints WHERE status='reviewed' AND use_for_training=1"
        ).fetchall()
        out = []
        for r in rows:
            ids = json.loads(r["reviewed_category_ids"] or "[]")
            if ids:
                out.append((r["text"], ids[0]))
        return out

    def stats(self) -> dict:
        c = self._conn
        total = c.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]

        def group(col: str) -> dict:
            return {k or "unknown": n for k, n in c.execute(f"SELECT {col}, COUNT(*) FROM complaints GROUP BY {col} ORDER BY 2 DESC")}

        avg_conf = c.execute("SELECT AVG(confidence) FROM complaints").fetchone()[0]
        return {
            "total_complaints": total,
            "by_status": group("status"),
            "by_category": group("category"),
            "by_language": group("language"),
            "by_sentiment": group("sentiment"),
            "by_priority": group("priority"),
            "average_confidence": round(avg_conf or 0.0, 3),
            "pending_review": c.execute("SELECT COUNT(*) FROM complaints WHERE status='needs_review'").fetchone()[0],
            "feedback_examples": c.execute("SELECT COUNT(*) FROM complaints WHERE use_for_training=1").fetchone()[0],
        }
