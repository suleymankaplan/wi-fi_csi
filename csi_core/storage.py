"""Olay geçmişini hafif SQLite veritabanında saklar (Raspberry Pi 5 7/24 uyumlu)."""

from __future__ import annotations

import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional


class EventStore:
    def __init__(self, db_path: str = "csi_events.db") -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp REAL NOT NULL,
                        state TEXT NOT NULL,
                        state_label TEXT NOT NULL,
                        motion_score REAL,
                        profile_diff REAL,
                        breathing_bpm REAL,
                        note TEXT
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def log_event(
        self,
        state: str,
        state_label: str,
        motion_score: float = 0.0,
        profile_diff: float = 0.0,
        breathing_bpm: Optional[float] = None,
        note: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                cur = conn.execute(
                    """
                    INSERT INTO events (timestamp, state, state_label, motion_score, profile_diff, breathing_bpm, note)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ts, state, state_label, motion_score, profile_diff, breathing_bpm, note),
                )
                conn.commit()
                row_id = cur.lastrowid
            finally:
                conn.close()

        return {
            "id": row_id,
            "timestamp": round(ts, 3),
            "state": state,
            "state_label": state_label,
            "motion_score": round(motion_score, 2),
            "profile_diff": round(profile_diff, 2),
            "breathing_bpm": breathing_bpm,
            "note": note,
        }

    def get_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            finally:
                conn.close()
        return [dict(r) for r in rows]

    def clear(self) -> None:
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute("DELETE FROM events")
                conn.commit()
            finally:
                conn.close()
