"""Small SQLite repository: persisted source IDs, predictions, and atomic cursors."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any


class PredictionStore:
    def __init__(self, db_path: Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA busy_timeout=20000')
        return conn

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.execute('PRAGMA journal_mode=WAL')
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS sync_state (
                  well_id INTEGER PRIMARY KEY, last_cursor INTEGER NOT NULL DEFAULT 0,
                  updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS predictions (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  well_id INTEGER NOT NULL,
                  sensor_log_id INTEGER NOT NULL,
                  mode TEXT NOT NULL CHECK (mode IN ('drilling','casing_trip')),
                  well_name TEXT,
                  source_recorded_at TEXT,
                  prediction_code INTEGER NOT NULL,
                  prediction_label TEXT NOT NULL,
                  confidence REAL NOT NULL,
                  confidence_level TEXT NOT NULL,
                  probabilities_json TEXT NOT NULL,
                  input_json TEXT NOT NULL,
                  created_at TEXT NOT NULL,
                  UNIQUE(well_id, sensor_log_id)
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_well_created ON predictions(well_id, id DESC);
                CREATE INDEX IF NOT EXISTS idx_predictions_mode_created ON predictions(mode, id DESC);
                CREATE TABLE IF NOT EXISTS scheduler_state (
                  id INTEGER PRIMARY KEY CHECK (id = 1),
                  heartbeat_at TEXT,
                  next_run_at TEXT,
                  interval_seconds INTEGER,
                  last_started_at TEXT,
                  last_finished_at TEXT,
                  last_status TEXT,
                  last_summary_json TEXT,
                  last_error TEXT
                );
            ''')

    def cursor(self, well_id: int) -> int:
        with self.connect() as conn:
            row = conn.execute('SELECT last_cursor FROM sync_state WHERE well_id=?', (well_id,)).fetchone()
            return int(row['last_cursor']) if row else 0

    def write_page(self, well_id: int, next_cursor: int, records: list[dict[str, Any]]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        rows = [(
            well_id, item['sensor_log_id'], item['mode'], item.get('well_name'), item.get('source_recorded_at'),
            item['prediction_code'], item['prediction_label'], item['confidence'], item['confidence_level'],
            json.dumps(item['probabilities'], ensure_ascii=False), json.dumps(item['input_data'], ensure_ascii=False), now,
        ) for item in records]
        with self.connect() as conn:
            before = conn.total_changes
            conn.executemany('''INSERT OR IGNORE INTO predictions
              (well_id,sensor_log_id,mode,well_name,source_recorded_at,prediction_code,prediction_label,
               confidence,confidence_level,probabilities_json,input_json,created_at)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?)''', rows)
            inserted = conn.total_changes - before
            conn.execute('''INSERT INTO sync_state(well_id,last_cursor,updated_at) VALUES(?,?,?)
              ON CONFLICT(well_id) DO UPDATE SET
                last_cursor=MAX(sync_state.last_cursor,excluded.last_cursor),updated_at=excluded.updated_at''',
                (well_id, next_cursor, now))
            return inserted

    def latest(self, well_id: int, mode: str | None = None) -> dict[str, Any] | None:
        results = self.history(well_id, mode, limit=1)
        return results[0] if results else None

    def history(self, well_id: int | None = None, mode: str | None = None, limit: int = 100, after_id: int = 0, before_id: int | None = None) -> list[dict[str, Any]]:
        conditions = ['id > ?']
        params: list[Any] = [after_id]
        if before_id is not None:
            conditions.append('id < ?')
            params.append(before_id)
        if well_id is not None:
            conditions.append('well_id = ?')
            params.append(well_id)
        if mode is not None:
            conditions.append('mode = ?')
            params.append(mode)
        params.append(limit)
        query = 'SELECT * FROM predictions WHERE ' + ' AND '.join(conditions) + ' ORDER BY id DESC LIMIT ?'
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._decode_prediction(r) for r in rows]

    def stats(self) -> dict[str, int]:
        with self.connect() as conn:
            return {
                'predictions': conn.execute('SELECT COUNT(*) FROM predictions').fetchone()[0],
                'synced_wells': conn.execute('SELECT COUNT(*) FROM sync_state').fetchone()[0],
            }

    def latest_all(self, mode: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Return one latest stored inference per well (not a new prediction)."""
        if mode is None:
            query = '''SELECT * FROM predictions WHERE id IN
                       (SELECT MAX(id) FROM predictions GROUP BY well_id)
                       ORDER BY id DESC LIMIT ?'''
            params: tuple[Any, ...] = (limit,)
        else:
            query = '''SELECT * FROM predictions WHERE id IN
                       (SELECT MAX(id) FROM predictions WHERE mode = ? GROUP BY well_id)
                       ORDER BY id DESC LIMIT ?'''
            params = (mode, limit)
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._decode_prediction(r) for r in rows]

    @staticmethod
    def _decode_prediction(r: sqlite3.Row) -> dict[str, Any]:
        return {
            'id': r['id'], 'well_id': r['well_id'], 'sensor_log_id': r['sensor_log_id'], 'mode': r['mode'],
            'well_name': r['well_name'], 'source_recorded_at': r['source_recorded_at'],
            'prediction_code': r['prediction_code'], 'prediction_label': r['prediction_label'],
            'confidence': r['confidence'], 'confidence_level': r['confidence_level'],
            'probabilities': json.loads(r['probabilities_json']), 'input_data': json.loads(r['input_json']),
            'created_at': r['created_at'],
        }

    def scheduler_heartbeat(self, interval_seconds: int, next_run_at: str | None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute('INSERT OR IGNORE INTO scheduler_state(id) VALUES(1)')
            conn.execute('''UPDATE scheduler_state SET heartbeat_at=?, interval_seconds=?, next_run_at=? WHERE id=1''',
                         (now, interval_seconds, next_run_at))

    def scheduler_started(self) -> None:
        with self.connect() as conn:
            conn.execute('INSERT OR IGNORE INTO scheduler_state(id) VALUES(1)')
            conn.execute('''UPDATE scheduler_state SET last_started_at=?, last_status='running',
                           last_summary_json=NULL, last_error=NULL WHERE id=1''',
                         (datetime.now(timezone.utc).isoformat(),))

    def scheduler_finished(self, summary: dict[str, Any] | None, error: str | None = None) -> None:
        with self.connect() as conn:
            conn.execute('INSERT OR IGNORE INTO scheduler_state(id) VALUES(1)')
            conn.execute('''UPDATE scheduler_state SET last_finished_at=?, last_status=?,
                           last_summary_json=?, last_error=? WHERE id=1''',
                         (datetime.now(timezone.utc).isoformat(),
                          'failed' if error else ('partial_failure' if summary and summary.get('errors') else 'success'),
                          json.dumps(summary, ensure_ascii=False) if summary else None, error))

    def scheduler_status(self, default_interval: int = 60) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute('SELECT * FROM scheduler_state WHERE id=1').fetchone()
        heartbeat = row['heartbeat_at'] if row else None
        # Liveness is a heartbeat heuristic, not proof the worker remains running.
        try:
            recent = (heartbeat is not None and
                      datetime.now(timezone.utc) - datetime.fromisoformat(heartbeat) < timedelta(seconds=45))
        except ValueError:
            recent = False
        return {
            'active_recently': bool(recent),
            'heartbeat_at': heartbeat,
            'interval_seconds': row['interval_seconds'] if row and row['interval_seconds'] else default_interval,
            'next_run_at': row['next_run_at'] if row else None,
            'last_started_at': row['last_started_at'] if row else None,
            'last_finished_at': row['last_finished_at'] if row else None,
            'last_status': row['last_status'] if row else None,
            'last_summary': json.loads(row['last_summary_json']) if row and row['last_summary_json'] else None,
            'last_error': row['last_error'] if row else None,
        }
