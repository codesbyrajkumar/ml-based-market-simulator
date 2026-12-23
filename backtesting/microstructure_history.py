
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class MicrostructureHistory:
    """
    Persistent SQLite storage for market microstructure observations.
    """

    def __init__(self, db_path="data/microstructure.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._initialize_database()

    def _connect(self):
        connection = sqlite3.connect(
            self.db_path,
            timeout=10.0,
        )
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS microstructure_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    observations INTEGER,
                    average_spread REAL,
                    latest_spread REAL,
                    average_depth_imbalance REAL,
                    latest_depth_imbalance REAL,
                    average_microprice_deviation REAL,
                    trade_flow_imbalance REAL,
                    realized_volatility REAL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_microstructure_tick
                ON microstructure_history(tick)
            """)

    def record(self, tick, metrics):
        """
        Save one microstructure snapshot.
        """

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        values = (
            timestamp,
            int(tick),
            metrics.get("observations", 0),
            metrics.get("average_spread", 0.0),
            metrics.get("latest_spread", 0.0),
            metrics.get("average_depth_imbalance", 0.0),
            metrics.get("latest_depth_imbalance", 0.0),
            metrics.get("average_microprice_deviation", 0.0),
            metrics.get("trade_flow_imbalance", 0.0),
            metrics.get("realized_volatility", 0.0),
        )

        with self._connect() as connection:
            connection.execute("""
                INSERT INTO microstructure_history (
                    timestamp,
                    tick,
                    observations,
                    average_spread,
                    latest_spread,
                    average_depth_imbalance,
                    latest_depth_imbalance,
                    average_microprice_deviation,
                    trade_flow_imbalance,
                    realized_volatility
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, values)

    def get_history(self, limit=500):
        """
        Return historical observations in chronological order.
        """

        limit = max(1, min(int(limit), 10000))

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT *
                FROM microstructure_history
                ORDER BY id DESC
                LIMIT ?
            """, (limit,)).fetchall()

        return [
            dict(row)
            for row in reversed(rows)
        ]

    def get_latest(self):
        """
        Return the latest recorded observation.
        """

        with self._connect() as connection:
            row = connection.execute("""
                SELECT *
                FROM microstructure_history
                ORDER BY id DESC
                LIMIT 1
            """).fetchone()

        return dict(row) if row else None

    def get_count(self):
        """
        Return total number of stored observations.
        """

        with self._connect() as connection:
            result = connection.execute("""
                SELECT COUNT(*) AS total
                FROM microstructure_history
            """).fetchone()

        return result["total"]

    def clear_history(self):
        """
        Delete all historical observations.
        """

        with self._connect() as connection:
            connection.execute("""
                DELETE FROM microstructure_history
            """)
