"""Transactional event ledger. One writer processes a given equipment stream at a time."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class Store:
    def __init__(self, url: str):
        self.url = url
        self.sqlite = url.startswith("sqlite:///")
        if not self.sqlite and not url.startswith(("postgresql://", "postgres://")):
            raise ValueError("DATABASE_URL requires postgresql:// or sqlite:///")
        if self.sqlite:
            path = url.removeprefix("sqlite:///")
            if not path or path == ":memory:":
                raise ValueError("SQLite needs a file shared by request connections")
            self.path = Path(path)

    def _connect(self):
        if self.sqlite:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            conn.execute("PRAGMA foreign_keys=ON")
            return conn
        import psycopg

        return psycopg.connect(self.url, connect_timeout=10)

    @contextmanager
    def transaction(self, *, write=False):
        conn = self._connect()
        try:
            if self.sqlite:
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def execute(self, conn, query, args=()):
        if not self.sqlite:
            query = query.replace("?", "%s")
        return conn.execute(query, args)

    def initialize(self):
        with self.transaction(write=True) as conn:
            if not self.sqlite:
                # Simultaneous ASGI worker startup can race on first-use catalog DDL.
                conn.execute("SELECT pg_advisory_xact_lock(607181034)")
            conn.execute("CREATE TABLE IF NOT EXISTS equipment (unit INTEGER PRIMARY KEY)")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS predictions (
                    unit INTEGER NOT NULL REFERENCES equipment(unit),
                    cycle INTEGER NOT NULL CHECK (cycle > 0),
                    reading TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    PRIMARY KEY (unit, cycle)
                )"""
            )

    def lock_units(self, conn, units):
        # A consistent order also covers concurrent heterogeneous multi-unit batches.
        for unit in sorted(set(units)):
            self.execute(
                conn, "INSERT INTO equipment(unit) VALUES(?) ON CONFLICT(unit) DO NOTHING", (unit,)
            )
            if not self.sqlite:
                self.execute(conn, "SELECT unit FROM equipment WHERE unit=? FOR UPDATE", (unit,))

    def timeline(self, conn, unit, limit=None):
        if limit is None:
            rows = self.execute(conn, "SELECT reading FROM predictions WHERE unit=? ORDER BY cycle", (unit,))
            return [json.loads(row[0]) for row in rows]
        rows = self.execute(
            conn, "SELECT reading FROM predictions WHERE unit=? ORDER BY cycle DESC LIMIT ?", (unit, limit)
        ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def existing_event(self, conn, unit, cycle):
        reading, prediction = self.execute(
            conn, "SELECT reading, prediction FROM predictions WHERE unit=? AND cycle=?", (unit, cycle)
        ).fetchone()
        return json.loads(reading), json.loads(prediction)

    def insert(self, conn, reading, prediction):
        self.execute(
            conn,
            "INSERT INTO predictions(unit, cycle, reading, prediction) VALUES(?, ?, ?, ?)",
            (
                reading["unit"], reading["cycle"],
                json.dumps(reading, allow_nan=False), json.dumps(prediction, allow_nan=False),
            ),
        )

    def history(self, unit, limit, before):
        with self.transaction() as conn:
            query = "SELECT prediction FROM predictions WHERE unit=?"
            args = [unit]
            if before is not None:
                query += " AND cycle<?"
                args.append(before)
            query += " ORDER BY cycle DESC LIMIT ?"
            rows = self.execute(conn, query, (*args, limit)).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def units(self):
        with self.transaction() as conn:
            rows = conn.execute(
                """SELECT p.unit, p.prediction FROM predictions p
                   JOIN (SELECT unit, MAX(cycle) AS latest FROM predictions GROUP BY unit) x
                     ON x.unit=p.unit AND x.latest=p.cycle ORDER BY p.unit"""
            ).fetchall()
        return [{"unit": unit, "latest": json.loads(record)} for unit, record in rows]
