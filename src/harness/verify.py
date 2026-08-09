"""Deterministic execution-based verification for Spider text-to-SQL.

We never ask a model to grade a model. A prediction is correct iff executing it against
the real SQLite database yields the same result set as the gold query. This is the whole
reason the workload was chosen: every latency number in this project is paired with an
accuracy number that nobody can argue with.
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

# A query that scans a badly-indexed join can hang; agents also emit accidental
# cartesian products. Both must fail as "wrong", not wedge the harness.
EXEC_TIMEOUT_S = 30.0
MAX_ROWS = 10_000


@dataclass
class ExecResult:
    ok: bool
    rows: list[tuple] | None = None
    error: str | None = None
    truncated: bool = False


def _interrupt_after(conn: sqlite3.Connection, seconds: float):
    """SQLite has no statement timeout, but the progress handler can abort a query.

    The handler fires every N vm instructions; raising from it unwinds the query.
    """
    import time

    deadline = time.monotonic() + seconds

    def handler():
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(handler, 10_000)


def execute_sql(db_path: str | Path, sql: str, timeout_s: float = EXEC_TIMEOUT_S) -> ExecResult:
    """Run one statement read-only and return its rows, or a clean error string."""
    db_path = Path(db_path)
    if not db_path.exists():
        return ExecResult(ok=False, error=f"database not found: {db_path.name}")

    conn = None
    try:
        # Read-only URI so a hallucinated DROP/UPDATE can never mutate the fixtures --
        # every config in the sweep reads the same databases and must see them identical.
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout_s)
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        _interrupt_after(conn, timeout_s)
        cur = conn.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        truncated = len(rows) > MAX_ROWS
        return ExecResult(ok=True, rows=[tuple(r) for r in rows[:MAX_ROWS]], truncated=truncated)
    except sqlite3.Error as e:
        return ExecResult(ok=False, error=f"{type(e).__name__}: {e}")
    except Exception as e:  # progress-handler abort surfaces here
        return ExecResult(ok=False, error=f"timeout/abort: {type(e).__name__}: {e}")
    finally:
        if conn is not None:
            conn.close()


def _norm_value(v):
    """Normalise one cell so trivially-equivalent results compare equal.

    Floats that differ in the 10th decimal, ints vs floats from different aggregate
    paths, and whitespace/case differences in labels are all noise here -- they are not
    what distinguishes a right query from a wrong one.
    """
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        if isinstance(v, float):
            if math.isnan(v):
                return "nan"
            if math.isinf(v):
                return "inf" if v > 0 else "-inf"
        return round(float(v), 6)
    if isinstance(v, bytes):
        v = v.decode("utf-8", errors="replace")
    s = str(v).strip()
    # Numeric strings compare as numbers: "5" and 5 mean the same answer.
    try:
        return round(float(s), 6)
    except ValueError:
        return s.lower()


def _norm_rows(rows: list[tuple], ordered: bool) -> list:
    norm = [tuple(_norm_value(c) for c in r) for r in rows]
    if ordered:
        return norm
    # Cells can be unorderable across types, so sort by repr rather than value.
    return sorted(norm, key=repr)


_ORDER_BY_RE = re.compile(r"\border\s+by\b", re.IGNORECASE)


def gold_is_ordered(gold_sql: str) -> bool:
    """Row order only counts when the gold query actually asked for an order."""
    return bool(_ORDER_BY_RE.search(gold_sql))


@dataclass
class Verdict:
    correct: bool
    reason: str
    pred_error: str | None = None
    n_pred_rows: int | None = None
    n_gold_rows: int | None = None


def verify(db_path: str | Path, pred_sql: str | None, gold_sql: str) -> Verdict:
    """Compare predicted SQL to gold by executing both. Deterministic, no judge."""
    if not pred_sql or not pred_sql.strip():
        return Verdict(False, "no_prediction")

    gold = execute_sql(db_path, gold_sql)
    if not gold.ok:
        # A broken gold query is a dataset defect, not a model failure. Flag it so these
        # examples can be excluded rather than silently counted as model errors.
        return Verdict(False, "gold_failed", pred_error=gold.error)

    pred = execute_sql(db_path, pred_sql)
    if not pred.ok:
        return Verdict(False, "exec_error", pred_error=pred.error, n_gold_rows=len(gold.rows))

    ordered = gold_is_ordered(gold_sql)
    same = _norm_rows(pred.rows, ordered) == _norm_rows(gold.rows, ordered)

    # Spider gold queries sometimes select extra columns the question didn't ask for.
    # We keep strict set equality -- looser matching would inflate every arm equally but
    # make the absolute accuracy number meaningless to an outside reader.
    return Verdict(
        correct=same,
        reason="match" if same else "result_mismatch",
        n_pred_rows=len(pred.rows),
        n_gold_rows=len(gold.rows),
    )
