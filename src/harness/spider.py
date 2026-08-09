"""Spider dev-set loading, schema cards, and the fixed evaluation subsample.

The subsample is chosen once, with a fixed seed, and reused by every configuration in
the sweep. Comparing configs on different examples would make every number in the blog
worthless, so the task list is treated as immutable input.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIDER_ROOT = REPO_ROOT / "data" / "raw" / "spider_data"

SUBSAMPLE_SEED = 1337


@dataclass
class Table:
    name: str
    columns: list[tuple[str, str]] = field(default_factory=list)  # (col_name, type)
    primary_keys: list[str] = field(default_factory=list)
    foreign_keys: list[tuple[str, str, str]] = field(default_factory=list)  # (col, ref_tbl, ref_col)


@dataclass
class Schema:
    db_id: str
    tables: dict[str, Table]


@dataclass
class Task:
    task_id: str
    db_id: str
    question: str
    gold_sql: str
    hardness: str


def _load_json(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_schemas(spider_root: Path = SPIDER_ROOT) -> dict[str, Schema]:
    """Parse tables.json into per-database schema objects."""
    raw = _load_json(spider_root / "tables.json")
    schemas: dict[str, Schema] = {}

    for entry in raw:
        db_id = entry["db_id"]
        tbl_names = entry["table_names_original"]
        tables = {n: Table(name=n) for n in tbl_names}

        # column_names_original is [[table_idx, col_name], ...] with a leading [-1, "*"].
        cols = entry["column_names_original"]
        col_types = entry["column_types"]
        for idx, (tbl_idx, col_name) in enumerate(cols):
            if tbl_idx < 0:
                continue
            tables[tbl_names[tbl_idx]].columns.append((col_name, col_types[idx]))

        for pk_idx in entry.get("primary_keys", []):
            tbl_idx, col_name = cols[pk_idx]
            if tbl_idx >= 0:
                tables[tbl_names[tbl_idx]].primary_keys.append(col_name)

        for src_idx, dst_idx in entry.get("foreign_keys", []):
            s_tbl, s_col = cols[src_idx]
            d_tbl, d_col = cols[dst_idx]
            if s_tbl >= 0 and d_tbl >= 0:
                tables[tbl_names[s_tbl]].foreign_keys.append(
                    (s_col, tbl_names[d_tbl], d_col)
                )

        schemas[db_id] = Schema(db_id=db_id, tables=tables)

    return schemas


def db_path(db_id: str, spider_root: Path = SPIDER_ROOT) -> Path:
    return spider_root / "database" / db_id / f"{db_id}.sqlite"


def render_schema_card(schema: Schema, sample_rows: int = 2, spider_root: Path = SPIDER_ROOT) -> str:
    """Render a database as a DDL-style card with a couple of real sample rows.

    Sample rows matter more than they look: they disambiguate value formats (is a date
    '2019-01-01' or '01/2019'?) which is a large share of text-to-SQL errors. They also
    make the card big enough to be a realistic agent prefix.
    """
    from .verify import execute_sql

    out: list[str] = [f"-- Database: {schema.db_id}"]

    for tbl in schema.tables.values():
        cols_rendered = []
        for col_name, col_type in tbl.columns:
            bits = f'  "{col_name}" {col_type.upper()}'
            if col_name in tbl.primary_keys:
                bits += " PRIMARY KEY"
            cols_rendered.append(bits)
        for col, ref_tbl, ref_col in tbl.foreign_keys:
            cols_rendered.append(f'  FOREIGN KEY ("{col}") REFERENCES "{ref_tbl}"("{ref_col}")')

        out.append(f'CREATE TABLE "{tbl.name}" (')
        out.append(",\n".join(cols_rendered))
        out.append(");")

        if sample_rows > 0:
            res = execute_sql(db_path(schema.db_id, spider_root), f'SELECT * FROM "{tbl.name}" LIMIT {sample_rows}')
            if res.ok and res.rows:
                header = ", ".join(c for c, _ in tbl.columns)
                out.append(f"-- sample rows ({tbl.name}): {header}")
                for r in res.rows:
                    cells = ["NULL" if c is None else str(c)[:40] for c in r]
                    out.append("--   " + " | ".join(cells))
        out.append("")

    return "\n".join(out)


# --- Difficulty stratification -------------------------------------------------------
# Spider's official hardness rules count SQL components. We reimplement the spirit of it
# with a syntactic proxy: enough to stratify the subsample so easy questions don't
# dominate and mask accuracy regressions in the quantized arms.

_AGG_RE = re.compile(r"\b(count|sum|avg|min|max)\s*\(", re.I)


def estimate_hardness(sql: str) -> str:
    s = sql.lower()
    score = 0
    score += len(re.findall(r"\bjoin\b", s))
    score += len(re.findall(r"\bwhere\b", s))
    score += 2 * len(re.findall(r"\bgroup\s+by\b", s))
    score += len(re.findall(r"\border\s+by\b", s))
    score += 2 * len(re.findall(r"\bhaving\b", s))
    score += 3 * len(re.findall(r"\b(intersect|union|except)\b", s))
    score += 2 * (s.count("select") - 1)  # nested queries
    score += len(_AGG_RE.findall(s))

    if score <= 1:
        return "easy"
    if score <= 3:
        return "medium"
    if score <= 6:
        return "hard"
    return "extra"


def load_tasks(spider_root: Path = SPIDER_ROOT) -> list[Task]:
    raw = _load_json(spider_root / "dev.json")
    tasks = []
    for i, ex in enumerate(raw):
        tasks.append(
            Task(
                task_id=f"dev-{i:04d}",
                db_id=ex["db_id"],
                question=ex["question"].strip(),
                gold_sql=ex["query"].strip(),
                hardness=estimate_hardness(ex["query"]),
            )
        )
    return tasks


def subsample(
    tasks: list[Task],
    n: int = 80,
    seed: int = SUBSAMPLE_SEED,
    spider_root: Path = SPIDER_ROOT,
) -> list[Task]:
    """Pick a fixed, difficulty-stratified, DB-diverse evaluation set.

    Stratifying matters for this experiment specifically: quantization damage shows up
    on hard multi-join questions long before it shows up on `SELECT count(*)`. An
    unstratified sample would under-report the accuracy cost of INT4.
    """
    rng = random.Random(seed)

    # Drop any example whose gold query doesn't execute -- a dataset defect would
    # otherwise be charged to the model, identically across arms but confusingly.
    from .verify import execute_sql

    usable = []
    for t in tasks:
        res = execute_sql(db_path(t.db_id, spider_root), t.gold_sql, timeout_s=10)
        if res.ok:
            usable.append(t)

    by_hardness: dict[str, list[Task]] = {}
    for t in usable:
        by_hardness.setdefault(t.hardness, []).append(t)

    # Equal-ish quota per difficulty band, spreading across databases within each band
    # so prefix-cache hit rates aren't an artefact of one database dominating.
    bands = ["easy", "medium", "hard", "extra"]
    per_band = {b: n // len(bands) for b in bands}
    for b in bands[: n % len(bands)]:
        per_band[b] += 1

    picked: list[Task] = []
    for band in bands:
        pool = by_hardness.get(band, [])
        rng.shuffle(pool)
        seen_db: dict[str, int] = {}
        pool.sort(key=lambda t: (seen_db.setdefault(t.db_id, 0),))
        # Round-robin over databases for even coverage.
        by_db: dict[str, list[Task]] = {}
        for t in pool:
            by_db.setdefault(t.db_id, []).append(t)
        order = sorted(by_db.keys())
        rng.shuffle(order)
        i = 0
        while len(picked) < sum(per_band[b] for b in bands[: bands.index(band) + 1]):
            progressed = False
            for dbid in order:
                if by_db[dbid] and i < len(by_db[dbid]):
                    picked.append(by_db[dbid][i])
                    progressed = True
                    if len(picked) >= sum(per_band[b] for b in bands[: bands.index(band) + 1]):
                        break
            i += 1
            if not progressed:
                break

    picked.sort(key=lambda t: t.task_id)
    return picked[:n]
