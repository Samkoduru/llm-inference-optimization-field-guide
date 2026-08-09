"""Application-layer context compression: prune the schema card per question.

This is the cheapest optimization in the whole matrix -- it needs no GPU feature, no
kernel, no quantization, just deciding not to send tokens. It is included precisely
because the interesting result is how it ranks against techniques that require far more
engineering.

The pruner is deliberately dumb (lexical overlap, no embedding model). A learned pruner
would be a second model in the loop and would need its own latency accounting, which
would muddy the comparison.
"""

from __future__ import annotations

import re
from pathlib import Path

# Always keep at least this many tables so a bad lexical match can't strand the agent
# with an empty schema -- that would show up as an accuracy collapse attributable to the
# pruner's recall rather than to context compression as a technique.
MIN_TABLES = 3

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set[str]:
    out: set[str] = set()
    for w in _WORD_RE.findall(s.lower()):
        out.add(w)
        # snake_case and camelCase identifiers need splitting to match prose.
        if len(w) > 3 and w.endswith("s"):
            out.add(w[:-1])
    return out


def _table_terms(table) -> set[str]:
    terms = set()
    for chunk in [table.name] + [c for c, _ in table.columns]:
        parts = re.split(r"[_\s]+|(?<=[a-z])(?=[A-Z])", chunk)
        for p in parts:
            if p:
                terms |= _tokens(p)
    return terms


def relevant_tables(schema, question: str) -> list[str]:
    """Score tables by lexical overlap with the question; keep the top ones plus FK closure."""
    q = _tokens(question)

    scored = []
    for name, tbl in schema.tables.items():
        overlap = len(_table_terms(tbl) & q)
        scored.append((overlap, name))
    scored.sort(key=lambda x: (-x[0], x[1]))

    keep = {n for s, n in scored if s > 0}
    for _, n in scored:
        if len(keep) >= MIN_TABLES:
            break
        keep.add(n)

    # A join needs both sides. Pull in anything the kept tables reference, one hop.
    for name in list(keep):
        tbl = schema.tables.get(name)
        if tbl:
            for _, ref_tbl, _ in tbl.foreign_keys:
                keep.add(ref_tbl)
    # ...and anything referencing them, so bridge tables survive.
    for name, tbl in schema.tables.items():
        if any(ref in keep for _, ref, _ in tbl.foreign_keys):
            keep.add(name)

    return [n for n in schema.tables if n in keep]


def render_pruned_card(schema, question: str, spider_root: Path, sample_rows: int = 2) -> str:
    """Re-render a schema card containing only the tables this question plausibly needs."""
    from .spider import Schema, render_schema_card

    keep = set(relevant_tables(schema, question))
    sub = Schema(db_id=schema.db_id, tables={k: v for k, v in schema.tables.items() if k in keep})
    return render_schema_card(sub, sample_rows=sample_rows, spider_root=spider_root)


def prune_schema_cards(schemas, full_cards: dict[str, str], tasks, spider_root: Path) -> dict:
    """Per-task pruned cards, keyed by task_id.

    Note the tradeoff this creates and which the results should show: pruning shrinks the
    prompt, but a *per-question* prefix is no longer shared across questions on the same
    database, so it works directly against prefix caching. That tension is the point.
    """
    cards = {}
    for t in tasks:
        cards[t.task_id] = render_pruned_card(schemas[t.db_id], t.question, spider_root)

    # The agent loop looks cards up by db_id; wrap so it can also resolve per-task.
    class _PerTask(dict):
        def __init__(self, per_task, fallback):
            super().__init__(fallback)
            self.per_task = per_task

        def for_task(self, task_id, db_id):
            return self.per_task.get(task_id, self.get(db_id, ""))

    return _PerTask(cards, full_cards)
