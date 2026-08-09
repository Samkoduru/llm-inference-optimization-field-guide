"""The agentic text-to-SQL loop, instrumented for inference measurement.

Design note on why this uses a text protocol instead of native OpenAI tool-calling:
vLLM's tool-call parsers are a separate moving part that behaves differently across
quantized checkpoints. If an INT4 arm emitted slightly malformed JSON, we would be
measuring the tool parser, not the quantization. A rigid text protocol parses
identically for every arm, so any accuracy delta is attributable to the technique under
test. This is recorded in reports/METHODOLOGY.md.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .prompts import SYSTEM_PROMPT_FULL, build_user_message
from .verify import execute_sql, verify

MAX_TURNS = 6
MAX_OBS_ROWS = 20
MAX_TOKENS_PER_TURN = 900


@dataclass
class TurnMetrics:
    turn: int
    ttft_s: float                 # time to first token
    total_s: float                # full turn wall clock
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int            # prefix-cache hits reported by the server
    tpot_ms: float                # mean ms per output token after the first
    action: str | None = None
    finish_reason: str | None = None


@dataclass
class TaskResult:
    task_id: str
    db_id: str
    hardness: str
    question: str
    gold_sql: str
    pred_sql: str | None
    correct: bool
    verdict_reason: str
    n_turns: int
    tool_errors: int
    wall_s: float
    turns: list[TurnMetrics] = field(default_factory=list)
    error: str | None = None

    @property
    def prompt_tokens(self) -> int:
        return sum(t.prompt_tokens for t in self.turns)

    @property
    def completion_tokens(self) -> int:
        return sum(t.completion_tokens for t in self.turns)

    @property
    def cached_tokens(self) -> int:
        return sum(t.cached_tokens for t in self.turns)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["prompt_tokens"] = self.prompt_tokens
        d["completion_tokens"] = self.completion_tokens
        d["cached_tokens"] = self.cached_tokens
        return d


# --- Action parsing ------------------------------------------------------------------

_ACTION_RE = re.compile(
    r"^\s*ACTION:\s*(list_tables|describe_table|execute_sql|submit_answer)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

VALID_ACTIONS = {"list_tables", "describe_table", "execute_sql", "submit_answer"}


def parse_action(text: str) -> tuple[str | None, str]:
    """Extract the first ACTION and its argument (everything to the next ACTION/end)."""
    # Strip any reasoning block so a <think> mention of an action can't be parsed as one.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL)

    m = _ACTION_RE.search(text)
    if not m:
        return None, ""

    action = m.group(1).lower()
    rest = text[m.end():]
    nxt = _ACTION_RE.search(rest)
    arg = (rest[: nxt.start()] if nxt else rest).strip()

    # Models sometimes fence the SQL despite instructions; unwrap it.
    fence = re.match(r"^```(?:sql)?\s*\n(.*?)\n```", arg, re.DOTALL)
    if fence:
        arg = fence.group(1).strip()
    # Drop a trailing OBSERVATION the model hallucinated for itself.
    arg = re.split(r"\n\s*OBSERVATION:", arg, maxsplit=1)[0].strip()
    return action, arg


def _fmt_rows(rows: list[tuple], limit: int = MAX_OBS_ROWS) -> str:
    if not rows:
        return "0 rows"
    shown = rows[:limit]
    body = "\n".join("  " + " | ".join("NULL" if c is None else str(c)[:60] for c in r) for r in shown)
    suffix = f"\n  ... ({len(rows) - limit} more rows)" if len(rows) > limit else ""
    return f"{len(rows)} rows:\n{body}{suffix}"


# --- Environment ---------------------------------------------------------------------

def run_action(action: str, arg: str, db_file: Path, schema) -> tuple[str, bool]:
    """Execute one action against the real database. Returns (observation, is_error)."""
    if action == "list_tables":
        return ", ".join(schema.tables.keys()), False

    if action == "describe_table":
        name = arg.strip().strip('"').strip("'").split("\n")[0].strip()
        match = next((t for t in schema.tables.values() if t.name.lower() == name.lower()), None)
        if match is None:
            avail = ", ".join(schema.tables.keys())
            return f"ERROR - no such table: {name}. Available tables: {avail}", True
        cols = ", ".join(f"{c} {t.upper()}" for c, t in match.columns)
        out = [f"{match.name}({cols})"]
        if match.primary_keys:
            out.append(f"primary key: {', '.join(match.primary_keys)}")
        for col, rt, rc in match.foreign_keys:
            out.append(f"foreign key: {col} -> {rt}.{rc}")
        res = execute_sql(db_file, f'SELECT * FROM "{match.name}" LIMIT 3')
        if res.ok and res.rows:
            out.append("sample rows:")
            for r in res.rows:
                out.append("  " + " | ".join("NULL" if c is None else str(c)[:40] for c in r))
        return "\n".join(out), False

    if action in ("execute_sql", "submit_answer"):
        if not arg.strip():
            return "ERROR - empty SQL", True
        res = execute_sql(db_file, arg)
        if not res.ok:
            return f"ERROR - {res.error}", True
        return _fmt_rows(res.rows), False

    return f"ERROR - unknown action: {action}", True


# --- The loop ------------------------------------------------------------------------

async def run_task(
    client,
    model: str,
    task,
    schema,
    schema_card: str,
    db_file: Path,
    sampling: dict,
    max_turns: int = MAX_TURNS,
    system_prompt: str | None = None,
) -> TaskResult:
    """Run one Spider question to completion, capturing per-turn inference metrics."""
    messages = [
        {"role": "system", "content": system_prompt or SYSTEM_PROMPT_FULL},
        {"role": "user", "content": build_user_message(schema_card, task.question)},
    ]

    turns: list[TurnMetrics] = []
    pred_sql: str | None = None
    tool_errors = 0
    t_start = time.perf_counter()
    err: str | None = None

    for turn_i in range(max_turns):
        try:
            t0 = time.perf_counter()
            ttft = None
            chunks: list[str] = []
            usage = None
            finish_reason = None

            stream = await client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
                max_tokens=MAX_TOKENS_PER_TURN,
                **sampling,
            )
            async for ev in stream:
                if ev.usage is not None:
                    usage = ev.usage
                if ev.choices:
                    delta = ev.choices[0].delta
                    if delta and delta.content:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        chunks.append(delta.content)
                    if ev.choices[0].finish_reason:
                        finish_reason = ev.choices[0].finish_reason

            total_s = time.perf_counter() - t0
            text = "".join(chunks)

            ptok = getattr(usage, "prompt_tokens", 0) or 0
            ctok = getattr(usage, "completion_tokens", 0) or 0
            details = getattr(usage, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) or 0 if details else 0

            if ttft is None:
                ttft = total_s
            tpot_ms = ((total_s - ttft) / max(ctok - 1, 1)) * 1000

            action, arg = parse_action(text)
            turns.append(
                TurnMetrics(
                    turn=turn_i, ttft_s=ttft, total_s=total_s, prompt_tokens=ptok,
                    completion_tokens=ctok, cached_tokens=cached, tpot_ms=tpot_ms,
                    action=action, finish_reason=finish_reason,
                )
            )

            messages.append({"role": "assistant", "content": text})

            if action is None:
                tool_errors += 1
                messages.append({
                    "role": "user",
                    "content": ("OBSERVATION: ERROR - no valid ACTION found. Reply with "
                                "exactly one line 'ACTION: <name>' followed by its argument."),
                })
                continue

            if action == "submit_answer":
                pred_sql = arg
                break

            obs, is_err = run_action(action, arg, db_file, schema)
            tool_errors += int(is_err)
            messages.append({"role": "user", "content": f"OBSERVATION: {obs}"})

        except Exception as e:  # network/server failure -- record, don't crash the sweep
            err = f"{type(e).__name__}: {e}"
            break

    wall = time.perf_counter() - t_start

    if pred_sql is None and err is None:
        # Ran out of turns. Fall back to the last SQL the agent successfully executed,
        # which is what a real deployment would surface rather than nothing.
        for m in reversed(messages):
            if m["role"] == "assistant":
                a, arg = parse_action(m["content"])
                if a == "execute_sql" and arg.strip():
                    pred_sql = arg
                    break

    v = verify(db_file, pred_sql, task.gold_sql)

    return TaskResult(
        task_id=task.task_id, db_id=task.db_id, hardness=task.hardness,
        question=task.question, gold_sql=task.gold_sql, pred_sql=pred_sql,
        correct=v.correct, verdict_reason=v.reason if err is None else "harness_error",
        n_turns=len(turns), tool_errors=tool_errors, wall_s=wall, turns=turns, error=err,
    )


async def run_all(
    client, model: str, tasks, schemas, schema_cards, spider_root: Path,
    sampling: dict, concurrency: int = 8, max_turns: int = MAX_TURNS,
    system_prompt: str | None = None,
) -> list[TaskResult]:
    """Run the task set at a fixed concurrency -- the batch-size axis of the sweep."""
    from .spider import db_path

    sem = asyncio.Semaphore(concurrency)

    # The context-compression arm supplies per-task cards; every other arm shares one
    # card per database. Resolve through `for_task` when it exists so the pruned arm
    # actually takes effect rather than silently falling back to the full schema.
    lookup = getattr(schema_cards, "for_task", None)

    def card_for(t):
        return lookup(t.task_id, t.db_id) if lookup else schema_cards[t.db_id]

    async def one(t):
        async with sem:
            return await run_task(
                client, model, t, schemas[t.db_id], card_for(t),
                db_path(t.db_id, spider_root), sampling, max_turns, system_prompt,
            )

    return await asyncio.gather(*[one(t) for t in tasks])
