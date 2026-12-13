"""Per-turn observability: latency, tool calls, token usage, exact prompts.

Every turn produces one *run* record, returned to the caller and persisted to
its own Mongo collection (separate from the checkpoints, which hold graph state
rather than history-of-execution).

Two audiences:

  * debugging — "what did this session actually do, and where did the time go"
  * evaluation — a later eval harness needs the exact input the model saw, the
    exact output, the tools it called and what they returned. With a rolling
    summary the input is *not* reconstructible from the transcript, since it
    depends on when summarization happened to fire. So it is recorded verbatim.

Capture is via a LangChain callback handler, so it sees every model and tool
call the graph makes without any node having to cooperate.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from datetime import datetime, timezone
from itertools import count
from typing import Any
from uuid import uuid4

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection

from . import pricing
from .config import settings

# The `lc_source` Deep Agents puts on its summarizer's model calls.
SUMMARIZATION = "summarization"

MAX_TEXT = 8_000  # per recorded field, so one runaway tool can't bloat a record

# Process-local monotonic counter. Ordering within a process is what makes
# pagination stable; across processes `started_at` still separates runs.
_SEQUENCE = count(1)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _clip(value: Any) -> Any:
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "…[clipped]"


# Cache accounting is the one part of prompt caching that needs no per-provider
# branching: langchain normalises it into `usage_metadata.input_token_details`
# for all of them — Anthropic reports `cache_read`/`cache_creation` (plus a
# per-TTL `ephemeral_*` split, since a 1h write is dearer than a 5m one), OpenAI
# reports `cache_read`, prefixed with the service tier on priority/flex traffic,
# and Google maps `cached_content_token_count` onto the same `cache_read`.
#
# The details are a BREAKDOWN of `input_tokens`, never an addition to it. Pricing
# depends on that, so read pricing.estimate before changing what's collected here.
_CACHE_READ_KEYS = ("cache_read", "priority_cache_read", "flex_cache_read")
_CACHE_WRITE_KEYS = (
    "cache_creation",
    "priority_cache_creation",
    "flex_cache_creation",
    # Anthropic's 5m bucket. It zeroes the generic `cache_creation` key when it
    # emits these, so summing both is not double counting.
    "ephemeral_5m_input_tokens",
)


def _cache_tokens(usage: dict | None) -> dict[str, int]:
    """The cached slice of one call's input, split by how it's billed."""
    details = (usage or {}).get("input_token_details") or {}

    def summed(keys) -> int:
        return sum(details.get(key) or 0 for key in keys)

    return {
        "cache_read_tokens": summed(_CACHE_READ_KEYS),
        "cache_write_tokens": summed(_CACHE_WRITE_KEYS),
        "cache_write_1h_tokens": details.get("ephemeral_1h_input_tokens") or 0,
    }


def prompt_fingerprint(text: str) -> str:
    """Short hash of a system prompt, so config drift between runs is visible."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def config_fingerprint(agent) -> str:
    """Hash of everything about the agent that changes model behaviour: its
    prompt, model, and the files and skills it answers from. `prompt_fingerprint`
    moves only when the prompt does; this moves when a file is edited too."""
    material = json.dumps(
        {"prompt": agent.system_prompt, "model": agent.model, "files": agent.manifest},
        sort_keys=True,
    )
    return hashlib.sha256(material.encode()).hexdigest()[:12]


def _dump_for_replay(message: Any) -> dict:
    """A message with everything a provider needs to accept it back.

    The transcript view (`app._dump`) flattens to {role, content} for humans;
    this keeps `tool_calls` and `tool_call_id` so the recorded prompt is a valid
    request rather than a lossy picture of one. Without them the assistant turn
    that called a tool serialises as empty content and the tool result has
    nothing to pair with — both providers reject that list.
    """
    content = message.content
    out: dict[str, Any] = {
        "role": message.type,
        # Structured content (block lists) is kept as-is; only text is clipped.
        "content": _clip(content) if isinstance(content, str) else content,
    }
    if calls := getattr(message, "tool_calls", None):
        out["tool_calls"] = [
            {"id": c.get("id"), "name": c["name"], "args": c["args"]} for c in calls
        ]
    if message.type == "tool":
        out["tool_call_id"] = getattr(message, "tool_call_id", None)
        out["name"] = getattr(message, "name", None)
    return out


class RunRecorder(AsyncCallbackHandler):
    """Collects one turn's steps. One instance per turn — not reusable."""

    def __init__(self, *, record_prompts: bool = True) -> None:
        self.record_prompts = record_prompts
        self.steps: list[dict] = []
        self._open: dict[Any, dict] = {}
        self._t0 = time.perf_counter()
        self.started_at = _now()
        self.first_token_ms: float | None = None
        self.first_visible_token_ms: float | None = None
        self.first_tool_announced_ms: float | None = None
        self.tools_offered: list | None = None

    # ── timing helpers ───────────────────────────────────────────────────────

    def _elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000, 1)

    def _begin(self, run_id: Any, step: dict) -> None:
        step["started_ms"] = self._elapsed_ms()
        step["_t"] = time.perf_counter()
        self._open[run_id] = step

    def _finish(self, run_id: Any, **fields: Any) -> None:
        step = self._open.pop(run_id, None)
        if step is None:  # a callback we never saw the start of
            step = {"type": "unknown", "started_ms": self._elapsed_ms()}
            step["_t"] = time.perf_counter()
        step["duration_ms"] = round((time.perf_counter() - step.pop("_t")) * 1000, 1)
        step.update(fields)
        self.steps.append(step)

    # ── model calls ──────────────────────────────────────────────────────────

    async def on_chat_model_start(
        self, serialized, messages, *, run_id=None, metadata=None, **kwargs
    ) -> None:
        turns = messages[0] if messages else []
        if self.tools_offered is None:
            self.tools_offered = (kwargs.get("invocation_params") or {}).get("tools")
        step = {
            "type": "llm",
            "node": (metadata or {}).get("langgraph_node"),
            # Deep Agents summarizes inside the `model` node, so the node cannot
            # tell answering from compacting. Its summary call says so here.
            "source": (metadata or {}).get("lc_source"),
            "model": (metadata or {}).get("ls_model_name"),
            "input_messages": len(turns),
        }
        if self.record_prompts:
            # The exact thing the model saw, in replayable form. This is the
            # field an eval harness needs and cannot rebuild from the transcript.
            step["prompt"] = [_dump_for_replay(m) for m in turns]
        self._begin(run_id, step)

    async def on_llm_new_token(self, token: str, **kwargs) -> None:
        if self.first_token_ms is None:
            self.first_token_ms = self._elapsed_ms()

    def note_visible_token(self) -> None:
        """Called when the first token is actually sent to the client.

        `first_token_ms` latches on the first token of the *first* model call,
        which on a tool-using turn is the call that emits tool_calls and no
        visible text. What a user perceives as latency is this instead.
        """
        if self.first_visible_token_ms is None:
            self.first_visible_token_ms = self._elapsed_ms()

    def note_tool_announced(self) -> None:
        """Called when the client is told a tool call has started.

        On a tool-using turn the model names the tool about a second before the
        answer's first word exists, so this is when the client stops waiting in
        silence. Recorded so a regression shows up in an eval.
        """
        if self.first_tool_announced_ms is None:
            self.first_tool_announced_ms = self._elapsed_ms()

    async def on_llm_end(self, response: LLMResult, *, run_id=None, **kwargs) -> None:
        usage, text, tool_calls = {}, "", []
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if message is None:
                    text += generation.text or ""
                    continue
                text += getattr(message, "text", "") or ""
                tool_calls += [
                    # The id is the correlation key between this call and the
                    # tool step that answers it — and between the step list and
                    # the recorded prompt.
                    {"id": c.get("id"), "name": c["name"], "args": c["args"]}
                    for c in (getattr(message, "tool_calls", None) or [])
                ]
                usage = getattr(message, "usage_metadata", None) or usage

        cached = _cache_tokens(usage)
        counts = {
            # `input_tokens` is the whole prompt; the cache counts below are a
            # slice of it, not an addition — see `_cache_tokens`.
            "input_tokens": (usage or {}).get("input_tokens"),
            "output_tokens": (usage or {}).get("output_tokens"),
            "total_tokens": (usage or {}).get("total_tokens"),
            **cached,
        }
        # The model name comes from the step we opened, not from the response —
        # providers don't consistently echo it back.
        model = (self._open.get(run_id) or {}).get("model")
        self._finish(
            run_id,
            output=_clip(text),
            tool_calls=tool_calls,
            usage=counts,
            cost=pricing.estimate(
                model,
                counts["input_tokens"] or 0,
                counts["output_tokens"] or 0,
                **cached,
            ),
        )

    async def on_llm_error(self, error: BaseException, *, run_id=None, **kwargs) -> None:
        self._finish(run_id, error=_clip(repr(error)))

    # ── tool calls ───────────────────────────────────────────────────────────

    async def on_tool_start(
        self, serialized, input_str, *, run_id=None, metadata=None, **kwargs
    ) -> None:
        self._begin(
            run_id,
            {
                "type": "tool",
                "node": (metadata or {}).get("langgraph_node"),
                "name": (serialized or {}).get("name"),
                "input": _clip(input_str),
            },
        )

    async def on_tool_end(self, output: Any, *, run_id=None, **kwargs) -> None:
        self._finish(run_id, output=_clip(getattr(output, "content", output)))

    async def on_tool_error(
        self, error: BaseException, *, run_id=None, **kwargs
    ) -> None:
        self._finish(run_id, error=_clip(repr(error)))

    # ── the finished record ──────────────────────────────────────────────────

    @property
    def summarized_this_turn(self) -> bool:
        """Did the summarizer actually call a model on this turn?

        Deep Agents' summarization middleware runs before every model call but
        only calls the model once the thread crosses its token threshold, so
        this is the field that answers "did this turn pay for compaction".
        """
        return any(
            s["type"] == "llm" and s.get("source") == SUMMARIZATION
            for s in self.steps
        )

    @staticmethod
    def _busy_ms(steps: list[dict]) -> float:
        """Wall-clock time during which at least one of these steps was running.

        Summing durations double-counts anything concurrent — parallel tool calls
        could report more tool time than the turn took, which then drove
        `overhead_ms` negative. This merges overlapping intervals instead.
        """
        spans = sorted(
            (s["started_ms"], s["started_ms"] + s["duration_ms"])
            for s in steps
            if "started_ms" in s and "duration_ms" in s
        )
        busy, current_end = 0.0, None
        for start, end in spans:
            if current_end is None or start > current_end:
                busy += end - start
                current_end = end
            elif end > current_end:
                busy += end - current_end
                current_end = end
        return round(busy, 1)

    def summary(self) -> dict:
        """Latency breakdown, token totals and cost across the turn."""
        llm = [s for s in self.steps if s["type"] == "llm"]
        tools = [s for s in self.steps if s["type"] == "tool"]
        total_ms = self._elapsed_ms()
        model_ms = self._busy_ms(llm)
        tool_ms = self._busy_ms(tools)
        return {
            "total_ms": total_ms,
            "model_ms": model_ms,
            "tool_ms": tool_ms,
            # Whatever isn't model or tool time: graph overhead, mongo
            # writes, our own summarize/serialize work. Clamped at zero —
            # concurrent steps can leave the parts summing above wall-clock.
            "overhead_ms": max(
                0.0, round(total_ms - model_ms - tool_ms, 1)
            ),
            "first_token_ms": self.first_token_ms,
            "first_visible_token_ms": self.first_visible_token_ms,
            "first_tool_announced_ms": self.first_tool_announced_ms,
            # The headline number: how long the client sat with nothing at all.
            # Whichever came first, because either one ends the silence.
            "first_output_ms": min(
                [
                    value
                    for value in (
                        self.first_visible_token_ms,
                        self.first_tool_announced_ms,
                    )
                    if value is not None
                ],
                default=None,
            ),
            "model_calls": len(llm),
            "tool_calls": len(tools),
            "usage": {
                key: sum((s.get("usage") or {}).get(key) or 0 for s in llm)
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "total_tokens",
                    "cache_read_tokens",
                    "cache_write_tokens",
                    "cache_write_1h_tokens",
                )
            },
            "cost": pricing.total([s.get("cost") for s in llm]),
            # Where the money went: answering vs compacting. Makes the cost of
            # the rolling summary visible instead of buried in the total.
            "cost_by_node": {
                node: pricing.total(
                    [s.get("cost") for s in llm if s.get("node") == node]
                )["total_usd"]
                for node in sorted({s.get("node") for s in llm if s.get("node")})
            },
            # The summarizer runs inside the `model` node, so cost_by_node cannot
            # show it. This is what compaction cost on this turn.
            "summarization_usd": pricing.total(
                [s.get("cost") for s in llm if s.get("source") == SUMMARIZATION]
            )["total_usd"],
        }

    def build(
        self,
        *,
        session_id: str,
        agent,
        message: str,
        status: str,
        user_id: str | None = None,
        reply: str | None = None,
        error: str | None = None,
    ) -> dict:
        return {
            "run_id": uuid4().hex,
            "session_id": session_id,
            # Whose turn this was, so spend and quality can be read per user and
            # not only per agent. Attribution, not authorization — sessions.py.
            "user_id": user_id,
            "agent_id": agent.id,
            "model": agent.model,
            # Lets an eval spot that an agent's prompt changed between runs.
            "prompt_fingerprint": prompt_fingerprint(agent.system_prompt),
            # …and that its model or files changed. A regression is otherwise
            # unattributable.
            "config_fingerprint": config_fingerprint(agent),
            # The tools the model was offered, as the provider saw them. Same
            # messages + different tools = different request, so a replay needs it.
            "tools_offered": self.tools_offered,
            "model_params": {
                "temperature": settings.temperature,
                "max_output_tokens": settings.max_output_tokens,
                "recursion_limit": settings.recursion_limit,
            },
            "status": status,
            "message": _clip(message),
            "reply": _clip(reply) if reply is not None else None,
            "error": error,
            # Did compaction run on THIS turn, vs. a summary merely being active.
            "summarized_this_turn": self.summarized_this_turn,
            "started_at": self.started_at,
            "finished_at": _now(),
            # Mongo truncates datetimes to milliseconds, so same-millisecond runs
            # would order nondeterministically and a paginating eval job could
            # double-count or skip. This is the tiebreaker.
            "seq": next(_SEQUENCE),
            "latency": self.summary(),
            # Completion order != execution order once steps run concurrently.
            "steps": sorted(
                ({k: v for k, v in s.items() if k != "_t"} for s in self.steps),
                key=lambda s: s.get("started_ms", 0),
            ),
        }


class RunStore:
    """Run records in Mongo. Writes are off-thread — pymongo blocks."""

    def __init__(self, client: MongoClient, db_name: str, collection: str, ttl_seconds: int | None = None):
        self.collection: Collection = client[db_name][collection]
        self._ttl = ttl_seconds

    async def ensure_indexes(self) -> None:
        def build() -> None:
            self.collection.create_index([("run_id", ASCENDING)], unique=True)
            # (started_at, seq) is the sort key everywhere — the sequence breaks
            # ties within a millisecond so pagination can't repeat or skip.
            self.collection.create_index(
                [("session_id", ASCENDING), ("started_at", ASCENDING), ("seq", ASCENDING)]
            )
            self.collection.create_index(
                [("agent_id", ASCENDING), ("started_at", DESCENDING), ("seq", DESCENDING)]
            )
            self.collection.create_index(
                [("user_id", ASCENDING), ("started_at", DESCENDING), ("seq", DESCENDING)]
            )
            self.collection.create_index(
                [("started_at", DESCENDING), ("seq", DESCENDING)]
            )
            if self._ttl:
                self.collection.create_index(
                    [("started_at", ASCENDING)], expireAfterSeconds=self._ttl
                )

        await asyncio.to_thread(build)

    async def save(self, run: dict) -> None:
        await asyncio.to_thread(self.collection.insert_one, dict(run))

    async def for_session(self, session_id: str, limit: int = 50) -> list[dict]:
        return await asyncio.to_thread(
            lambda: list(
                self.collection.find({"session_id": session_id}, {"_id": False})
                .sort([("started_at", ASCENDING), ("seq", ASCENDING)])
                .limit(limit)
            )
        )

    async def get(self, run_id: str) -> dict | None:
        return await asyncio.to_thread(
            self.collection.find_one, {"run_id": run_id}, {"_id": False}
        )

    async def query(
        self,
        agent_id: str | None = None,
        limit: int = 100,
        cursor: dict | None = None,
        user_id: str | None = None,
    ) -> tuple[list[dict], dict | None]:
        """Newest first, with a cursor. The entry point for an eval harness.

        Returns (runs, next_cursor). Pass the cursor back to continue; it is a
        keyset over (started_at, seq), so inserts during a walk can't cause a
        repeat or a skip the way offset paging would.
        """
        criteria: dict = {"agent_id": agent_id} if agent_id else {}
        if user_id is not None:
            criteria["user_id"] = user_id
        if cursor:
            # Strictly "older than" the last row returned.
            criteria["$or"] = [
                {"started_at": {"$lt": cursor["started_at"]}},
                {
                    "started_at": cursor["started_at"],
                    "seq": {"$lt": cursor["seq"]},
                },
            ]

        def fetch() -> list[dict]:
            return list(
                self.collection.find(criteria, {"_id": False})
                .sort([("started_at", DESCENDING), ("seq", DESCENDING)])
                .limit(limit)
            )

        runs = await asyncio.to_thread(fetch)
        # Only hand back a cursor when the page was full — otherwise the caller
        # is at the end and another request would just return nothing.
        next_cursor = (
            {"started_at": runs[-1]["started_at"], "seq": runs[-1].get("seq", 0)}
            if len(runs) == limit
            else None
        )
        return runs, next_cursor

    async def delete_session(self, session_id: str) -> int:
        result = await asyncio.to_thread(
            self.collection.delete_many, {"session_id": session_id}
        )
        return result.deleted_count
