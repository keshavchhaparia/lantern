"""Lantern: an agent harness over HTTP. One agent folder in, chat sessions out.

Every route but /healthz takes `Authorization: Bearer <API_KEY>` (when API_KEY is
set) and `X-User-Id: <who is asking>`. A session belongs to the user who made it;
any other user gets 404 for it, the same as for an id that does not exist.

    GET    /healthz                      -> backends in use
    POST   /sessions                     -> {session_id, user_id}
    GET    /sessions?limit=&cursor=      -> the caller's conversations, newest first
    GET    /sessions/{id}                -> its messages
    PATCH  /sessions/{id}                -> rename it
    DELETE /sessions/{id}                -> drop its checkpoints, runs and record
    POST   /sessions/{id}/turns          -> {reply, run_id, latency, cost, steps}
    POST   /sessions/{id}/turns/stream   -> SSE: tool_start, tool, delta, done | error
    GET    /sessions/{id}/runs           -> every turn it took, with timings
    GET    /runs/{run_id}                -> one of the caller's turns in full

A session is a LangGraph thread_id in Mongo; the checkpointer keeps the
conversation and the agent's scratch files. One turn at a time per session
(turns.py), any number of sessions at once. Every turn passes the per-user and
global spend ceilings first (limits.py) and leaves a run record with its model,
latency, token usage and cost (runs.py). The agent is a Deep Agent over the
folder's files (agent.py).
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, AsyncIterator
from uuid import uuid4

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.checkpoint.mongodb import MongoDBSaver
from pydantic import BaseModel, Field, field_validator
from pymongo import MongoClient
from sse_starlette.sse import EventSourceResponse

from . import agent as harness
from .config import settings
from .idempotency import COMPLETE, IdempotencyStore
from .limits import Limits, RateLimited, key_for
from .runs import SUMMARIZATION, RunRecorder, RunStore
from .sessions import SessionStore, title_from
from .turns import LockUnavailable, TurnBusy, TurnGate

logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)-8s %(name)s %(message)s")
log = logging.getLogger("lantern")


# ── request bodies ──────────────────────────────────────────────────────────


class TurnIn(BaseModel):
    # Bounded because the message lands in the checkpoint, a single BSON document.
    message: str = Field(min_length=1)

    @field_validator("message")
    @classmethod
    def _within_limit(cls, value: str) -> str:
        if len(value) > settings.max_message_chars:
            raise ValueError(f"message is longer than {settings.max_message_chars} characters")
        if not value.strip():
            raise ValueError("message is blank")
        return value


class SessionPatch(BaseModel):
    title: str = Field(min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not (cleaned := value.strip()):
            raise ValueError("title cannot be blank")
        return cleaned


# ── who is asking ───────────────────────────────────────────────────────────


def caller(
    authorization: str | None = Header(default=None),
    user_id: str | None = Header(default=None, alias="X-User-Id", max_length=200),
) -> str:
    """The user this request is for. The bearer proves the caller may say so."""
    if settings.api_key:
        scheme, _, token = (authorization or "").partition(" ")
        token = token.strip() if scheme.lower() == "bearer" else ""
        if not hmac.compare_digest(token.encode(), settings.api_key.encode()):
            raise HTTPException(401, "missing or wrong API key", headers={"WWW-Authenticate": "Bearer"})
    cleaned = (user_id or "").strip()
    if not cleaned:
        raise HTTPException(400, "X-User-Id header is required: whose conversation is this?")
    return cleaned


async def owned(request: Request, session_id: str, user_id: str = Depends(caller)) -> dict:
    """The session record, if the caller owns it. 404 otherwise, never 403: another person's session must
    look exactly like one that does not exist."""
    record = await request.app.state.sessions.get_owned(user_id, session_id)
    if record is None:
        raise HTTPException(404, "unknown session")
    return record


# ── lifespan ────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = MongoClient(settings.mongo_url, connectTimeoutMS=settings.mongo_connect_timeout_ms,
                         serverSelectionTimeoutMS=settings.mongo_server_selection_timeout_ms)
    try:
        await asyncio.to_thread(client.admin.command, "ping")
    except Exception as exc:
        raise RuntimeError(f"cannot reach mongo at {settings.mongo_url}: {exc}") from exc

    app.state.mongo = client
    app.state.saver = MongoDBSaver(
        client, db_name=settings.mongo_db,
        checkpoint_collection_name=settings.collection("checkpoints"),
        writes_collection_name=settings.collection("checkpoint_writes"),
        ttl=settings.checkpoint_ttl_seconds, serde=harness.checkpoint_serde())
    app.state.agent = harness.profile(settings)
    # A test sets app.state.model before startup to run the real graph on a fake model.
    app.state.graph = harness.build(settings, app.state.saver, getattr(app.state, "model", None))
    app.state.runs = RunStore(client, settings.mongo_db, settings.collection("runs"), settings.run_ttl_seconds)
    await app.state.runs.ensure_indexes()
    app.state.sessions = SessionStore(client, settings.mongo_db, settings.collection("sessions"),
                                      settings.checkpoint_ttl_seconds)
    await app.state.sessions.ensure_indexes()
    app.state.idempotency = IdempotencyStore(client, settings.mongo_db, settings.collection("idempotency"),
                                             settings.idempotency_ttl_seconds)
    await app.state.idempotency.ensure_indexes()
    # Redis when REDIS_URL is set; otherwise both live in Mongo, which is just as correct across
    # replicas. The limiter follows the lock's choice so the two never disagree.
    db = client[settings.mongo_db]
    app.state.turns = await TurnGate.create(
        settings.redis_url, settings.turn_lock_ttl_seconds, db[settings.collection("turn_locks")])
    app.state.limits = Limits.create(settings, redis_client=app.state.turns.redis,
                                     mongo_collection=db[settings.collection("limits")])
    try:
        yield
    finally:
        await app.state.turns.aclose()
        client.close()


app = FastAPI(title="Lantern", lifespan=lifespan)


# ── helpers ─────────────────────────────────────────────────────────────────


def _config(session_id: str, recorder: RunRecorder | None = None) -> dict:
    config: dict = {"configurable": {"thread_id": session_id}, "recursion_limit": settings.recursion_limit}
    if recorder is not None:
        config["callbacks"] = [recorder]
    return config


def _dump(message: Any) -> dict:
    out = {"role": message.type, "content": getattr(message, "text", message.content)}
    if getattr(message, "tool_calls", None):
        out["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in message.tool_calls]
    if message.type == "tool":
        out["tool_name"] = getattr(message, "name", None)
    return out


def _is_answer(meta: dict) -> bool:
    """A streamed chunk from the main agent's model call, the one that talks to the person. Sub-agents
    (Deep Agents' `task`) and the summarization middleware call models too; their words are working,
    not answer."""
    return (meta.get("lc_agent_name") == harness.AGENT_NAME and meta.get("langgraph_node") == "model"
            and meta.get("lc_source") != SUMMARIZATION)


def _tool_messages(update: Any) -> list:
    """The ToolMessages in one node's update. Deep Agents' tools node can update with a dict or, when a
    tool returns a Command (write_todos does), a list of them."""
    updates = update if isinstance(update, list) else [update]
    return [m for u in updates if isinstance(u, dict) for m in u.get("messages", []) if m.type == "tool"]


def _steps_for_response(steps: list[dict]) -> list[dict]:
    """The steps without recorded prompts: they are most of the bytes and one GET /runs/{id} away."""
    return [{k: v for k, v in step.items() if k != "prompt"} for step in steps]


async def _persist(store: RunStore, run: dict) -> None:
    """Save a run record, never at the cost of the response."""
    try:
        await store.save(run)
    except Exception:
        log.exception("could not persist run %s", run.get("run_id"))


async def _touch(store: SessionStore, session_id: str, message: str | None = None) -> None:
    """Move a session to the top of its owner's list and title it from its first message."""
    try:
        seed = title_from(message, settings.session_title_chars) if message else None
        await store.touch(session_id, title_seed=seed)
    except Exception:
        log.exception("could not touch session %s", session_id)


def _limit_error(exc: RateLimited) -> HTTPException:
    return HTTPException(429, f"over the {exc.what} limit ({exc.limit}) — retry in {exc.retry_after}s",
                         headers={"Retry-After": str(exc.retry_after)})


def _in_flight() -> HTTPException:
    return HTTPException(409, "a turn with this Idempotency-Key is already in flight — retry shortly",
                         headers={"Retry-After": "1"})


_IDEMPOTENCY_HEADER = Header(default=None, alias="Idempotency-Key", max_length=200,
                             description="Names this attempt, so a retry after a lost response returns the "
                                         "first attempt's answer instead of taking a second turn.")


def _encode(cursor: dict) -> str:
    raw = json.dumps({"t": cursor["last_turn_at"].isoformat(), "s": cursor["session_id"]}).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode(cursor: str) -> dict:
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
        return {"last_turn_at": datetime.fromisoformat(data["t"]), "session_id": str(data["s"])}
    except Exception:
        raise HTTPException(422, "malformed cursor")


# ── routes ──────────────────────────────────────────────────────────────────


@app.get("/healthz")
async def healthz(request: Request) -> dict:
    turns: TurnGate = request.app.state.turns
    return {"ok": await turns.healthy(), "agent": settings.agent_id, "model": settings.model,
            "turn_lock": turns.backend, "limits": request.app.state.limits.backend}


@app.post("/sessions", status_code=201)
async def create_session(request: Request, user_id: str = Depends(caller)) -> dict:
    session_id = uuid4().hex   # unguessable, and the thread_id of its checkpoints
    await request.app.state.sessions.create(session_id, settings.agent_id, user_id)
    return {"session_id": session_id, "user_id": user_id}


@app.get("/sessions")
async def list_sessions(request: Request, user_id: str = Depends(caller),
                        limit: int = Query(default=50, ge=1, le=500), cursor: str | None = None) -> dict:
    sessions, next_cursor = await request.app.state.sessions.list(
        user_id=user_id, limit=limit, cursor=_decode(cursor) if cursor else None)
    return {"sessions": sessions, "next_cursor": _encode(next_cursor) if next_cursor else None}


@app.get("/sessions/{session_id}")
async def get_session(request: Request, session_id: str, record: dict = Depends(owned)) -> dict:
    snapshot = await request.app.state.graph.aget_state(_config(session_id))
    values = snapshot.values or {}
    return {"session_id": session_id, "user_id": record["user_id"], "title": record.get("title"),
            "messages": [_dump(m) for m in values.get("messages", [])]}


@app.patch("/sessions/{session_id}")
async def rename_session(request: Request, session_id: str, body: SessionPatch,
                         record: dict = Depends(owned)) -> dict:
    await request.app.state.sessions.set_title(session_id, body.title)
    return {"session_id": session_id, "title": body.title}


@app.delete("/sessions/{session_id}", status_code=204)
async def delete_session(request: Request, session_id: str, record: dict = Depends(owned)) -> None:
    await request.app.state.saver.adelete_thread(session_id)
    await request.app.state.runs.delete_session(session_id)
    await request.app.state.idempotency.delete_session(session_id)
    await request.app.state.sessions.delete(session_id)


@app.get("/sessions/{session_id}/runs")
async def session_runs(request: Request, session_id: str, record: dict = Depends(owned),
                       limit: int = Query(default=50, ge=1, le=1000)) -> dict:
    return {"session_id": session_id, "runs": await request.app.state.runs.for_session(session_id, limit)}


@app.get("/runs/{run_id}")
async def get_run(request: Request, run_id: str, user_id: str = Depends(caller)) -> dict:
    run = await request.app.state.runs.get(run_id)
    if run is None or run.get("user_id") != user_id:
        raise HTTPException(404, "unknown run")
    return run


@app.post("/sessions/{session_id}/turns")
async def take_turn(request: Request, session_id: str, body: TurnIn, record: dict = Depends(owned),
                    idempotency_key: str | None = _IDEMPOTENCY_HEADER) -> dict:
    """Take a turn, at most once per Idempotency-Key. The key is claimed before the rate limiter: replaying
    an answer already paid for is not a new turn."""
    if not idempotency_key:
        return await _take_turn(request, session_id, record["user_id"], body)
    idempotency_key = f"turn:{idempotency_key}"   # the stream route stores a different shape
    store: IdempotencyStore = request.app.state.idempotency
    if (claimed := await store.claim(session_id, idempotency_key)) is not None:
        if claimed["status"] == COMPLETE:
            return claimed["response"]
        raise _in_flight()
    try:
        response = await _take_turn(request, session_id, record["user_id"], body)
    except BaseException:
        await store.release(session_id, idempotency_key)   # a failure is when a retry is most warranted
        raise
    await store.complete(session_id, idempotency_key, response)
    return response


async def _take_turn(request: Request, session_id: str, user_id: str, body: TurnIn) -> dict:
    agent = request.app.state.agent
    store: RunStore = request.app.state.runs
    recorder = RunRecorder(record_prompts=settings.record_prompts)
    limits: Limits = request.app.state.limits
    limit_key = key_for(user_id, session_id)

    def record(**fields) -> dict:
        return recorder.build(session_id=session_id, agent=agent, user_id=user_id, message=body.message, **fields)

    try:
        await limits.check_and_count(limit_key)
    except RateLimited as exc:
        await _persist(store, record(status="rejected", error=str(exc)))
        raise _limit_error(exc)

    try:
        async with request.app.state.turns.hold(session_id):
            result = await request.app.state.graph.ainvoke(
                {"messages": [HumanMessage(content=body.message)]}, _config(session_id, recorder))
    except TurnBusy:
        await _persist(store, record(status="rejected", error="a turn was already in flight"))
        raise HTTPException(409, "a turn is already in flight for this session")
    except LockUnavailable:
        await _persist(store, record(status="error", error="turn lock backend unavailable"))
        raise HTTPException(503, "turn lock unavailable — please retry shortly")
    except Exception as exc:
        await _persist(store, record(status="error", error=repr(exc)[:2000]))
        raise

    messages = result["messages"]
    reply = next((m.text for m in reversed(messages) if isinstance(m, AIMessage)), "")
    run = record(status="ok", reply=reply)
    await _persist(store, run)
    await _touch(request.app.state.sessions, session_id, body.message)
    await limits.record_cost(limit_key, run["latency"]["cost"]["total_usd"])
    return {"session_id": session_id, "run_id": run["run_id"], "model": run["model"], "reply": reply,
            "latency": run["latency"], "cost": run["latency"]["cost"],
            "summarized_this_turn": run["summarized_this_turn"], "steps": _steps_for_response(run["steps"]),
            "message_count": len(messages)}


def _tool_calls_beginning(chunk: Any) -> list[tuple[str, str]]:
    """(call_id, tool_name) for every tool call this chunk introduces. A provider streams a tool call as
    one name-bearing chunk then nameless argument fragments, so this fires once per call, as early as
    the server knows which tool is coming."""
    calls = getattr(chunk, "tool_call_chunks", None) or getattr(chunk, "tool_calls", None) or []
    beginning = []
    for index, call in enumerate(calls):
        if name := call.get("name"):
            beginning.append((call.get("id") or f"index:{call.get('index', index)}", name))
    return beginning


def _replayed_stream(stored: dict) -> AsyncIterator[dict]:
    """A finished turn handed back down the wire it was lost from: the whole reply, then the same done."""

    async def events() -> AsyncIterator[dict]:
        if reply := (stored.get("reply") or ""):
            yield {"event": "delta", "data": json.dumps({"text": reply})}
        yield {"event": "done", "data": json.dumps({**(stored.get("done") or {}), "replayed": True})}

    return events()


# Tasks are only weakly referenced by the loop; these own a turn after its client has gone.
_DETACHED: set[asyncio.Task] = set()


@app.post("/sessions/{session_id}/turns/stream")
async def stream_turn(request: Request, session_id: str, body: TurnIn, record: dict = Depends(owned),
                      idempotency_key: str | None = _IDEMPOTENCY_HEADER):
    idempotency: IdempotencyStore = request.app.state.idempotency
    if idempotency_key:
        idempotency_key = f"stream:{idempotency_key}"   # the plain route stores a different shape
        # Before any of the response exists, so this can still be a real status code.
        claimed = await idempotency.claim(session_id, idempotency_key)
        if claimed is not None:
            if claimed["status"] == COMPLETE:
                return EventSourceResponse(_replayed_stream(claimed["response"] or {}))
            raise _in_flight()

    app_state = request.app.state
    agent, user_id = app_state.agent, record["user_id"]
    store: RunStore = app_state.runs
    recorder = RunRecorder(record_prompts=settings.record_prompts)
    limits: Limits = app_state.limits
    limit_key = key_for(user_id, session_id)
    reply_parts: list[str] = []
    persisted = False
    done_payload: dict | None = None   # set when the turn produced an answer

    async def save_once(**fields) -> dict:
        """One record per turn: cancellation can re-enter the generator's teardown."""
        nonlocal persisted
        run = recorder.build(session_id=session_id, agent=agent, user_id=user_id, message=body.message, **fields)
        if not persisted:
            persisted = True
            await _persist(store, run)
        return run

    async def events() -> AsyncIterator[dict]:
        nonlocal done_payload
        announced: set[str] = set()
        try:
            await limits.check_and_count(limit_key)
            async with app_state.turns.hold(session_id):
                async for mode, payload in app_state.graph.astream(
                        {"messages": [HumanMessage(content=body.message)]}, _config(session_id, recorder),
                        stream_mode=["messages", "updates"]):
                    if mode == "messages":
                        chunk, meta = payload
                        if not _is_answer(meta) or not isinstance(chunk, AIMessageChunk):
                            continue
                        for call_id, name in _tool_calls_beginning(chunk):
                            if call_id not in announced:
                                announced.add(call_id)
                                recorder.note_tool_announced()
                                yield {"event": "tool_start", "data": json.dumps({"id": call_id, "name": name})}
                        if text := chunk.text:
                            recorder.note_visible_token()
                            reply_parts.append(text)
                            yield {"event": "delta", "data": json.dumps({"text": text})}
                    else:
                        for node, update in (payload or {}).items():
                            if node == "tools":
                                for message in _tool_messages(update):
                                    yield {"event": "tool", "data": json.dumps(_dump(message), default=str)}

                run = await save_once(status="ok", reply="".join(reply_parts))
                await _touch(app_state.sessions, session_id, body.message)
                await limits.record_cost(limit_key, run["latency"]["cost"]["total_usd"])
                done_payload = {"ok": True, "run_id": run["run_id"], "model": run["model"],
                                "latency": run["latency"], "cost": run["latency"]["cost"],
                                "summarized_this_turn": run["summarized_this_turn"],
                                "steps": _steps_for_response(run["steps"])}
                yield {"event": "done", "data": json.dumps(done_payload, default=str)}
        except RateLimited as exc:
            await save_once(status="rejected", error=str(exc))
            yield {"event": "error", "data": json.dumps(
                {"error": str(exc), "limit": exc.what, "retry_after": exc.retry_after})}
        except LockUnavailable:
            await save_once(status="error", error="turn lock backend unavailable")
            yield {"event": "error", "data": json.dumps({"error": "turn lock unavailable — retry shortly"})}
        except TurnBusy:
            await save_once(status="rejected", error="a turn was already in flight")
            yield {"event": "error", "data": json.dumps({"error": "turn already in flight"})}
        except asyncio.CancelledError:
            # The process going down mid-turn (a client hanging up only cancels the relay below).
            with anyio.CancelScope(shield=True):
                await save_once(status="abandoned", reply="".join(reply_parts) or None,
                                error="the server stopped before the turn finished")
            raise
        except Exception as exc:
            # Headers are already sent, so the failure has to travel as an event.
            await save_once(status="error", reply="".join(reply_parts) or None, error=repr(exc)[:2000])
            yield {"event": "error", "data": json.dumps({"error": repr(exc)[:500]})}

    # The turn runs in its own task and the response only relays it, so a client that drops (phones do)
    # does not lose an answer already being paid for. A retry with the same Idempotency-Key gets it.
    queue: asyncio.Queue = asyncio.Queue()
    listening = True

    async def pump() -> None:
        try:
            async for event in events():
                if listening:
                    await queue.put(event)
        finally:
            if idempotency_key:
                if done_payload is not None:
                    await idempotency.complete(session_id, idempotency_key,
                                               {"reply": "".join(reply_parts), "done": done_payload})
                else:
                    await idempotency.release(session_id, idempotency_key)
            queue.put_nowait(None)

    task = asyncio.create_task(pump())
    _DETACHED.add(task)
    task.add_done_callback(_DETACHED.discard)

    async def relay() -> AsyncIterator[dict]:
        nonlocal listening
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            listening = False

    return EventSourceResponse(relay())


def _listen_socket(host: str, port: int):
    """An IPv6 host such as "::" gets a dual-stack socket. Python's server
    otherwise listens on IPv6 alone, and a platform health check that comes
    over IPv4 (Railway's does) never reaches the app."""
    import socket

    if ":" not in host:
        return None
    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    sock.bind((host, port))
    return sock


def main() -> None:
    import uvicorn

    sock = _listen_socket(settings.host, settings.port)
    if sock is None:
        uvicorn.run(app, host=settings.host, port=settings.port)
    else:
        uvicorn.Server(uvicorn.Config(app)).run(sockets=[sock])


if __name__ == "__main__":
    main()
