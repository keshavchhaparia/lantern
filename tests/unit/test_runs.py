"""Run records: what the recorder captures from callbacks, and the store's queries.

The recorder is driven by calling its callbacks directly, the same calls langchain would make, so each
test pins one field without a graph in the way.
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from lantern.agent import AgentProfile
from lantern.config import settings
from lantern.runs import RunRecorder, RunStore, config_fingerprint, prompt_fingerprint

AGENT = AgentProfile(
    id="lantern",
    model="openai:gpt-4o-mini",
    system_prompt="You answer from files.",
    manifest=[("files/a.md", 10, 1700000000)],
)


def result(message: AIMessage) -> LLMResult:
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def usage(input_tokens: int, output_tokens: int, **details) -> dict:
    out = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if details:
        out["input_token_details"] = details
    return out


async def llm_step(
    recorder: RunRecorder,
    messages: list,
    reply: AIMessage,
    *,
    node: str = "model",
    source: str | None = None,
    model: str = "gpt-4o-mini",
    tools: list | None = None,
):
    """One model call, start to end, as langchain reports it."""
    run_id = uuid4()
    await recorder.on_chat_model_start(
        {},
        [messages],
        run_id=run_id,
        metadata={"langgraph_node": node, "ls_model_name": model, "lc_source": source},
        invocation_params={"tools": tools} if tools is not None else {},
    )
    await recorder.on_llm_end(result(reply), run_id=run_id)


async def tool_step(recorder: RunRecorder, name: str, args: str, output: str):
    run_id = uuid4()
    await recorder.on_tool_start({"name": name}, args, run_id=run_id, metadata={"langgraph_node": "tools"})
    await recorder.on_tool_end(output, run_id=run_id)


def build(recorder: RunRecorder, **overrides) -> dict:
    fields = dict(session_id="s1", agent=AGENT, message="hi", status="ok", reply="hello")
    return recorder.build(**{**fields, **overrides})


# ── what the recorder captures ───────────────────────────────────────────────


async def test_a_tool_using_turn_records_each_step_in_order():
    recorder = RunRecorder()
    call = {"name": "read_file", "args": {"path": "/files/a.md"}, "id": "call_1"}
    await llm_step(recorder, [HumanMessage("read a")], AIMessage("", tool_calls=[call]))
    await tool_step(recorder, "read_file", "/files/a.md", "contents")
    await llm_step(recorder, [HumanMessage("read a")], AIMessage("it says contents"))

    run = build(recorder)
    assert [s["type"] for s in run["steps"]] == ["llm", "tool", "llm"]
    assert run["steps"][0]["tool_calls"] == [
        {"id": "call_1", "name": "read_file", "args": {"path": "/files/a.md"}}
    ]
    assert run["steps"][1]["name"] == "read_file"
    assert run["steps"][1]["output"] == "contents"
    assert run["steps"][2]["output"] == "it says contents"
    assert run["latency"]["model_calls"] == 2
    assert run["latency"]["tool_calls"] == 1
    assert all("_t" not in s for s in run["steps"])


async def test_tools_offered_come_from_the_first_model_call():
    """Same messages + a different tool set is a different request, so a
    replay needs the tools as the provider saw them."""
    first = [{"type": "function", "function": {"name": "ls"}}]
    later = [{"type": "function", "function": {"name": "something_else"}}]
    recorder = RunRecorder()
    await llm_step(recorder, [HumanMessage("hi")], AIMessage("a"), tools=first)
    await llm_step(recorder, [HumanMessage("hi")], AIMessage("b"), tools=later)

    assert build(recorder)["tools_offered"] == first


async def test_tools_offered_is_none_when_no_model_was_called():
    assert build(RunRecorder(), status="rejected", reply=None)["tools_offered"] is None


async def test_summarized_this_turn_is_true_only_when_the_summarizer_called_a_model():
    """Deep Agents summarizes inside the `model` node and marks the call with
    lc_source='summarization', so the source, not the node, tells them apart."""
    plain = RunRecorder()
    await llm_step(plain, [HumanMessage("hi")], AIMessage("a"), node="model")
    assert build(plain)["summarized_this_turn"] is False

    compacted = RunRecorder()
    await llm_step(compacted, [HumanMessage("hi")], AIMessage("a"), node="model")
    await llm_step(
        compacted, [HumanMessage("hi")], AIMessage("summary"),
        node="model", source="summarization",
    )
    assert build(compacted)["summarized_this_turn"] is True


async def test_the_exact_prompt_is_recorded_in_replayable_form():
    """A recorded prompt must be a valid request: the assistant turn keeps its
    tool_calls and the tool result keeps the id that pairs it."""
    prompt = [
        SystemMessage("You answer from files."),
        HumanMessage("read a"),
        AIMessage("", tool_calls=[{"name": "read_file", "args": {}, "id": "call_1"}]),
        ToolMessage("contents", tool_call_id="call_1", name="read_file"),
    ]
    recorder = RunRecorder()
    await llm_step(recorder, prompt, AIMessage("done"))

    recorded = build(recorder)["steps"][0]["prompt"]
    assert [m["role"] for m in recorded] == ["system", "human", "ai", "tool"]
    assert recorded[2]["tool_calls"][0]["id"] == "call_1"
    assert recorded[3]["tool_call_id"] == "call_1"
    assert recorded[3]["name"] == "read_file"


async def test_prompt_recording_can_be_switched_off():
    recorder = RunRecorder(record_prompts=False)
    await llm_step(recorder, [HumanMessage("hi")], AIMessage("a"))
    assert "prompt" not in build(recorder)["steps"][0]


async def test_cost_is_priced_from_the_model_on_the_step():
    recorder = RunRecorder()
    reply = AIMessage("a", usage_metadata=usage(1_000_000, 0))
    await llm_step(recorder, [HumanMessage("hi")], reply, model="gpt-4o-mini")

    cost = build(recorder)["latency"]["cost"]
    assert cost["total_usd"] == 0.15
    assert cost["unpriced"] == 0


async def test_cached_input_is_counted_as_a_slice_of_input_not_on_top():
    recorder = RunRecorder()
    reply = AIMessage("a", usage_metadata=usage(1_000_000, 0, cache_read=500_000))
    await llm_step(recorder, [HumanMessage("hi")], reply, model="claude-opus-5")

    latency = build(recorder)["latency"]
    assert latency["usage"]["cache_read_tokens"] == 500_000
    assert latency["usage"]["input_tokens"] == 1_000_000
    assert latency["cost"]["total_usd"] == 2.75  # 500k at $5 + 500k at $0.50


async def test_a_turn_with_no_cache_reports_zeroes_rather_than_missing_keys():
    recorder = RunRecorder()
    await llm_step(recorder, [HumanMessage("hi")], AIMessage("a", usage_metadata=usage(10, 5)))
    latency = build(recorder)["latency"]
    assert latency["usage"]["cache_read_tokens"] == 0
    assert latency["cost"]["cache_read_usd"] == 0.0


async def test_summarization_cost_is_split_out():
    """Answering vs compacting, so the summary's cost isn't buried in the total."""
    recorder = RunRecorder()
    reply = AIMessage("a", usage_metadata=usage(1_000_000, 0))
    await llm_step(recorder, [HumanMessage("hi")], reply, node="model")
    await llm_step(recorder, [HumanMessage("hi")], reply, node="model", source="summarization")

    latency = build(recorder)["latency"]
    assert latency["cost_by_node"] == {"model": 0.3}
    assert latency["summarization_usd"] == 0.15


async def test_a_failed_model_call_is_recorded_with_its_error():
    recorder = RunRecorder()
    run_id = uuid4()
    await recorder.on_chat_model_start({}, [[HumanMessage("hi")]], run_id=run_id)
    await recorder.on_llm_error(RuntimeError("provider is having a day"), run_id=run_id)

    step = build(recorder)["steps"][0]
    assert step["type"] == "llm"
    assert "provider is having a day" in step["error"]


async def test_first_output_is_whichever_came_first():
    recorder = RunRecorder()
    recorder.first_tool_announced_ms = 120.0
    recorder.first_visible_token_ms = 900.0
    assert recorder.summary()["first_output_ms"] == 120.0
    assert RunRecorder().summary()["first_output_ms"] is None


async def test_the_record_carries_what_an_eval_needs():
    recorder = RunRecorder()
    await llm_step(recorder, [HumanMessage("hi")], AIMessage("hello"))
    run = build(recorder, user_id="alice")

    assert run["agent_id"] == "lantern"
    assert run["model"] == "openai:gpt-4o-mini"
    assert run["user_id"] == "alice"
    assert run["prompt_fingerprint"] == prompt_fingerprint(AGENT.system_prompt)
    assert run["config_fingerprint"] == config_fingerprint(AGENT)
    # `temperature: null` is the meaningful value: it records that the
    # parameter was not sent, which a replay needs to reproduce.
    assert run["model_params"] == {
        "temperature": settings.temperature,
        "max_output_tokens": settings.max_output_tokens,
        "recursion_limit": settings.recursion_limit,
    }
    assert "summary" not in run


async def test_runs_carry_a_monotonic_sequence():
    seqs = [build(RunRecorder())["seq"] for _ in range(3)]
    assert seqs == sorted(seqs) and len(set(seqs)) == 3


def test_busy_ms_merges_overlapping_intervals():
    # two 100ms steps overlapping by 50ms -> 150ms of wall-clock, not 200
    steps = [
        {"started_ms": 0.0, "duration_ms": 100.0},
        {"started_ms": 50.0, "duration_ms": 100.0},
    ]
    assert RunRecorder._busy_ms(steps) == 150.0
    # disjoint stays additive
    assert RunRecorder._busy_ms(
        [{"started_ms": 0.0, "duration_ms": 10.0}, {"started_ms": 90.0, "duration_ms": 10.0}]
    ) == 20.0
    # fully contained
    assert RunRecorder._busy_ms(
        [{"started_ms": 0.0, "duration_ms": 100.0}, {"started_ms": 10.0, "duration_ms": 5.0}]
    ) == 100.0
    assert RunRecorder._busy_ms([]) == 0.0


# ── fingerprints ─────────────────────────────────────────────────────────────


def test_config_fingerprint_moves_when_the_model_or_files_change():
    """prompt_fingerprint only tracks the prompt, so a config swap was invisible."""
    from dataclasses import replace

    other_model = replace(AGENT, model="openai:gpt-4.1")
    edited_file = replace(AGENT, manifest=[("files/a.md", 11, 1700000500)])

    prints = {prompt_fingerprint(a.system_prompt) for a in (AGENT, other_model, edited_file)}
    assert len(prints) == 1

    configs = {config_fingerprint(a) for a in (AGENT, other_model, edited_file)}
    assert len(configs) == 3, "a model or file change must change the fingerprint"


def test_config_fingerprint_is_stable_for_an_unchanged_agent():
    from dataclasses import replace

    assert config_fingerprint(AGENT) == config_fingerprint(replace(AGENT))


# ── the store ────────────────────────────────────────────────────────────────


@pytest.fixture
async def store(mongo, db_name):
    store = RunStore(mongo, db_name, "runs")
    store.collection.drop()
    await store.ensure_indexes()
    return store


async def save_run(store: RunStore, **overrides) -> dict:
    run = build(RunRecorder(), **overrides)
    await store.save(run)
    return run


async def test_runs_are_kept_per_session_oldest_first(store):
    for text in ("one", "two", "three"):
        await save_run(store, session_id="s1", message=text)
    await save_run(store, session_id="s2", message="elsewhere")

    runs = await store.for_session("s1")
    assert [r["message"] for r in runs] == ["one", "two", "three"]
    assert all("_id" not in r for r in runs)


async def test_a_run_can_be_fetched_by_id(store):
    run = await save_run(store)
    assert (await store.get(run["run_id"]))["run_id"] == run["run_id"]
    assert await store.get("nope") is None


async def test_runs_can_be_queried_by_user(store):
    await save_run(store, user_id="alice")
    await save_run(store, user_id=None)

    alice, _ = await store.query(user_id="alice")
    assert {r["user_id"] for r in alice} == {"alice"}
    # "anonymous" is an ordinary user id, not a filter for runs without one.
    nobody, _ = await store.query(user_id="anonymous")
    assert nobody == []


async def test_query_is_newest_first_and_limited(store):
    for i in range(3):
        await save_run(store, message=f"message {i}")

    runs, _ = await store.query(limit=2)
    assert [r["message"] for r in runs] == ["message 2", "message 1"]


async def test_cursor_pagination_walks_every_run_exactly_once(store):
    """Offset paging repeats or skips when rows are written mid-walk."""
    saved = [await save_run(store) for _ in range(7)]
    # Same millisecond for several of them is the case `seq` exists for.
    now = datetime.now(timezone.utc)
    store.collection.update_many({}, {"$set": {"started_at": now}})

    seen, cursor = [], None
    for _ in range(20):
        page, cursor = await store.query(limit=2, cursor=cursor)
        seen += [r["run_id"] for r in page]
        if cursor is None:
            break

    assert len(seen) == len(set(seen)), "a run was returned on two pages"
    assert set(seen) == {r["run_id"] for r in saved}


async def test_cursor_is_null_on_the_last_page(store):
    await save_run(store)
    _, cursor = await store.query(limit=100)
    assert cursor is None


async def test_deleting_a_session_removes_its_runs(store):
    await save_run(store, session_id="gone")
    await save_run(store, session_id="gone")
    await save_run(store, session_id="kept")

    assert await store.delete_session("gone") == 2
    assert await store.for_session("gone") == []
    assert len(await store.for_session("kept")) == 1


async def test_the_ttl_index_is_built_only_when_asked_for(mongo, db_name):
    store = RunStore(mongo, db_name, "runs_ttl", ttl_seconds=3600)
    store.collection.drop()
    await store.ensure_indexes()
    ttl = [i for i in store.collection.list_indexes() if "expireAfterSeconds" in i]
    assert [i["expireAfterSeconds"] for i in ttl] == [3600]
