"""Helpers for the HTTP suite: a fake chat model that answers from what it is sent, an SSE parser and
short request helpers. The fixtures that use them are in conftest.py."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

PERSONA = "You are the Lantern test agent. PERSONA-MARKER-7f3a."
HOURS = "We are open 9 to 5, Monday to Friday. HOURS-MARKER."
POLICY = "Refunds within 30 days. POLICY-MARKER."

# A human line `call <tool> <json args>` asks the fake model to call that tool.
_CALL = re.compile(r"^call (\w+) (\{.*\})$")


class FakeModel(BaseChatModel):
    """Decides each reply from the messages it is given, so concurrent sessions each get their own answer.

    - A human message whose lines read `call <tool> {json args}` -> those tool calls.
    - Once the tools have answered -> "done: " + every tool result, joined by " | ".
    - Anything else -> "echo: <message> (<n> human messages)", n counting the whole thread it saw.

    `calls` keeps the messages of every model call; `tool_names` the tools last bound; `delay` slows
    every call down (for the one-turn-at-a-time tests).
    """

    delay: float = 0.0
    calls: list = Field(default_factory=list)
    tool_names: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "lantern-test-fake"

    def bind_tools(self, tools, **kwargs):
        self.tool_names[:] = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self

    def _reply(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        results = [m for m in messages[last_human:] if isinstance(m, ToolMessage)]
        if results:
            return AIMessage(content="done: " + " | ".join(str(m.content) for m in results))
        text = messages[last_human].text
        lines = [_CALL.match(line.strip()) for line in text.splitlines() if line.strip()]
        if lines and all(lines):
            return AIMessage(content="", tool_calls=[
                {"name": m[1], "args": json.loads(m[2]), "id": f"call_{uuid4().hex[:12]}", "type": "tool_call"}
                for m in lines])
        humans = sum(isinstance(m, HumanMessage) for m in messages)
        return AIMessage(content=f"echo: {text} ({humans} human messages)")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        await asyncio.sleep(self.delay)
        return self._generate(messages)

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs) -> AsyncIterator[ChatGenerationChunk]:
        """Streamed like a provider: a tool call as one chunk, text word by word."""
        await asyncio.sleep(self.delay)
        reply = self._reply(messages)
        if reply.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                for i, c in enumerate(reply.tool_calls)]))
            return
        for word in re.findall(r"\S+\s*", reply.text):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=word))
            if run_manager:
                await run_manager.on_llm_new_token(word, chunk=chunk)
            yield chunk


def call(tool: str, **args: Any) -> str:
    """One line of a human message that makes the fake model call `tool`."""
    return f"call {tool} {json.dumps(args)}"


def sse_events(body: str) -> list[tuple[str, dict]]:
    """(event, data) for every event in an SSE body; keep-alive comments skipped."""
    events = []
    for block in re.split(r"\r?\n\r?\n", body):
        name, data = "message", []
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:"):].strip())
        if data:
            events.append((name, json.loads("\n".join(data))))
    return events


def as_user(user_id: str) -> dict:
    return {"X-User-Id": user_id}


async def new_session(http: httpx.AsyncClient, user_id: str) -> str:
    response = await http.post("/sessions", headers=as_user(user_id))
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


async def turn(http: httpx.AsyncClient, user_id: str, session_id: str, message: str,
               headers: dict | None = None) -> httpx.Response:
    return await http.post(f"/sessions/{session_id}/turns", json={"message": message},
                           headers={**as_user(user_id), **(headers or {})})


async def stream(http: httpx.AsyncClient, user_id: str, session_id: str, message: str) -> list[tuple[str, dict]]:
    response = await http.post(f"/sessions/{session_id}/turns/stream", json={"message": message},
                               headers=as_user(user_id))
    assert response.status_code == 200, response.text
    return sse_events(response.text)
