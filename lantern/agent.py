"""The model side: one Deep Agents graph that answers on top of the agent folder's files.

The agent folder gives the persona (AGENTS.md), the material (files/, mounted read only at /files/) and,
optionally, skills (skills/<topic>/SKILL.md, read only at /skills/, opened only when a task needs them).
Anything else the model writes is scratch in its own LangGraph state, so it lives in that session's
thread and no other session can see it. There is no shell.

The graph is built once and shared by every session. That is safe because all per-conversation state is
in the checkpointer, keyed by thread_id = session id.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from deepagents import FilesystemPermission, HarnessProfile, create_deep_agent, register_harness_profile
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from .config import PACKAGE, Settings
from .llm import chat_model

AGENT_NAME = "lantern"   # the graph's name; streamed chunks carry it as lc_agent_name
FILES_MOUNT = "/files/"
SKILLS_MOUNT = "/skills/"

# No shell. StateBackend and FilesystemBackend cannot run commands, so Deep Agents offers no `execute`
# tool today; these profiles keep it out for the two installed providers even if a later change picks a
# backend that can.
for _provider in ("anthropic", "openai"):
    register_harness_profile(_provider, HarnessProfile(excluded_tools=frozenset({"execute"})))


def checkpoint_serde() -> JsonPlusSerializer:
    """langgraph's safe built-ins only. Deep Agents keeps messages, todos and scratch files as plain data,
    so a checkpoint naming any other type is refused rather than imported."""
    return JsonPlusSerializer(allowed_msgpack_modules=[])


@dataclass(frozen=True)
class AgentProfile:
    """What a run record says about the agent: enough to tell two configurations apart."""

    id: str
    model: str
    system_prompt: str
    manifest: list[tuple[str, int, int]]   # (path, size, mtime) of every file and skill it reads


def _manifest(*roots: Path) -> list[tuple[str, int, int]]:
    rows = []
    for root in roots:
        if root.is_dir():
            for path in sorted(p for p in root.rglob("*") if p.is_file()):
                stat = path.stat()
                rows.append((str(path.relative_to(root.parent)), stat.st_size, int(stat.st_mtime)))
    return rows


def system_prompt(settings: Settings) -> str:
    """AGENTS.md, then the harness's own rules. The same text every turn, so the provider can cache it."""
    persona = (settings.agent_dir / "AGENTS.md").read_text().strip()
    rules = (PACKAGE / "prompts" / "harness.md").read_text().strip()
    return f"{persona}\n\n{rules}"


def profile(settings: Settings) -> AgentProfile:
    _check_folder(settings)
    return AgentProfile(id=settings.agent_id, model=settings.model, system_prompt=system_prompt(settings),
                        manifest=_manifest(settings.files_dir, settings.skills_dir))


def backend(settings: Settings) -> CompositeBackend:
    routes = {FILES_MOUNT: FilesystemBackend(root_dir=settings.files_dir, virtual_mode=True)}
    if settings.skills_dir.is_dir():
        routes[SKILLS_MOUNT] = FilesystemBackend(root_dir=settings.skills_dir, virtual_mode=True)
    return CompositeBackend(default=StateBackend(), routes=routes)


def build(settings: Settings, checkpointer, model=None):
    _check_folder(settings)
    has_skills = settings.skills_dir.is_dir()
    return create_deep_agent(
        model=model or chat_model(settings.model), tools=[], system_prompt=system_prompt(settings),
        backend=backend(settings), skills=[SKILLS_MOUNT] if has_skills else None,
        permissions=[FilesystemPermission(operations=["write"], paths=[FILES_MOUNT + "**", SKILLS_MOUNT + "**"],
                                          mode="deny")],
        checkpointer=checkpointer, name=AGENT_NAME)


def _check_folder(settings: Settings) -> None:
    """Fail at boot, not on someone's first question."""
    if not (settings.agent_dir / "AGENTS.md").is_file():
        raise FileNotFoundError(f"{settings.agent_dir / 'AGENTS.md'} is missing (AGENT_DIR)")
    if not settings.files_dir.is_dir():
        raise FileNotFoundError(f"{settings.files_dir} is missing: put the files to answer from there")
