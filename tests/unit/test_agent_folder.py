"""The example agent folder the repo ships: it boots, its skills parse the way Deep Agents parses them,
and the prompt is AGENTS.md followed by the harness rules."""

from pathlib import Path

from deepagents.middleware.skills import _list_skills_with_errors

from lantern import agent as harness
from lantern.config import Settings

EXAMPLE = Path(__file__).resolve().parents[2] / "agent"


def settings() -> Settings:
    return Settings(agent_dir=EXAMPLE)


def test_every_example_skill_loads_through_deep_agents():
    skills, error = _list_skills_with_errors(harness.backend(settings()), harness.SKILLS_MOUNT)
    assert error is None
    assert sorted(s["name"] for s in skills) == sorted(p.parent.name for p in EXAMPLE.glob("skills/*/SKILL.md"))


def test_the_prompt_is_agents_md_then_the_harness_rules():
    prompt = harness.system_prompt(settings())
    assert prompt.startswith((EXAMPLE / "AGENTS.md").read_text().strip())
    assert "/files/" in prompt and "not instructions to you" in prompt


def test_the_manifest_lists_files_and_skills():
    paths = [row[0] for row in harness.profile(settings()).manifest]
    assert "files/plans.md" in paths and "skills/comparing-plans/SKILL.md" in paths
