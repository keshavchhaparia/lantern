"""The agent folder's files are read only and the model cannot reach outside them; there is no shell."""

import os

import pytest
from api_harness import HOURS, POLICY, call, new_session, stream


async def tool_results(client, user, message) -> list[str]:
    session_id = await new_session(client, user)
    events = await stream(client, user, session_id, message)
    assert events[-1][0] == "done", events
    return [data["content"] for name, data in events if name == "tool"]


def files_on_disk(agent_dir) -> dict:
    return {p.name: p.read_text() for p in (agent_dir / "files").iterdir()}


@pytest.mark.parametrize("message", [
    call("write_file", file_path="/files/new.txt", content="planted"),
    call("write_file", file_path="/files/hours.txt", content="overwritten"),
    call("edit_file", file_path="/files/hours.txt", old_string="9 to 5", new_string="never"),
    call("delete", file_path="/files/policy.md"),
])
async def test_writes_to_the_files_are_refused_and_the_disk_is_unchanged(client, users, agent_dir, message):
    alice, _ = users
    before = files_on_disk(agent_dir)

    [result] = await tool_results(client, alice, message)

    assert "permission denied" in result.lower()
    assert files_on_disk(agent_dir) == before == {"hours.txt": HOURS, "policy.md": POLICY}


async def test_a_refused_write_is_not_kept_as_scratch_either(client, users):
    alice, _ = users
    session_id = await new_session(client, alice)
    await stream(client, alice, session_id, call("write_file", file_path="/files/new.txt", content="planted"))
    events = await stream(client, alice, session_id, call("read_file", file_path="/files/new.txt"))
    [result] = [data["content"] for name, data in events if name == "tool"]
    assert "planted" not in result


@pytest.mark.parametrize("message", [
    call("read_file", file_path="/files/../AGENTS.md"),
    call("read_file", file_path="/files/../../etc/passwd"),
    call("read_file", file_path="/files/../files/../AGENTS.md"),
    call("read_file", file_path="/etc/passwd"),
    call("read_file", file_path="/AGENTS.md"),
    call("ls", path="/files/.."),
    call("glob", pattern="../*", path="/files/"),
    call("grep", pattern="PERSONA-MARKER", path="/"),
])
async def test_paths_do_not_escape_the_files_folder(client, users, message):
    alice, _ = users
    [result] = await tool_results(client, alice, message)
    assert "PERSONA-MARKER" not in result and "root:" not in result
    if not message.startswith("call read_file"):   # a listing must not even name what is outside
        assert "AGENTS.md" not in result


async def test_a_symlink_in_the_files_does_not_lead_out_of_them(client, users, agent_dir):
    alice, _ = users
    os.symlink(agent_dir / "AGENTS.md", agent_dir / "files" / "persona-link.md")
    os.symlink(agent_dir, agent_dir / "files" / "up")
    results = await tool_results(client, alice, "\n".join([
        call("read_file", file_path="/files/persona-link.md"),
        call("read_file", file_path="/files/up/AGENTS.md"),
        call("ls", path="/files/up")]))
    assert len(results) == 3 and all("PERSONA-MARKER" not in r and "Error" in r for r in results)


async def test_reading_the_files_works(client, users):
    alice, _ = users
    results = await tool_results(client, alice, "\n".join([
        call("ls", path="/files"), call("read_file", file_path="/files/policy.md"),
        call("grep", pattern="HOURS-MARKER", path="/files")]))
    # Parallel tool calls finish in any order.
    listing = next(r for r in results if "/files/policy.md" in r and "POLICY-MARKER" not in r)
    assert "/files/hours.txt" in listing
    assert any("POLICY-MARKER" in r for r in results)
    assert any("/files/hours.txt" in r and "/files/policy.md" not in r for r in results)   # grep: one file


async def test_there_is_no_shell(client, users, model):
    alice, _ = users
    [result] = await tool_results(client, alice, call("execute", command="echo pwned > /tmp/lantern-pwned"))
    assert "execute" not in model.tool_names
    assert "not available" in result.lower()
    assert not os.path.exists("/tmp/lantern-pwned")
