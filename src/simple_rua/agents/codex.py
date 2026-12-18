"""Configure a per-episode Codex CLI with only the selected robot tools."""
import json
import os
import sys

from simple_rua import PACKAGE
from .base import Harness, Launch, Opening


def codex_command(out, spec, tools, initial, model=None, effort=None):
    opening = Opening(spec.instruction, spec.get_robot_spec(), tuple(sorted(tools)), initial,
                      "../obs/goal.png" if spec.goal is not None else None)
    return codex_argv(out, opening, model, effort)


def codex_argv(out, opening, model=None, effort=None):
    args = ["-B", "-m", "simple_rua.tools.robot", str(out), *opening.tools]
    server = (
        f'mcp_servers.robot={{command={json.dumps(sys.executable)}, args={json.dumps(args)}, '
        f'cwd={json.dumps(str(out))}, env={{PYTHONPATH={json.dumps(str(PACKAGE.parent))}}}, '
        'required=true, startup_timeout_sec=90, tool_timeout_sec=90, default_tools_approval_mode="approve"}'
    )
    options = ["--model", model] if model else []
    if effort:
        options.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
    images = [arg for path in opening.images for arg in ("--image", path)]
    return [
        "codex", "exec", *options, "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
        "--cd", str(out / "work"), "--sandbox", "read-only", "--disable", "shell_tool",
        "--disable", "shell_snapshot", "--disable", "goals",
        "--disable", "view_image", "--disable", "apps", "--disable", "plugins",
        "--disable", "multi_agent", "--disable", "image_generation",
        "-c", 'web_search="disabled"', "-c", 'approval_policy="never"', "-c", server,
        *images, "--output-last-message", str(out / "trace/result.txt"), opening.prompt(attachments=True),
    ]


def events(event):
    item = event.get("item", {})
    if event["type"] == "message":
        yield dict(event="message", text=event["text"])
    elif event["type"] == "item.completed" and item.get("type") == "agent_message":
        yield dict(event="message", text=item["text"], phase=item.get("phase"))
    elif event["type"] in {"error", "turn.failed"}:
        yield dict(event="agent.error", info=event)


class Codex(Harness):
    name = "codex"
    model_required = False
    efforts = ("low", "medium", "high", "xhigh")
    session_env = ("CODEX_HOME",)
    trace_name = "codex.jsonl"
    events = staticmethod(events)

    def environment(self):
        pythonpath = os.pathsep.join(filter(None, [str(PACKAGE.parent), os.environ.get("PYTHONPATH")]))
        return dict(os.environ, PATH=self.cli_path, TMPDIR=str(self.out), PYTHONPATH=pythonpath)

    def prepare(self, opening: Opening) -> Launch:
        if self.test_url:
            raise ValueError("Codex does not use the local provider fixture")
        return Launch(codex_argv(self.out, opening, self.model, self.effort), self.environment(), "attachments")
