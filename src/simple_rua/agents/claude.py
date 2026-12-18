import base64
import json
import os
from pathlib import Path
from uuid import uuid4

from .base import Harness, Launch, Opening, stream_json_events


class Claude(Harness):
    name = "claude"
    efforts = ("low", "medium", "high", "xhigh", "max")
    session_env = ("CLAUDE_CONFIG_DIR", "ANTHROPIC_API_KEY")
    events = staticmethod(stream_json_events)

    def prepare(self, opening: Opening) -> Launch:
        env = self.environment()
        test_url = self.test_url
        env.update(CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", DISABLE_AUTOUPDATER="1",
                   ENABLE_TOOL_SEARCH="false")
        # --bare ignores the Claude Code subscription login. Keep the workspace
        # isolated and point only the real CLI at its existing account directory.
        mode = "--restricted"
        if test_url:
            env.update(ANTHROPIC_BASE_URL=test_url, ANTHROPIC_API_KEY="local-fixture")
        elif os.environ.get("ANTHROPIC_API_KEY"):
            mode = "--bare"
            env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
        else:
            env["CLAUDE_CONFIG_DIR"] = os.environ.get("CLAUDE_CONFIG_DIR", str(Path.home()/".claude"))
        session = str(uuid4())
        argv = ["claude", mode, "-p", "--session-id", session, "--verbose", "--model", self.model, "--output-format", "stream-json",
                "--disable-slash-commands", "--no-session-persistence", "--strict-mcp-config",
                "--settings", '{"disableAllHooks":true,"autoMemoryEnabled":false,"claudeMdExcludes":["**/CLAUDE.md","**/CLAUDE.local.md","**/.claude/rules/**"]}',
                "--setting-sources", "", "--tools", "", "--mcp-config", self.mcp_config(opening),
                "--allowedTools", "mcp__robot", "--permission-mode", "dontAsk", "--input-format", "stream-json"]
        if self.effort:
            argv.extend(["--effort", self.effort])
        content = [dict(type="text", text=opening.prompt(attachments=True))]
        for path in opening.images:
            png = (self.out / "work" / path).read_bytes()
            content.append(dict(type="image", source=dict(type="base64", media_type="image/png",
                                                          data=base64.b64encode(png).decode("ascii"))))
        message = dict(type="user", message=dict(role="user", content=content),
                       session_id=session, parent_tool_use_id=None)
        stdin = self.out / "trace/input.jsonl"
        stdin.write_text(json.dumps(message) + "\n")
        return Launch(argv, env, "attachments", stdin)
