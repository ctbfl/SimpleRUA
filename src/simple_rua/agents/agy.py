import json
import os
from pathlib import Path
import shlex

from .base import Harness, Launch, Opening


class Antigravity(Harness):
    name = "agy"
    session_env = ("AGY_USE_LOGIN", "SSH_TTY", "GEMINI_API_KEY")

    def prepare(self, opening: Opening) -> Launch:
        env = self.environment()
        test_url = self.test_url
        robot, tools = self.robot(opening), opening.tools
        prompt = opening.prompt()
        login = not test_url and os.getenv("AGY_USE_LOGIN") == "1"
        path = self.home / ".gemini/config/mcp_config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        robot.update(enabledTools=sorted(tools), tools={k: {"eager":True} for k in tools})
        path.write_text(json.dumps({"mcpServers":{"robot":robot}}))
        profile = path.parent / "agents/robot.md"
        profile.parent.mkdir(exist_ok=True)
        readers = "read_file" if login else ""
        profile.write_text(f"---\nname: robot\ndescription: Operate the robot\ntools: [{readers}]\n---\nUse only the provided tools.\n")
        permissions = dict(allow=[f"mcp(robot/{t})" for t in sorted(tools)],
                           deny=[f"{t}(*)" for t in ("command","read_file","write_file",
                                                   "read_url","execute_url","download_url")])
        settings = self.home / ".gemini/antigravity-cli/settings.json"
        settings.parent.mkdir(exist_ok=True)
        if login:
            permissions["deny"].remove("read_file(*)")
            settings.write_text(json.dumps(dict(permissions=permissions), indent=2))
            gate = shlex.quote(str(Path(__file__).with_name("agy_permissions.py")))
            cmd = f"""/usr/bin/python3 -ISB {gate} || echo '{{"decision":"deny"}}'"""
            hook = dict(matcher=".*", hooks=[dict(type="command", command=cmd, timeout=5)])
            (path.parent / "hooks.json").write_text(json.dumps(dict(robot=dict(PreToolUse=[hook]))))
            paths = [str((self.out / "work" / p).resolve(strict=True)) for p in opening.images]
            prompt += ("\nUse read_file directly for the opening images in the order above: "
                       + ", ".join(paths) + ". For later robot images use read_file on the returned media PNG path. "
                       "Only these files can be read.")
            if tools:
                # The CLI selects its file-based login on SSH. Never copy credentials into a run.
                env["SSH_TTY"] = os.environ["SSH_TTY"]
                cred = settings.parent / "antigravity-oauth-token-unified"
                src = Path.home() / ".gemini/antigravity-cli" / cred.name
                cred.symlink_to(src.resolve(strict=True))
                self.stack.callback(cred.unlink, missing_ok=True)
                (settings.parent / (cred.name + "-session")).touch(mode=0o600)
        else:
            settings.write_text(json.dumps(dict(modelProvider="gemini",permissions=permissions),indent=2))
        if tools and not login:
            from .gemini import relay
            env.update(self.stack.enter_context(relay(self.out, tools, test_url)))
        argv = ["agy", "--no-server", "--agent", "robot", "--model", self.model, "--disable-slash-commands",
                "--output-format", "stream-json", "-p", prompt]
        return Launch(argv, env, "read_file" if login else "robot_paths")

    @staticmethod
    def events(event):
        if event["event"] == "result":
            if event["result"]["status"] == "SUCCESS":
                yield dict(event="message", text=event["result"]["response"])
            else:
                yield dict(event="agent.error", info=event)
        elif event["event"] == "error":
            yield dict(event="agent.error", info=event)

    @staticmethod
    def shutdown_warning(first, info, code):
        sid = first.get("conversation_id")
        report = info.get("result", {})
        return (first.get("event") == "init" and sid and code == 1
                and info.get("event") == "result" and report.get("conversation_id") == sid
                and report.get("status") == "ERROR" and report.get("error") == "interrupted"
                and report.get("finished_reason") == "interrupted")
