"""Antigravity PreToolUse policy for the account-backed CLI."""
import json
from pathlib import Path
import re
import sys


def decide(home, request):
    call = request["toolCall"]
    if call["name"].startswith("mcp_robot_"):
        config = json.loads((home / ".gemini/config/mcp_config.json").read_text())
        if call["name"].removeprefix("mcp_robot_") in config["mcpServers"]["robot"]["enabledTools"]:
            return "allow"
    if call["name"] == "read_file":
        brain = home / ".gemini/antigravity-cli/brain"
        path = Path(call["args"].get("Path", ""))
        opening = home.parent.parent / "obs"
        allowed = path.parent == opening and path.name in ("goal.png", "start.png")
        if path.is_relative_to(brain):
            pattern = re.escape(request["conversationId"]) + r"/\.system_generated/steps/\d+/media_\d+\.png"
            allowed = re.fullmatch(pattern, str(path.relative_to(brain)))
        if allowed and path.is_absolute() and path.is_file() and path.resolve() == path:
            with path.open("rb") as image:
                if image.read(8) == b"\x89PNG\r\n\x1a\n":
                    return "auto_approve"
    return "deny"


if __name__ == "__main__":
    home = Path.home()
    request = json.load(sys.stdin)
    decision = decide(home, request)
    call = request["toolCall"]
    event = dict(name=call["name"], decision=decision, model=request.get("modelName"),
                 step=request["stepIdx"], session=request["conversationId"])
    if call["name"] == "read_file":
        event["path"] = call["args"].get("Path")
    with (home.parent / "permissions.jsonl").open("a") as f:
        print(json.dumps(event), file=f)
    print(json.dumps(dict(decision=decision)))
