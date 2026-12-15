"""Configure a per-episode Codex CLI with only the selected robot tools."""
import json
import sys

from simple_rua import PACKAGE


def codex_command(out, spec, tools, model=None, effort=None):
    args = ["-B", "-m", "simple_rua.tools.robot", str(out), *sorted(tools)]
    server = (
        f'mcp_servers.robot={{command={json.dumps(sys.executable)}, args={json.dumps(args)}, '
        f'cwd={json.dumps(str(out))}, env={{PYTHONPATH={json.dumps(str(PACKAGE.parent))}}}, '
        'required=true, startup_timeout_sec=90, tool_timeout_sec=90, default_tools_approval_mode="approve"}'
    )
    options = ["--model", model] if model else []
    if effort:
        options.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
    images = ["--image", str(out / "obs/start.png")]
    if spec.goal is not None:
        images.extend(["--image", str(out / "obs/goal.png")])
    prompt = [
        spec.instruction, spec.robot,
        "Use only the provided robot tools. get_robot_state reads the current robot state. "
        "Use ordered absolute waypoints in points=[[...], ...]. Each motion returns measurements "
        "under state, motion status, and a matching RGB frame at or after completion or a stall. Check the outcome "
        "before choosing the next action. Physics keeps running while you think. "
        "The run tool runs bash in your writable work directory. Use python3 for notes and "
        "image analysis. Observations are read-only in $OBS. Use view_image for PNGs in work "
        "or absolute paths under $OBS. Inspect the result with observe before finishing. "
        "Write public updates and your final report in English.",
    ]
    if "observe_goal" in tools:
        prompt.append("Use observe_goal to review the goal image.")
    return [
        "codex", "exec", *options, "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
        "--cd", str(out), "--sandbox", "read-only", "--disable", "shell_tool",
        "--disable", "shell_snapshot", "--disable", "goals",
        "--disable", "view_image", "--disable", "apps", "--disable", "plugins",
        "--disable", "multi_agent", "--disable", "image_generation",
        "-c", 'web_search="disabled"', "-c", 'approval_policy="never"', "-c", server,
        *images, "--output-last-message", str(out / "trace/result.txt"), "\n\n".join(prompt),
    ]
