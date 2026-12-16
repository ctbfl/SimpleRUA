"""Configure a per-episode Codex CLI with only the selected robot tools."""
import json
import sys

from simple_rua import PACKAGE


def codex_command(out, spec, tools, initial, model=None, effort=None):
    args = ["-B", "-m", "simple_rua.tools.robot", str(out), *sorted(tools)]
    server = (
        f'mcp_servers.robot={{command={json.dumps(sys.executable)}, args={json.dumps(args)}, '
        f'cwd={json.dumps(str(out))}, env={{PYTHONPATH={json.dumps(str(PACKAGE.parent))}}}, '
        'required=true, startup_timeout_sec=90, tool_timeout_sec=90, default_tools_approval_mode="approve"}'
    )
    options = ["--model", model] if model else []
    if effort:
        options.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
    images = []
    rules = (
        "Control the robot with the provided tools. Physics continues while you think. "
        "Prefer one primitive at a time. Each motion returns a camera image and its measured state. "
        "Inspect both before deciding what to do next. Use observe only when you need a fresh observation. "
        "Image paths are relative to your work directory. Use run for Python analysis and view_image "
        "to inspect PNGs. Files in ../obs are read-only. Verify the result and report in English."
    )
    if "execute" in tools:
        rules += (" Use execute only for actions you can decide together. They run in order and return "
                  "one observation at the end or on a stall.")
    task = ["## Task Specification"]
    if spec.instruction:
        task.append(spec.instruction)
    if spec.goal is not None:
        task.append("Goal image (first attachment): ../obs/goal.png")
        images.extend(["--image", "../obs/goal.png"])
    images.extend(["--image", initial["image_path"]])
    prompt = [
        rules, "\n".join(task),
        "## Robot Specification\n" + json.dumps(spec.get_robot_spec(), ensure_ascii=False, allow_nan=False),
        "## Initial Observation\nCurrent camera image (last attachment)\n" + json.dumps(
            initial, ensure_ascii=False, allow_nan=False),
    ]
    return [
        "codex", "exec", *options, "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
        "--cd", str(out / "work"), "--sandbox", "read-only", "--disable", "shell_tool",
        "--disable", "shell_snapshot", "--disable", "goals",
        "--disable", "view_image", "--disable", "apps", "--disable", "plugins",
        "--disable", "multi_agent", "--disable", "image_generation",
        "-c", 'web_search="disabled"', "-c", 'approval_policy="never"', "-c", server,
        *images, "--output-last-message", str(out / "trace/result.txt"), "\n\n".join(prompt),
    ]
