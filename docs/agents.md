# Native agents

Use `simple-rua run --agent NAME` with a supported executable on `PATH`. The default `scripted` agent remains a trusted Python policy. The native CLIs are optional. Each uses a new process and session for one episode. The configured model must accept images and tool calls.

## Setup

- **Codex** uses the local Codex configuration and login. The CLI receives PNG attachments and a tool list restricted to the robot MCP server. Model and reasoning effort are optional.
- **Claude Code** uses the existing login in restricted mode. Setting `ANTHROPIC_API_KEY` selects API billing and bare mode. Each session has a fresh UUID. Its initial user message includes the task and PNGs in a single stream-JSON record. The process keeps the same session for subsequent tool results.
- **DeepSeek Harness** runs `dsh headless` with `DEEPSEEK_API_KEY`. A per-run profile enables the robot tools and disables unrelated tools. Some mount points reject directory sync with `EINVAL`. When a probe finds one along the private cache path, a Node preload handles that error only for those directories in the attachment plugin. File sync and integrity checks stay enabled.
- **Qwen Code** uses the OpenAI-compatible backend. Set `QWEN_BASE_URL` to the serving endpoint including its API prefix, such as `http://127.0.0.1:8000/v1`. Keep the token in `DASHSCOPE_API_KEY`. The endpoint appears in the launch record. Local vision models also need their matching image processor.
- **Antigravity CLI** uses `GEMINI_API_KEY` and a loopback relay by default. The relay limits the tool declarations and restores image parts that the CLI offloads to its private media cache. For a file-based login over SSH, sign in with `agy login`, then run with `AGY_USE_LOGIN=1` in a shell with `SSH_TTY` set. The login mode links the existing credential during the session and removes the link at cleanup. A permission hook allows native reads only for the two opening files that exist and that conversation's generated PNGs.
- **OpenCode v2** runs a private server per episode with an isolated configuration and data directory. Use a `provider/model` available without credentials. The adapter does not import your OpenCode login or provider keys. It attaches the opening PNGs with `--file`, disables automatic image resizing and grants only the current robot MCP tools. Use the robot's sandboxed `run` for Python. Check availability and limits separately before a live run.

The adapters were exercised with Codex 0.179.0, Claude Code 2.1.352, DeepSeek Harness 0.3.0-rc.3, Qwen Code 0.30.6, Antigravity CLI 1.6.0 and OpenCode 2.6.3. The OpenCode check used a local scripted model. Check image delivery and tool permissions after upgrading. Environment variables needed by the selected client are passed by name for detached runs. Never place keys in command arguments.

## Inputs and recording

SimpleRUA prepares the task, robot specifications and first measured state before launching the CLI. Relative paths point from the writable `work/` folder to read-only `obs/`. For a text-only task the current image is the only opening image. For an image goal the reference precedes the current view. All agents can use `view_image` and `observe`. A reference image also enables `observe_goal`. Time spent fetching images counts toward the task clock.

The sandboxed `run` tool applies to agent commands. The native CLI itself is a trusted local program. Review the CLI and provider settings before running it. Raw session records can contain prompts, images, tool output and account information. Use the replay for review and keep private traces local.

## Add an adapter

1. Implement [Harness](../src/simple_rua/agents/base.py) and add its class to [HARNESSES](../src/simple_rua/agents/__init__.py). Give it a unique CLI name. Declare any variables needed for detached sessions in `session_env`.
2. Implement `prepare(opening) -> Launch`. Use `opening.prompt()` for paths or `opening.prompt(attachments=True)` with `opening.images` for attachments. Use `self.robot(opening)` or `self.mcp_config(opening)` to bind only the advertised tools. Register temporary resources on `self.stack`.
3. Return the command, process environment, image delivery method and optional stdin path. The supervisor records the command and stdin path, starts the CLI in `work/` and saves raw JSONL. Keep credentials out of recorded inputs.
4. Implement `events(record)` to yield public message or agent error dictionaries. The environment owns motion and score events. Test with and without a goal, verify tool permissions, and check session cleanup. See [offline tests](../tests/test_agents.py).
