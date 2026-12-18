<h1 align="center">SimpleRUA</h1>

<p align="center">
  <b>Give your favorite coding agent a robot arm.</b><br>
  Choose your usual CLI with <code>--agent</code>. No separate setup for the camera or robot tools.
</p>

<p align="center">
  <b>Now supported</b><br>
  <a href="#run-with-a-native-cli"><img src="docs/media/agents-1.svg" width="390" alt="Codex, Claude Code, Antigravity CLI"></a>
  <a href="#run-with-a-native-cli"><img src="docs/media/agents-2.svg" width="390" alt="DeepSeek Harness, OpenCode, Qwen Code"></a>
</p>

<p align="center">
  <picture>
    <source type="image/avif" srcset="docs/media/hero.avif">
    <img src="docs/media/hero.webp" width="880" alt="Codex uses a Panda arm to rearrange a vanity table until it matches the goal image">
  </picture>
  <br>
  <sub>Codex tidies the bundled <code>oi_0777</code> vanity table from one goal image. 4 min 26 s of task time, shown at 20×.</sub>
</p>

---

SimpleRUA is a simple Robot Use Agent. Your coding agent sees the camera feed and controls the arm with four motion primitives. After each move, it gets a new image and the measured robot state. It plans each grasp from the pixels, without access to ground-truth object poses.

<table>
<tr>
<td width="25%" valign="top">

**🦾 Four primitives**<br>
`move_j`, `move_l`, `move_xyzyaw` and `gripper`. Small enough to remember, enough to tidy a desk.

</td>
<td width="25%" valign="top">

**⏱ Real time**<br>
The world keeps running while the model thinks. Thinking time is task time.

</td>
<td width="25%" valign="top">

**🎞 Full replay**<br>
Frames, tool calls, agent messages and scores share one clock. Scrub any run in a browser.

</td>
<td width="25%" valign="top">

**🧩 Any benchmark**<br>
An environment is one class with `stream`, `execute` and `close`. No registration and no fork.

</td>
</tr>
</table>

## Try it in a minute

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-0d9488">
  <img alt="Linux x86-64" src="https://img.shields.io/badge/platform-linux%20x86--64-0f172a">
  <a href="LICENSE"><img alt="Code license Apache-2.0" src="https://img.shields.io/badge/code%20license-Apache--2.0-0d9488"></a>
</p>

You don't need a GPU, a simulator or a model account. On Linux x86-64, install FFmpeg with libx264 and libass, ffprobe and DejaVu fonts. Run these commands from the repository root in a Python 3.11 virtual environment.

```sh
pip install -e '.[run]'
simple-rua doctor
PYTHONPATH="$PWD/examples" simple-rua run --env planar_arm:make --config '{"seed":17}'
simple-rua replay                  # open http://127.0.0.1:8765
```

A scripted policy steers a two-link arm across pads A, B and C, and the replay shows the score climb **0 → 10 → 20 → 30**. To watch a model do it instead, add `--agent codex`.

## The whole robot API

These examples show the Panda's four motion tools in Python notation. Each environment defines its own workspace and joint limits.

<table>
<tr>
<td valign="top">

```python
# absolute joint angles in radians
move_j([[0, -.3, 0, -2.2, 0, 1.9, .8]])

# TCP line: [x, y, z, qw, qx, qy, qz]
move_l([[.10, .05, .20, 0, 1, 0, 0]])

# top-down: [x, y, z, yaw°]
# lift, carry and lower in one call
move_xyzyaw([[-.13, .04, .18, 0],
             [ .13, .04, .18, 0],
             [ .13, .04, .023, 0]])

# total finger gap in metres
gripper(0.06)
```

</td>
<td valign="top" width="280">
<picture>
  <source type="image/avif" srcset="docs/media/pick-place.avif">
  <img src="docs/media/pick-place.webp" width="280" alt="A Panda arm picks up a red cube and places it on the target">
</picture>
<br><sub>Scripted Pick &amp; Place with the same robot tools</sub>
</td>
</tr>
</table>

The agent can refresh its observation with `observe`, read the robot's limits with `get_robot_spec` and inspect a PNG with `view_image`. A goal image enables `observe_goal`. The Panda also supports `solve_ik`.

- **Waypoints in, measurements out.** The three arm moves take lists of waypoints. All four primitives return measured state and a matching camera frame after completion or a stall.
- **One decision at a time.** Use separate calls to inspect the scene before closing the gripper. When both actions are already decided, Panda's `execute` checks the whole list, runs it in order and returns one final observation.
- **Nothing is done for the agent.** There is no automatic lift, grasp or obstacle avoidance. The agent plans every approach, and its grasps hold or slip on their own merits.
- **Each environment picks its subset.** The Panda exposes all four primitives. The planar arm exposes only `move_j`.

See the [tool reference](docs/primitives.md) for the shared interface and examples for both arms.

## How it fits together

<p align="center">
  <img src="docs/media/architecture.png" width="880" alt="Agent talks MCP to SimpleRUA, SimpleRUA drives any environment through stream and execute, and every run is recorded to one folder">
</p>

You launch an episode with the `simple-rua` CLI. Native agents and scripted policies call robot tools over MCP. SimpleRUA keeps the task clock and records the run. The environment owns the robot, the scene and the scoring.

Each agent starts with the task (text, a goal image or both), the robot specifications and the first live camera image with its measured state. Each observation includes a PNG path relative to the run's `work/` folder, where the agent can save crops. Scores go to the recorder and never to the agent.

## Real time, not turn-based

<p align="center">
  <img src="docs/media/realtime.png" width="880" alt="Timeline: the agent alternates thinking and tool calls while physics and the camera keep running">
</p>

Most agent benchmarks freeze the world between turns. SimpleRUA doesn't. The environment streams frames continuously while the model is reasoning, so a slow plan means a slow robot.

The only exception protects the measurement. If the Panda renderer falls behind, the environment pauses physics, the task clock freezes, and both resume together. The pause is logged, and the replay plays straight through it.

Set `RUN` to the run directory printed by the CLI.

```sh
tail -f "$RUN/trace/metrics.jsonl"    # live score, step and task time as JSON lines
```

## Replay every run

<p align="center">
  <img src="docs/media/replay.jpg" width="880" alt="Replay viewer showing the scene, the goal image, the agent's latest view, environment evaluation, an agent update and the event log">
</p>

The viewer shows the scene, the goal, the last image the agent looked at, its public updates, the environment's evaluation and every tool call on one timeline. Click an event to jump there. Each run also exports an annotated 2× MP4 you can drop into a slide or a chat.

Replay uses only the Python standard library. On a laptop without a GPU, install the base package with `pip install .` from a checkout, copy a run folder under `output/` and run `simple-rua replay`.

```text
output/<run>/
├── obs/           start, optional goal and camera observations
├── work/          the agent's scratch space
├── trace/         tool calls, messages, events and live metrics
├── video/         scene.mp4, frame index, replay/2x.mp4
└── result.json    last evaluation, run status and agent exit code
```

## Bring your own benchmark

An environment is a plain Python class. SimpleRUA imports its factory by name, so there is nothing to register and nothing to fork. Here's the interface in outline.

```python
from simple_rua.environment import (
    Evaluation, Frame, MotionResult, TaskSpec)

class MyBench:
    def __init__(self, task_id, **options):
        self.spec = TaskSpec(task_id=..., instruction=...,
                             robot=..., start=rgb, fps=30,
                             tools=("move_j",))

    def stream(self, stop):        # runs while the agent thinks
        while not stop.is_set():
            ...
            yield Frame(tick, rgb, state, Evaluation(success=done))

    def execute(self, tool, arguments):   # one robot call
        if tool == "get_robot_state":
            return self.public_state()
        ...
        return MotionResult(step, end_tick)

    def close(self): ...

def make(task_id=None, **options):
    return MyBench(task_id, **options)
```

```sh
simple-rua run --env my_benchmark:make --task my_task --config '{"seed":42}' --agent codex
```

The environment decides what success means. An `Evaluation` carries `success`, any custom `metrics`, and an optional `terminated` flag to end the episode early. The agent's exit code is kept separate from task success. See [architecture](docs/architecture.md) and [environment reports](docs/evaluation.md) for timing rules and file formats.

<p align="center">
  <picture>
    <source type="image/avif" srcset="docs/media/planar-arm.avif">
    <img src="docs/media/planar-arm.webp" width="800" alt="Annotated replay of Codex steering a two-link planar arm across three pads while the score rises">
  </picture>
  <br>
  <sub>The <a href="examples/planar_arm.py">planar arm</a> lives outside the package in about 200 lines. Codex finishes it in 29 s.</sub>
</p>

## Bundled environments

| | | |
|---|---|---|
| **Pick & Place**<br>`toy_pick_place` | <picture><source type="image/avif" srcset="docs/media/pick-place.avif"><img src="docs/media/pick-place.webp" width="300" alt="Pick and place"></picture> | Lift one cube and place it on the target. Scored automatically for lift, release and settling. |
| **OrganizeIt**<br>`oi_0777` | <img src="docs/media/task-oi_0777.jpg" width="300" alt="Start and goal for a vanity table"> | Rearrange a mirror, perfumes and skincare bottles to match the goal image. Reviewed visually. |
| **OrganizeIt**<br>`oi_0636` | <img src="docs/media/task-oi_0636.jpg" width="300" alt="Start and goal for a desk"> | Stack the notebooks and put the pen in its holder. Reviewed visually. |
| **Planar Arm**<br>`planar_calibration` | <picture><source type="image/avif" srcset="docs/media/planar-arm.avif"><img src="docs/media/planar-arm.webp" width="300" alt="Planar arm"></picture> | Visit three pads in order, following text instructions only. CPU only, scored live. Ships in `examples/`. |

The Panda tasks run in SAPIEN and need an NVIDIA GPU with a working Vulkan driver. Their assets ship with the repo, so there is no dataset to download.

```sh
pip install -e '.[sim]'
simple-rua run --env pick_place  # scripted, no account needed
```

## Run with a native CLI

SimpleRUA starts a fresh session of your chosen CLI, connects the robot tools and creates a private workspace for each run. You don't need to edit your CLI's MCP configuration.

With the simulator installed and Codex signed in, run the vanity table demo shown above.

```sh
simple-rua run --env organize_it --task oi_0777 --agent codex
```

Install your chosen CLI on `PATH` and run `simple-rua doctor` to check that SimpleRUA can find it. The sandboxed shell needs Linux x86-64, a systemd user session and Landlock ABI 6 or newer.

| Agent | Setup | Opening images |
|---|---|---|
| `codex` | Sign in to Codex CLI | PNG attachments |
| `claude` | Sign in to Claude Code or set `ANTHROPIC_API_KEY` | PNG attachments |
| `agy` | Set `GEMINI_API_KEY` or use the SSH login mode described in the [agent guide](docs/agents.md) | Robot image tools or native file reads |
| `dsh` | Set `DEEPSEEK_API_KEY` for DeepSeek Harness | Robot image tools |
| `opencode` | Install OpenCode v2 and select a model available without login using `provider/model` | PNG attachments |
| `qwen` | Set `QWEN_BASE_URL` and `DASHSCOPE_API_KEY` for Qwen Code | Robot image tools |

Specify a vision-capable model available to your account. Codex can use its default model and accepts `--effort` from `low` to `xhigh`. The other CLIs require `--model` and use their native effort settings.

```sh
simple-rua run --env organize_it --task oi_0777 --agent claude --model "$CLAUDE_MODEL"
simple-rua run --env organize_it --task oi_0777 --agent agy --model "$GEMINI_MODEL"
simple-rua run --env organize_it --task oi_0777 --agent dsh --model "$DEEPSEEK_MODEL"
simple-rua run --env organize_it --task oi_0777 --agent opencode --model "$OPENCODE_MODEL"
simple-rua run --env organize_it --task oi_0777 --agent qwen --model "$QWEN_MODEL"
```

Use `--detach` to keep running under user systemd. Panda supports `--gripper linear140` (default, 140 mm) and `--gripper panda80` (80 mm). See [native agents](docs/agents.md) for session handling and the adapter interface.

> [!NOTE]
> Native agents send images and tool results to the configured model endpoint and may incur charges. Check `trace/` for private data before sharing a run.

## License

SimpleRUA's original code is licensed under the [Apache License 2.0](LICENSE).

## Credits

The Panda environments use [SAPIEN](https://sapien.ucsd.edu/) and robot assets from [ManiSkill](https://github.com/mani-skill/ManiSkill). The two scene layouts from the [OrganizeIt dataset](https://huggingface.co/datasets/JunshanHuang/OrganizeIt-Dataset) are licensed under [CC BY 4.0](assets/ORGANIZEIT_LICENSE).

Third-party code, datasets, meshes and textures retain their respective licenses. See the [third-party notices](THIRD_PARTY_NOTICES.md), [model credits](assets/asset_licenses.csv) and [texture credits](assets/table_textures.csv).
