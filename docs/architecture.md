# SimpleRUA architecture

SimpleRUA runs a robot agent, records a continuous camera stream and makes the episode inspectable offline. An environment owns its task, robot, simulator, scoring rules and termination conditions. Image goals are optional.

```text
           Native CLI or trusted scripted policy
                           │ MCP stdio
                   robot tool adapter
                           │ per-run control socket
            ┌──────────────┴───────────────────┐
            │         SimpleRUA runner         │
            │   agent, tools, clock, recorder  ├──► run folder ──► replay
            └───────┬───────────────────▲──────┘
                    │ execute           │ stream
                    │                   │ RGB, state, events, evaluation
            ┌───────▼───────────────────┴──────┐
            │        One environment           │
            │  simulation, motion, task rules  │
            └──────────────────────────────────┘
```

## Where code belongs

| Location | Responsibility |
| --- | --- |
| [environment.py](../src/simple_rua/environment.py) | The public Python protocol and records passed across it |
| [runner.py](../src/simple_rua/runner.py) | Start the environment stream before the agent, run one episode, drain workers and finalize the recording |
| [tools](../src/simple_rua/tools/) | MCP schemas, local control bridge, latest public observation and sandboxed tools |
| [agents](../src/simple_rua/agents/) | Launch a [native CLI](agents.md) or a trusted MCP baseline and collect public messages |
| [recording](../src/simple_rua/recording/) | Clock mapping, RGB encoding, frame index and environment reports |
| [replay](../src/simple_rua/replay/) | Check timestamps, assemble the timeline, serve the web viewer and export an annotated MP4 |
| [pick_place](../src/simple_rua_envs/pick_place/) | Cube scene, goal, fixed demo policy and lift, release and settling rules |
| [organize_it.py](../src/simple_rua_envs/organize_it.py) | OrganizeIt layouts, asset loading, reference rendering and visual-review verdict |
| [panda](../src/simple_rua_envs/panda/) | The shared SAPIEN robot, grippers, motion planner, physics process and renderer |
| [planar_arm.py](../examples/planar_arm.py) | External two-link CPU example with a text task, one motion tool and its own scoring rules |

The two bundled environments share a Panda implementation. The external example lives outside both installable Python packages. The wheel includes the bundled resources. Only a selected environment imports its simulator.

## Connect an environment

On Linux with Python 3.11 and FFmpeg installed, use the CPU example from a checkout.

```sh
python -m pip install -e '.[run]'
PYTHONPATH="$PWD/examples" simple-rua run --env planar_arm:make --config '{"seed":17}'
simple-rua replay
```

The default scripted agent reads the camera through MCP, locates three pads and computes its own joint targets. To try Codex, configure its CLI and the Linux sandbox first. Model calls can incur charges.

```sh
PYTHONPATH="$PWD/examples" simple-rua run --env planar_arm:make --agent codex --effort medium
```

For a third-party package, install it in the runner's interpreter. Its factory takes a positional task ID or `None` and keyword options from `--config`. The `module:factory` form works without registering anything in SimpleRUA. Environment code and scripted policies run as trusted local Python. Only load packages you trust.

```sh
simple-rua run --env my_benchmark:make --task my_task --config '{"seed":42}' --agent codex
```

The Python API accepts a fresh environment object directly. The main guard also permits backends that spawn worker processes.

```python
from simple_rua.runner import run_episode
from my_benchmark import make

if __name__ == "__main__":
    folder = run_episode(make("my_task", seed=42), agent="codex", effort="medium")
    print(folder / "result.json")
```

Use `.[sim]` for the bundled environments. Existing positional task names still work.

```sh
simple-rua run --env pick_place
simple-rua render --env organize_it --task oi_0636
simple-rua run --env organize_it --task oi_0777 --agent codex --detach
```

## Environment contract

1. **Construct** a fresh environment with a `TaskSpec` in `env.spec`. Supply the task ID, robot conventions, starting RGB image, integer camera rate and supported robot tools. Provide an instruction, a goal image or both. Use `instruction=None` for an image-only task. Omit the goal to remove `observe_goal` and the goal panel. The `robot` field accepts a description or a public dictionary of specifications and limits. Keep recording metadata separate. Resources must be releasable even if only `render` runs.
2. **Stream** frames and events from `stream(stop)`. The runner consumes this iterator continuously on the main thread. Advance physics independently of calls. Yield fresh RGB on the first frame and at motion boundaries. The agent starts once the first sample is available. Stop when the supplied event is set, draining any pending pause or motion records.
3. **Execute** one command at a time in `execute(tool, arguments)` on a separate thread. Reject invalid requests before moving. Return a public dictionary for scripted `get_robot_state` or `solve_ik` and a `MotionResult` for a motion. To support ordered lists, implement `validate_actions(actions)`. Check the entire list without moving and raise `ValueError` on invalid input. The bridge then calls the same single-command method for each primitive until completion or failure. See [robot tools](primitives.md).
4. **Report** task progress by attaching an optional `Evaluation` to a frame. The environment may leave success unknown, change it over time or explicitly terminate. SimpleRUA records the supplied values. A normal agent exit ends the session without changing the environment's verdict.
5. **Close** workers and unblock any pending `execute` call in `close()`. The runner calls it on completion, interruption and startup failure after the factory returns.

Use a single host monotonic clock in nanoseconds for all samples and events. Keep real epoch nanoseconds alongside it. Choose strictly increasing frame ticks and task timestamps. Use even-sized RGB uint8 arrays with shape `(height, width, 3)`. Keep arrays and state dictionaries immutable after publication. Setting `rgb=None` explicitly repeats the last pixels and preserves their original source tick.

For each accepted motion, assign a consecutive step starting at one. Emit `Event("motion.begin", tick, dict(step=step, tool=name, points=points))` when execution begins, optional `motion.waypoint` events with `step` and a one-based `index`, then `motion.end` with `step` and `motion`. Return the same step and end tick. Provide fresh pixels at or after that tick. Frame fields `step` and `moving` describe activity at capture time. The [external example](../examples/planar_arm.py) implements this with a queue.

The environment owns every key in `Frame.state`. Each native agent gets the first streamed RGB frame and its state together at startup. `TaskSpec.start` supplies the preview for `render` and the expected recording dimensions. During a run the bridge uses frames with fresh pixels for observations. To display the measured finger gap in replay, set `Frame.gripper_gap_m` in metres. Other environments can omit it. The recorder never derives a gap from a key such as `width`.

Session format 3 stores `Event.data` under `data` alongside the event name, timestamp, tick and source. Use `Event("message", tick, {"text": "Calibration complete"})` for a public environment update in the web event log. Custom events stay in the trace. Reserve `motion.*` for the motion protocol and paired `<cause>.pause` and `<cause>.resume` events for [task clock pauses](evaluation.md).

## Data boundaries

The trusted controller can access native poses for rendering and scoring. Only public robot measurements belong in `Frame.state` and tool responses. Keep scoring data in `Frame.evaluation`. The agent receives camera images and public task information. In native runs the sandboxed shell can write only to `work/` and read observations in `obs/`. The browser serves an allowlist of recording assets. It never loads the environment or raw agent logs.

For timing details and the recording format, see [evaluation and recording](evaluation.md).
