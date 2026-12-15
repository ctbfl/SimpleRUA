# Environment reports and recording

A benchmark defines success, reward, task metrics and early termination. SimpleRUA records those reports alongside the camera and agent timeline. The agent has no tool for reading the evaluation.

## Report progress

Inside the environment, publish a report on the frame where it applies. Use plain JSON values for custom metrics. A report is a full snapshot. Frames without a new report leave the last one in effect.

```python
from simple_rua.environment import Evaluation, Frame

report = Evaluation(
    success=all_pads_visited,
    metrics={"score": 10 * pads_visited, "pads": pads_visited},
    terminated=time_limit_reached,
    reason="Time limit" if time_limit_reached else None,
)
yield Frame(tick, rgb, public_state, report, step=step, moving=moving)
```

| Field | Meaning |
| --- | --- |
| `success` | The environment's current judgement, true, false or null for unscored |
| `metrics` | Environment-defined values shown on the replay timeline |
| `terminated` | An explicit request from the environment to end the episode |
| `reason` | An optional explanation supplied by the environment |

A successful frame can be followed by an unsuccessful one. Only `terminated=True` requests an early stop. The runner also ends the episode when the agent exits or the operator stops the run. The last report survives an agent error. Inspect `status` and `exit_code` separately from `success`. Status can be `finished`, `agent_error`, `environment_terminated` or `interrupted`. An abrupt machine or process failure can leave partial files.

Run folders are created under `output/` or the directory chosen with `--output`. Follow complete JSON lines as they are published, with `RUN` set to the printed run directory.

```sh
tail -f "$RUN/trace/metrics.jsonl"
```

Each record adds the task ID, tick, epoch nanoseconds, task and paused seconds, step and motion flag. Report frequency is controlled by the environment. The bundled examples publish one report per camera sample.

## Example scoring rules

- [Pick & Place](../src/simple_rua_envs/pick_place/score.py) requires a lift of at least 30 mm, centre within the configured horizontal tolerance and height within 3 mm of rest. Fingers must be clear with a gap over 5 mm wider than the cube. The cube must remain within 1 mm of a fixed position throughout the settling period. The bundled task uses 15 mm horizontal tolerance and 0.5 s settling time.
- [OrganizeIt](../src/simple_rua_envs/organize_it.py) returns `success: null` and requests visual review of each recorded arrangement. Its two examples use the [OrganizeIt dataset](https://huggingface.co/datasets/JunshanHuang/OrganizeIt-Dataset).
- [Planar calibration](../examples/planar_arm.py) awards ten points for each of A, B and C in order. Leaving a 24 mm radius before 0.4 s resets the hold. The optional `timeout_s` is enforced by this environment.

## Timing and offline playback

The first camera sample establishes task time zero. Video PTS equals elapsed monotonic time minus accumulated pauses, rounded to microseconds. The wall clock continues through a pause. At playback the wall clock jumps forward while the task timeline stays continuous. Agent inference, tools and motion all count.

The bundled Panda backend steps physics at 250 Hz and samples the camera at 60 Hz. It renders when motion, contact or scene changes warrant it and periodically refreshes static pixels. Three outstanding samples freeze physics. The backend emits `camera.pause` with `pending` and a matching `camera.resume` at the same tick. The interval is added to subsequent frames' `paused_ns`. An environment that never pauses can leave this field at zero.

The bridge publishes each latest RGB frame and measured state before encoding. A motion callback waits for a pixel source at or after the motion end tick. The recorder validates monotonically increasing timestamps, and export checks video PTS, observation ticks, source frames and evaluation timestamps.

| Artifact | Contents |
| --- | --- |
| `obs/` | Start, optional goal, explicit observations and motion feedback |
| `work/` | Agent scratch directory |
| `trace/invocation.json` | Agent configuration, environment identity, instructions, tools and recording metadata |
| `trace/session.jsonl` | Timed tool, message, observation, motion and pause events |
| `trace/events.jsonl` | Merged events in time order with task offsets |
| `trace/codex.jsonl` or `trace/agent.jsonl` | Raw public agent output |
| `trace/metrics.jsonl` | Live reports stamped against the frame index |
| `result.json` | Last environment report, run status and agent exit code |
| `video/scene.mp4`, `video/frames.jsonl` | Camera recording and frame timestamps |
| `video/replay/` | Web index, inspected images and annotated English 2× export |

```sh
simple-rua replay --root output
simple-rua export "$RUN"
```

The web viewer runs on the Python standard library. Export also uses FFmpeg and ffprobe. Both work offline. Older Panda and Codex traces remain readable. Review private data before sharing logs or agent-provided images.

## Tests and assets

Install `.[run]` and FFmpeg for the CPU integration test. Install `.[sim]` and set `SIMPLE_RUA_GPU_TESTS=1` for the SAPIEN checks.

```sh
sha256sum --check --quiet assets/SHA256SUMS
python -m unittest discover -s tests -v
```

Only maintainers rebuilding assets need the original dataset, the ManiSkill 3.0.0b20 panda directory, Open3D 0.20, ImageMagick convert, gltfpack 0.25 and @gltf-transform/cli 4.3.0. Use `python scripts/pack_examples.py DATASET PANDA_DIR NEW_DIRECTORY` with a fresh destination. Keep the toy definition in the source tree. Check both camera images and physical behaviour after a rebuild.
