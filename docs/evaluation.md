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
| `success` | True or false for a pass/fail judgement. Leave null for a score-only task or no verdict |
| `metrics` | Environment-defined values shown on the replay timeline |
| `terminated` | An explicit request from the environment to end the episode |
| `reason` | An optional explanation supplied by the environment |

A successful frame can be followed by an unsuccessful one. Only `terminated=True` requests an early stop. The runner also ends the episode when the agent exits or the operator stops the run. The last report survives an agent error. Inspect `status` and `exit_code` separately from `success`. Status can be `finished`, `agent_error`, `environment_terminated` or `interrupted`. An abrupt machine or process failure can leave partial files.

Replay shows the supplied metrics and reason independently of the verdict. An environment can request human review with `Evaluation(reason="Visual review")`.

Run folders are created under `output/` or the directory chosen with `--output`. Follow complete JSON lines as they are published, with `RUN` set to the printed run directory.

```sh
tail -f "$RUN/trace/metrics.jsonl"
```

Each record adds the task ID, tick, epoch nanoseconds, task and paused seconds, step and motion flag. Report frequency is controlled by the environment. The bundled examples publish one report per camera sample.

## Optional trajectory archive

Install `simple-rua[trajectory]` to archive or replay Parquet recordings.
The live recorder and JSONL replays need no additional dependency. After
closing a successful run with one evaluation per frame and a consistent
metric schema, a benchmark can call the recording API.

```python
from simple_rua.recording.trajectory import write_trajectory

path = write_trajectory(run, extra=measurements, verify=check_sample)
```

Both keywords are optional. Pass an Arrow table with a matching `tick`
column and any private sensor columns. The recorder checks ticks and frame
clocks, writes a temporary Parquet file with Zstd compression and reads
back each evaluation. For each row, `check_sample(index, row)` may raise
to reject a private measurement before publication. The API leaves the
input files in place. The benchmark can retire its live logs after success.

Replay reads `trace/trajectory.parquet` when present and requests only the
evaluation columns. Keep `video/frames.jsonl` alongside the movie.
Sparse reports and tasks with changing metric schemas can continue using
the standard JSONL workflow.

## Example scoring rules

- [Pick & Place](../src/simple_rua_envs/pick_place/score.py) requires a lift of at least 30 mm, centre within the configured horizontal tolerance and height within 3 mm of rest. Fingers must be clear with a gap over 5 mm wider than the cube. The cube must remain within 1 mm of a fixed position throughout the settling period. The bundled task uses 15 mm horizontal tolerance and 0.5 s settling time.
- [OrganizeIt](../src/simple_rua_envs/organize_it.py) returns `success: null` and requests visual review of each recorded arrangement. Its two examples use the [OrganizeIt dataset](https://huggingface.co/datasets/JunshanHuang/OrganizeIt-Dataset).
- [Planar calibration](../examples/planar_arm.py) awards ten points for each of A, B and C in order. Leaving a 24 mm radius before 0.4 s resets the hold. The optional `timeout_s` is enforced by this environment.

## Timing and offline playback

The first camera sample establishes task time zero. Video PTS equals elapsed monotonic time minus accumulated pauses, rounded to microseconds. The wall clock continues through a pause. At playback the wall clock jumps forward while the task timeline stays continuous. Agent inference, tools and motion all count.

To pause, emit a pair such as `Event("operator.pause", tick, {"reason": "Calibration"})` and `Event("operator.resume", tick)` at the same tick. Add the difference between the two events' `mono_ns` values to all subsequent frames' cumulative `paused_ns`. Pauses cannot overlap. A matching `.stop` or `.timeout` can close a pause at shutdown. Environments that never pause can leave `paused_ns` at zero.

The bundled Panda environments run physics and joint control at **250 Hz**. The camera defaults to **30 Hz**. Its samples feed the agent's latest observation, the environment's evaluation reports and the original recording. The 2× MP4 plays those samples at 60 fps. Three outstanding camera samples pause physics until the queue drains. The backend emits `camera.pause` and `camera.resume`. The diagnostics field `pending` is optional.

Set `camera_hz` per run to change camera sampling and recording together. It accepts integers from 1 to 250. Each sample needs a distinct physics tick. The physics timestep stays at 4 ms. Third-party environments supply their own rate through `TaskSpec.fps`.

```sh
simple-rua run --env pick_place --config '{"camera_hz":60}'
```

The bridge publishes the latest RGB and state before encoding. A motion callback waits for pixels from at or after the motion end tick. A single background encoder processes frames in order. It buffers up to 16 frames, reduced for large RGB arrays to fit a 64 MiB budget with a minimum of one frame. At capacity the recorder waits for a slot and records `encoder_wait_ns` in the frame index. This wait counts as task time unless the environment explicitly pauses. Replay checks video PTS, observation ticks, pixel sources and evaluation timestamps.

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

The web viewer runs on the Python standard library. The runner publishes the web replay before exporting the 2× MP4. Without ffprobe, the runner verifies video timestamps with PyAV. If the automatic MP4 encode fails, the web replay remains available and `video/replay/export-error.txt` records the error. Retry with `simple-rua export "$RUN"` after fixing FFmpeg. Explicit exports report failure through the exit code. Both commands work offline and can read older Panda and Codex traces. Review private data before sharing logs or agent-provided images.

## Tests and assets

Install `.[run]` and FFmpeg for the CPU integration test. Install `.[sim]` and set `SIMPLE_RUA_GPU_TESTS=1` for the SAPIEN checks.

```sh
sha256sum --check --quiet assets/SHA256SUMS
python -m unittest discover -s tests -v
```

Only maintainers rebuilding assets need the original dataset, the ManiSkill 3.0.0b20 panda directory, Open3D 0.20, ImageMagick convert, gltfpack 0.25 and @gltf-transform/cli 4.3.0. Use `python scripts/pack_examples.py DATASET PANDA_DIR NEW_DIRECTORY` with a fresh destination. Keep the toy definition in the source tree. Check both camera images and physical behaviour after a rebuild.

To omit the task description and live score from the 2× MP4, run
`simple-rua export "$RUN" --hide-context`. The web index keeps the full
instructions and evaluation timeline. The video still shows the goal,
camera views, public messages and tools. Run `simple-rua export "$RUN"`
to restore the default overlays.
