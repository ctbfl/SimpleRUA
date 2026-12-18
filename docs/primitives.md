# Robot tools

Use the `simple-rua` CLI to start a run. During the run, native agents and [scripted policies](../src/simple_rua/agents/scripted.py) call [robot tools](../src/simple_rua/tools/robot.py) over MCP stdio. For example, `move_j` is an MCP tool. The CLI has no `move_j` subcommand.

## Shared interface

The harness defines the tool names and argument formats. Each environment selects its robot tools in [TaskSpec.tools](../src/simple_rua/environment.py), explains its coordinate frame and limits in `TaskSpec.robot` and validates commands in `execute`. There is no global XYZ range or fixed joint count.

| Tool | Arguments and result |
| --- | --- |
| `get_robot_spec()` | Static robot description, units and limits, also provided at startup. |
| `observe()` | RGB image, relative PNG path and state from the same camera sample. |
| `observe_goal()` | Fixed goal image and relative PNG path, available for tasks with a goal image. |
| `get_robot_state()` | Scripted policies only. Read the robot measurements without an image. |
| `solve_ik(x, y, z, …)` | Request a joint solution without moving. Pass `yaw` in degrees or `quat_wxyz`. |
| `move_j(points)` | Absolute joint waypoints in radians. Each row has one angle per controlled joint. |
| `move_l(points)` | Straight tool centre point (TCP) segments with approximate orientation tracking. Each row is `[x, y, z, qw, qx, qy, qz]`. |
| `move_xyzyaw(points)` | Top-down TCP segments. Each row is `[x, y, z, yaw_degrees]`. |
| `gripper(width)` | Set the total finger gap in metres. |
| `execute(actions)` | Run a list of primitives in order. Available when the environment provides sequence validation. |
| `view_image(path)` | Inspect a PNG in the work or observation directory. |
| `run(cmd)` | Run a sandboxed shell command in a native agent episode. Only the episode's work directory is writable. |

## Observations

The first prompt contains the task, robot specifications, observation paths and measured state. Codex and Claude Code attach the goal image when present and the live image last. Other [native agents](agents.md) open the PNGs by path or with robot tools. The agent can call `observe` whenever it needs another sample.

Each motion and `observe()` return the same two MCP content items. The first is JSON, the second is the PNG itself. A motion waits for a camera sample at or after the motion ends. The JSON for a two-link arm can look like this.

```json
{"image_path":"../obs/step-001.png","state":{"joints":[1.83,1.70],"xyz":[-0.246,0.156,0]}}
```

Paths are relative to the agent's `work/` directory. Both `run` and `view_image` accept these paths. For example, use `Image.open("../obs/step-001.png")` in Python, save a crop as `detail.png` and inspect it with `view_image("detail.png")`. Each original stays read-only. The goal image has a path and pixels but no live state.

Scripted policies can use `json.loads(reply.content[0].text)` and `reply.content[1].data` for observations. Check for `error` in the JSON after a motion. An execution stall returns an explanation and the actual observation. A request rejected before any movement returns an MCP tool error. Step numbers, waypoint events, sampling ticks and evaluation reports remain in the recording.

## Ordered primitives

Prefer one primitive per call when the next decision depends on the result. For example, call `move_xyzyaw`, check the returned image, then choose whether to close the gripper. If both actions are already decided, the same move and grip can share one MCP call.

```python
await call("execute", actions=[
    {"tool": "move_xyzyaw", "points": [[-.13, .04, .23, 0], [-.13, .04, .021, 0]]},
    {"tool": "gripper", "width": .018},
])
```

Only advertised motion primitives can appear in the list. Panda checks all waypoints, IK, joint and gripper limits and planned duration before starting. It predicts each starting pose from the preceding target, then replans from measured state at execution time. The gripper waits for the arm to finish. A stall or a later planning failure stops the sequence and returns the observation with an error. Earlier actions remain in effect. The replay shows every executed primitive, while the agent gets one observation for the call.

## Example environments

### Planar Arm

The [two-link arm](../examples/planar_arm.py) offers only `move_j` for motion. Its two angles are shoulder and elbow, in that order. It has no goal image, gripper or Cartesian target limits.

```python
await call("move_j", points=[[1.83, 1.70]])
```

### Panda in Pick & Place and OrganizeIt

Both examples share the [Panda controller](../src/simple_rua_envs/panda/). They support all four motion primitives and `solve_ik`. The fixed 960 × 720 camera supplies both the recording and the agent's observations.

- **Coordinates.** The origin is the table centre at surface height. Positive x points right, y away from the camera and z up. Distances are metres.
- **Workspace.** The [Panda planner](../src/simple_rua_envs/panda/motion.py) checks Cartesian targets for `move_l`, `move_xyzyaw` and `solve_ik`. The [environment](../src/simple_rua_envs/panda/environment.py) gives the agent those bounds at startup. A target within the bounds can still fail IK. `move_j` checks seven joint angles against the robot's joint limits.
- **Top-down motion.** Entry tilt must be at most 10°. Yaw runs from −180° to 180° counterclockwise about +z. At zero the quaternion is `[0, 1, 0, 0]` and the jaws open along y. Both grippers use a TCP 103.4 mm along the hand's +z axis.
- **Feedback.** `state` includes seven joint angles, TCP `xyz`, `quat_wxyz` and the measured finger gap `width`. It also includes `yaw_deg` when the TCP is within 10° of top-down. Check the image and measured gap to assess a grasp.

The [cube policy](../src/simple_rua_envs/pick_place/policy.py) explicitly lifts, carries and lowers the TCP in one call.

```python
await call("move_xyzyaw", points=[[-.13, .04, .18, 0], [.13, .04, .18, 0], [.13, .04, .023, 0]])
```

Panda validates the entire waypoint list before moving. A bad later point rejects the whole call. The agent plans lifts, grasps and obstacle clearance.

### Panda contact and stall reports

The bundled Panda scenes run at 250 Hz with the PhysX PGS solver. The arm uses 255 position iterations. Collision shapes on the arm and movable bodies use a 2 mm contact offset. See `metadata.contact_physics` in the invocation record for the settings of a run.

Pushing and grasping can involve contact. During arm motion the controller samples wrist reaction force at each physics step, compensating for the weight of the hand assembly. Acceleration still contributes to the measured load. At 50 N or above it records `motion.backtrack` and commands one retreat along the last 100 ms of measured joint positions, or the available history if shorter. The retreat keeps the gripper command and does not recheck the force. A standalone gripper command does not trigger a retreat.

The tool returns `stalled` with the interrupted segment, the measured state and a new camera image. For example, a stall while moving from waypoint 1 to waypoint 2 cancels the remaining waypoints and any later actions in the batch. A waypoint tracking error greater than 0.06 rad also stops the sequence, without commanding a retreat.
