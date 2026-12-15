# Robot tools

Use the `simple-rua` CLI to start a run. During the run, Codex and [scripted policies](../src/simple_rua/agents/scripted.py) call [robot tools](../src/simple_rua/tools/robot.py) over MCP stdio. For example, `move_j` is an MCP tool. The CLI has no `move_j` subcommand.

## Shared interface

The harness defines the tool names and argument formats. Each environment selects its robot tools in [TaskSpec.tools](../src/simple_rua/environment.py), explains its coordinate frame and limits in `TaskSpec.robot` and validates commands in `execute`. There is no global XYZ range or fixed joint count.

| Tool | Arguments and result |
| --- | --- |
| `observe()` | Latest RGB frame from the running environment. |
| `observe_goal()` | Reference image, available only when the environment supplies one. |
| `get_robot_state()` | Public robot measurements supplied by the environment. |
| `solve_ik(x, y, z, …)` | Request a joint solution without moving. Pass `yaw` in degrees or `quat_wxyz`. |
| `move_j(points)` | Absolute joint waypoints in radians. Each row has one angle per controlled joint. |
| `move_l(points)` | Straight tool centre point (TCP) segments with approximate orientation tracking. Each row is `[x, y, z, qw, qx, qy, qz]`. |
| `move_xyzyaw(points)` | Top-down TCP segments. Each row is `[x, y, z, yaw_degrees]`. |
| `gripper(width)` | Set the total finger gap in metres. |
| `view_image(path)` | Inspect a PNG in the work or observation directory. |
| `run(cmd)` | Run a sandboxed shell command in a Codex episode. Only the episode's work directory is writable. |

The three arm moves take ordered lists of absolute waypoints. After a motion completes or stalls, the agent receives measured state and an RGB image captured at or after the end of the motion. Evaluation reports go to the recorder separately.

The first MCP content item for a motion is JSON. The second is the image. Read measurements from `state` and check `motion` before planning the next action. The policy decides how to respond to a stall.

```json
{"state":{"joints":[1.83,1.70]},"step":1,"motion":"completed","waypoint":1,"sampled_tick":42}
```

Older motion replies placed measurements at the top level. Update scripted policies from `reply["joints"]` to `reply["state"]["joints"]` for motion replies. `get_robot_state()` still returns the environment's dictionary directly.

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
- **Feedback.** `get_robot_state` returns the TCP pose, yaw, tilt, joint angles and limits, gripper type, current and maximum finger gap, and contact flags. Contact alone does not guarantee a stable grasp.

The [cube policy](../src/simple_rua_envs/pick_place/policy.py) explicitly lifts, carries and lowers the TCP in one call.

```python
await call("move_xyzyaw", points=[[-.13, .04, .18, 0], [.13, .04, .18, 0], [.13, .04, .023, 0]])
```

Panda validates the entire waypoint list before moving. A bad later point rejects the whole call. The agent plans lifts, grasps and obstacle clearance.
