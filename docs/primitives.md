# Robot tools

Each environment declares its motion tools and robot conventions in [TaskSpec](architecture.md). The harness adds `observe`, `get_robot_state` and `view_image`. A supplied goal enables `observe_goal`. The sandboxed shell is enabled for Codex. The [planar example](../examples/planar_arm.py) exposes just `move_j` for its two joints.

## Bundled Panda environments

The fixed 960 × 720 camera supplies both the video and the RGB observations. Coordinates are relative to the table centre at surface height. Positive x points right, y away from the camera and z up. Distances are metres.

| Tool | Inputs and response |
| --- | --- |
| `observe()` | Latest RGB frame |
| `observe_goal()` | Original goal RGB frame |
| `get_robot_state()` | Measured TCP xyz and quaternion, yaw and tilt, joint angles and limits, gripper, measured and maximum width, finger contact flags |
| `solve_ik(x, y, z, yaw=...)` | Seven joint radians without moving. Pass either yaw in degrees or `quat_wxyz` |
| `move_j(points)` | Each row has seven absolute joint angles in radians. TCP path can curve |
| `move_l(points)` | Straight TCP segments with approximate orientation tracking. Each row is `[x,y,z,qw,qx,qy,qz]` |
| `move_xyzyaw(points)` | Straight top-down segments with `[x,y,z,yaw_degrees]`. Measured entry tilt must be at most 10° |
| `gripper(width)` | Total gap between the fingers, from zero to `max_width` |
| `run(cmd)` | Sandboxed bash used by Codex. Only the episode work directory is writable |
| `view_image(path)` | PNG from the work or observation directory |

Yaw is counterclockwise about +z, from −180° to 180°. At zero, the quaternion is `[0,1,0,0]` and the jaws open along y. TCP is 103.4 mm along the hand's +z axis. Allowed xyz targets have |x| ≤ 0.60, |y| ≤ 0.35 and 0.012 ≤ z ≤ 0.55.

A nonempty list of waypoints is validated before executing any segment. A bad later point rejects the entire call. No automatic lift, grasp or collision avoidance is added. Every movement returns measured state and a matching RGB observation after completion or a stall. Contact alone does not guarantee a stable grasp.

A single top-down call can explicitly lift, translate and lower the TCP.

```python
await call("move_xyzyaw", points=[[-.13, .04, .18, 0], [.13, .04, .18, 0], [.13, .04, .023, 0]])
```

The [scripted client](../src/simple_rua/agents/scripted.py) runs the [cube policy](../src/simple_rua_envs/pick_place/policy.py) through MCP. The IK solver only checks the endpoint joint limits. Both hands use the same forward kinematics internally.
