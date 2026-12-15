"""One simulated Panda per MCP stdio connection. Coordinates are relative to the tabletop."""

import json
import sys
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import sapien
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import CallToolResult, TextContent

import sandbox
import task


server = FastMCP("panda", log_level="WARNING")
TOPDOWN_DEG = 10
JOINT_SPEED = np.array([2.175]*4 + [2.61]*3)  # rad/s, from panda_v3.urdf
planner = threading.Lock()
MAX_PENDING = 3  # Includes the frame currently being rendered.
MAX_FRAME_AGE_NS = MAX_PENDING * 1_000_000_000 // task.CAMERA_HZ
CAMERA_TIMEOUT_NS = 5_000_000_000


@server.tool()
def run(cmd: str) -> dict:
    """Run bash in this episode's work directory. $OBS contains read-only images.
    Python 3, NumPy and Pillow are available. No network. Limit 30s, 64 KiB output.
    """
    return sandbox.run(episode, cmd)


@server.tool()
def view_image(path: str) -> Image:
    """Show a PNG. Use a work-relative path or an absolute path in work or obs."""
    data = sandbox.read_image(episode, path)
    name = f"view-{time.monotonic_ns()}.png"
    (episode / "trace" / name).write_bytes(data)
    mark("view", image=name)
    return Image(data=data, format="png")


@server.tool()
def observe() -> Image:
    """Return the latest 960x720 RGB frame from the recording camera."""
    image, _ = latest_image()
    return image


def latest_image(min_tick=0, name=None):
    """Copy a recent frame and its matching state after any camera pause."""
    requested_ns = time.monotonic_ns()
    while True:
        with state, camera_slot() as data:
            if shutdown.is_set():
                raise RuntimeError("Physics clock stopped")
            sampled_tick, sampled_ns = task.FRAME_HEADER.unpack_from(data)
            copied_ns = time.monotonic_ns()
            if sampled_ns and sampled_tick >= min_tick and copied_ns - sampled_ns <= MAX_FRAME_AGE_NS:
                pixels = data[task.FRAME_HEADER.size:]
                measured = measurements[sampled_tick]
                break
        if copied_ns - requested_ns > CAMERA_TIMEOUT_NS:
            raise TimeoutError(f"Camera stalled at tick {sampled_tick}, need tick {min_tick}")
        time.sleep(.001)
    name = name or f"look-{sampled_tick}.png"
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(task.HEIGHT, task.WIDTH, 3)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"PNG encoding failed at tick {sampled_tick}")
    png = encoded.tobytes()
    (out / name).write_bytes(png)
    mark("observation", image=name, sampled_tick=sampled_tick, sampled_ns=sampled_ns,
         requested_ns=requested_ns, copied_ns=copied_ns, min_tick=min_tick)
    return Image(data=png, format="png"), {**measured, "sampled_tick": sampled_tick}


@server.tool()
def observe_goal() -> Image:
    """Return the original goal RGB image without changing the current scene."""
    return Image(path=out / "goal.png")


@server.tool()
def get_robot_state() -> dict:
    """Measured TCP xyz (m), quaternion wxyz, yaw and tilt from top-down (degrees), angles and limits
    (J1 to J7 in radians), finger gap (m) and anonymous finger contacts.
    """
    with state:
        pose = tcp.entity_pose
        qpos = arm.qpos.copy()
        touching = {b.entity.name for c in env.scene.get_contacts() for b in c.bodies}
    axis = pose.to_transformation_matrix()[:2, 0]
    return {
        "xyz": (pose.p - origin).round(5).tolist(),
        "quat_wxyz": pose.q.astype(float).round(7).tolist(),
        "tilt_deg": round(tilt_deg(pose), 3),
        "yaw_deg": round(float(np.degrees(np.arctan2(axis[1], axis[0]))), 2),
        "joints": qpos[:7].astype(float).round(7).tolist(),
        "joint_limits": limits.tolist(),
        "width": round(float(qpos[7:].sum()), 5),
        "left_contact": "panda_leftfinger" in touching,
        "right_contact": "panda_rightfinger" in touching,
    }


def tilt_deg(pose):
    """Angle between the TCP approach axis (+Z) and the downward table normal."""
    return float(np.degrees(np.arccos(np.clip(-pose.to_transformation_matrix()[2, 2], -1, 1))))


def tcp_goal(point):
    x, y, z = point[:3]
    if not (-0.6 <= x <= 0.6 and -0.35 <= y <= 0.35 and 0.012 <= z <= 0.55):
        raise ValueError("Expected |x|<=0.60, |y|<=0.35, 0.012<=z<=0.55 metres")
    if len(point) == 4:
        yaw = point[3]
        if not -180 <= yaw <= 180:
            raise ValueError("Expected yaw in [-180, 180] degrees")
        half = np.deg2rad(yaw) / 2
        quat = [0, np.cos(half), np.sin(half), 0]
    else:
        quat = np.asarray(point[3:], dtype=float)
        norm = np.linalg.norm(quat)
        if quat.shape != (4,) or not np.isclose(norm, 1, atol=.001):
            raise ValueError("Expected a unit quaternion [qw, qx, qy, qz]")
        quat = quat / norm
    return sapien.Pose(origin + [x, y, z], quat)


def pose_ik(pose, initial):
    q, ok, _ = model.compute_inverse_kinematics(
        tcp.index, pose, initial_qpos=initial, active_qmask=[1]*7 + [0, 0],
        eps=1e-5, max_iterations=100, dt=.9,
    )
    if ok and np.all((limits[:, 0] <= q[:7]) & (q[:7] <= limits[:, 1])):
        return q


@server.tool()
def solve_ik(x: float, y: float, z: float, yaw: float | None = None,
             quat_wxyz: list[float] | None = None) -> dict:
    """Solve one TCP goal without moving. Provide either top-down yaw (degrees) or a full
    unit quaternion [qw,qx,qy,qz]. Table xyz in metres. Returns seven radians for move_j.
    yaw=0 and quat_wxyz=[0,1,0,0] specify the same pose. Pass only one.
    Checks joint limits only. Does not check the path or obstacles.
    """
    if (yaw is None) == (quat_wxyz is None) or (quat_wxyz is not None and len(quat_wxyz) != 4):
        raise ValueError("Provide either yaw or a four-component quat_wxyz")
    goal = tcp_goal([x, y, z, yaw] if yaw is not None else [x, y, z, *quat_wxyz])
    with state:
        current, base = arm.qpos.copy(), arm.pose
    seed = task.HOME.copy()
    seed[0] = np.arctan2(x - base.p[0], base.p[1] - y)
    if yaw is not None:
        seed[6] = (seed[0] - np.pi/4 - np.deg2rad(yaw) + np.pi) % (2*np.pi) - np.pi
    with planner:
        for initial in (current, seed):
            q = pose_ik(base.inv() * goal, initial)
            if q is not None:
                return {"joints": q[:7].round(7).tolist()}
    raise ValueError("No valid IK for the requested pose. Try a different orientation or position.")


def cartesian_knots(initial, begin, end, index, alternate=False):
    """Straight TCP segment with shortest-arc quaternion interpolation, all in base frame."""
    qa, qb = begin.q.astype(float), end.q.astype(float)
    if (qa @ qb < 0) != alternate:
        qb = -qb
    angle = np.arccos(np.clip(qa @ qb, -1, 1))
    delta = end.p - begin.p
    # Warm-start adjacent IK solves, then resample the smooth joint curve at 250 Hz.
    n = max(1, int(np.ceil(max(np.linalg.norm(delta) / .005, 2*angle / np.deg2rad(2)))))
    s = np.arange(1, n+1)[:, None] / n
    positions = begin.p + s * delta
    if angle < 1e-4:
        quats = qa + s * (qb - qa)
    else:
        quats = (np.sin((1-s)*angle)*qa + np.sin(s*angle)*qb) / np.sin(angle)
    knots = np.empty((n+1, 7))
    q = initial
    knots[0] = q[:7]
    for i, (p, quat) in enumerate(zip(positions, quats), 1):
        q = pose_ik(sapien.Pose(p, quat), q)
        if q is None or np.max(np.abs(q[:7] - knots[i-1])) > .12:
            # Close to 180°, tracking error can select the wrist-limited arc.
            if not alternate and 2*angle >= np.deg2rad(179):
                return cartesian_knots(initial, begin, end, index, alternate=True)
            raise ValueError(f"No continuous IK to point {index} at {i/n:.1%}. No motion submitted.")
        knots[i] = q[:7]
    return knots


def timed_segment(knots):
    # Cubic ease-in/out has peak slope 1.5 and peak acceleration 6.
    slope = np.max(np.abs(np.diff(knots, axis=0)), axis=0) * (len(knots)-1)
    seconds = max(1.5 * np.max(slope / JOINT_SPEED), np.sqrt(6 * slope.max() / 10))
    n = max(2, int(np.ceil(seconds * task.PHYSICS_HZ)))
    t = np.arange(1, n+1) / n
    u = t*t*(3 - 2*t) * (len(knots)-1)
    i = np.minimum(u.astype(int), len(knots)-2)
    return knots[i] + (u-i)[:, None] * (knots[i+1] - knots[i])


def plan(tool, points, current, pose, base):
    width = 4 if tool == "move_xyzyaw" else 7
    if not points or any(len(p) != width for p in points) or not np.isfinite(points).all():
        raise ValueError(f"{tool} requires a nonempty list of points with {width} finite numbers each")
    if tool == "move_xyzyaw" and tilt_deg(pose) > TOPDOWN_DEG:
        raise ValueError(f"TCP tilt {tilt_deg(pose):.2f}° exceeds {TOPDOWN_DEG}°. "
                         "Orient top-down first using move_l or move_j. No motion submitted.")
    segments = []
    q = current.copy()
    inv = base.inv()
    start = inv * pose
    for index, point in enumerate(points, 1):
        if tool == "move_j":
            goal = np.asarray(point)
            invalid = (goal < limits[:, 0]) | (goal > limits[:, 1])
            if invalid.any():
                raise ValueError(f"Point {index}: J{invalid.argmax()+1} outside joint limits")
            knots = np.stack([q[:7], goal])
        else:
            end = inv * tcp_goal(point)
            knots = cartesian_knots(q, start, end, index)
            start = end
        segments.append(timed_segment(knots))
        q[:7] = knots[-1]
    return np.concatenate(segments), np.cumsum([len(s) for s in segments]).tolist()


def mark(event, **fields):
    row = dict(wall_ns=time.time_ns(), mono_ns=time.monotonic_ns(), tick=tick, event=event, **fields)
    print(json.dumps(row), file=log)
    return row["mono_ns"]


def snapshot():
    return dict(wall_ns=time.time_ns(), mono_ns=time.monotonic_ns(), tick=tick, q=arm.qpos.tolist(),
                poses={k: obj.entity.pose.p.tolist() + obj.entity.pose.q.tolist()
                       for k, obj in env.objects.items()})


def sample(paused_ns=0):
    frame = snapshot()
    frame["paused_ns"] = paused_ns
    measured = measurements[tick] = get_robot_state()
    # Force a fresh render on motion boundaries and finger contact changes.
    # A very short move can begin and end between two camera samples.
    frame["activity"] = (step, job is not None, measured["left_contact"], measured["right_contact"])
    print(json.dumps(frame, separators=(",", ":")), file=frames)
    return frame["mono_ns"]


def published_tick():
    with camera_slot() as data:
        published, sampled_ns = task.FRAME_HEADER.unpack_from(data)
    return published if sampled_ns else -1


def drain_camera():
    """Freeze physics, release the RGB slot, and return the exact time excluded."""
    published = published_tick()
    # Keep the current RGB slot and all newer samples. Frames can be 4 or 5 ticks apart.
    for t in tuple(measurements):
        if t < published:
            del measurements[t]
    pending = sum(t > published for t in measurements)
    if pending < MAX_PENDING:
        return 0
    begin = mark("camera.pause", pending=pending, published_tick=published)
    while published < tick:
        if shutdown.wait(.002):
            return mark("camera.stop", published_tick=published) - begin
        published = published_tick()
        if time.monotonic_ns() - begin >= CAMERA_TIMEOUT_NS and published < tick:
            error = f"Camera failed to drain at tick {tick}, last published tick {published}"
            end = mark("camera.timeout", error=error)
            print(json.dumps({"error": error}), file=frames)
            shutdown.set()
            state.notify_all()
            return end - begin
    return mark("camera.resume", published_tick=published) - begin


def clock():
    """Schedule physics and RGB on independent absolute deadlines, physics first on ties."""
    global tick, job
    paused_ns = 0
    frame = 1  # The startup sample is frame zero.
    while not shutdown.is_set():
        step_ns = (tick + 1) * 1_000_000_000 // task.PHYSICS_HZ
        sample_ns = frame * 1_000_000_000 // task.CAMERA_HZ
        deadline = start_ns + paused_ns + min(step_ns, sample_ns)
        delay = (deadline - time.monotonic_ns()) / 1e9
        if delay > 0 and shutdown.wait(delay):
            return
        with state:
            if sample_ns < step_ns:
                sample(paused_ns)
                frame += 1
                paused_ns += drain_camera()
                continue
            if job:
                elapsed = tick + 1 - job["start"]
                if elapsed <= len(job["path"]):
                    pos = job["path"][elapsed-1]
                    vel = job["velocity"][elapsed-1]
                    for joint, p, v in zip(job["joints"], pos, vel, strict=True):
                        joint.set_drive_target(p)
                        joint.set_drive_velocity_target(v)
            arm.qf = arm.compute_passive_force()
            env.scene.step()
            tick += 1
            if job and elapsed >= job["ends"][job["index"]]:
                check_waypoint(elapsed)


def check_waypoint(elapsed):
    """Pass through intermediate targets. Wait for settling only at the final target."""
    global job
    i = job["index"]
    end = job["ends"][i]
    final = i + 1 == len(job["ends"])
    gripping = job["tool"] == "gripper"
    error = 0 if gripping else np.max(np.abs(arm.qpos[:7] - job["path"][end-1]))
    if final and elapsed-end < 75:
        if gripping or error > .01 or np.max(np.abs(arm.qvel[:7])) > .04:
            return
    motion = "completed" if error <= .06 else "stalled"
    measured = get_robot_state()
    mark("motion.waypoint", step=step, index=i+1, measured=measured, motion=motion)
    if motion == "stalled":
        for joint, value in zip(job["joints"], arm.qpos[:7], strict=True):
            joint.set_drive_target(value)
            joint.set_drive_velocity_target(0)
    elif not final:
        job["index"] += 1
        return
    job.update(end_tick=tick, motion=motion)
    mark("motion.end", step=step, measured={**measured, "motion": motion})
    job = None
    state.notify_all()


def drive(tool, points) -> CallToolResult:
    global job, step
    with planner:
        with state:
            if shutdown.is_set():
                raise RuntimeError("Physics clock stopped")
            if job is not None:
                raise RuntimeError("Motion already in progress")
            current, pose, base = arm.qpos.copy(), tcp.entity_pose, arm.pose
        # Plan outside the physics lock. A bad later waypoint must not move the arm.
        begin = time.monotonic_ns()
        if tool == "gripper":
            t = np.arange(1, 101)[:, None] / 100
            path = current[7:] + (points[0][0] / 2 - current[7:]) * t*t*(3-2*t)
            ends, joints, velocity = [len(path)], arm.active_joints[7:], np.zeros_like(path)
        else:
            path, ends = plan(tool, points, current, pose, base)
            joints = arm.active_joints[:7]
            velocity = np.diff(path, axis=0, prepend=current[None, :7]) * task.PHYSICS_HZ
            velocity[np.array(ends)-1] = 0
        plan_ms = (time.monotonic_ns() - begin) / 1e6
        if len(path) / task.PHYSICS_HZ >= 89:
            raise ValueError("Trajectory exceeds the 90 s tool timeout. Split the waypoint list.")
        with state:
            if shutdown.is_set():
                raise RuntimeError("Physics clock stopped")
            if tool == "move_xyzyaw" and tilt_deg(tcp.entity_pose) > TOPDOWN_DEG:
                raise ValueError("TCP left the top-down range during planning. No motion submitted.")
            if np.max(np.abs(arm.qpos[:7] - current[:7])) > .01:
                raise RuntimeError("Arm moved during planning. Check the state and retry.")
            step += 1
            job = request = dict(step=step, start=tick, path=path, velocity=velocity,
                                 ends=ends, index=0, joints=joints, tool=tool)
            mark("motion.begin", step=step, tool=tool, points=points, end_offsets=ends,
                 plan_ms=round(plan_ms, 4))
    with state:
        state.wait_for(lambda: "end_tick" in request or shutdown.is_set(),
                       timeout=30 + len(path) / task.PHYSICS_HZ)
        if "end_tick" not in request:
            raise TimeoutError(f"Physics clock stopped during motion {request['step']} at tick {tick}")
    image, measured = latest_image(request["end_tick"], f"step-{request['step']:03}.png")
    result = {**measured, "step": request["step"], "motion": request["motion"],
              "waypoint": request["index"] + 1}
    return CallToolResult(content=[
        TextContent(type="text", text=json.dumps(result)), image.to_image_content()
    ])


@server.tool()
def move_j(points: list[list[float]]) -> CallToolResult:
    """Interpolate seven joint angles through ordered absolute [J1,...,J7] rows in radians.
    Use [[...]] for one point. The TCP may follow an arc. Preserves grip. No avoidance.
    Returns one measured state and RGB after the sequence or a stall.
    """
    return drive("move_j", points)


@server.tool()
def move_l(points: list[list[float]]) -> CallToolResult:
    """Follow straight TCP segments through absolute [x,y,z,qw,qx,qy,qz] rows.
    [x,y,z,0,1,0,0] points straight down at yaw 0 degrees with the jaws opening along y.
    Table metres and unit quaternions, shortest-arc orientation interpolation, approximate
    physical tracking. Use [[...]] for one pose. Preserves grip. No obstacle avoidance.
    Returns one measured state and RGB after the sequence or a stall.
    """
    return drive("move_l", points)


@server.tool()
def move_xyzyaw(points: list[list[float]]) -> CallToolResult:
    """Follow straight segments through absolute top-down [x,y,z,yaw] rows.
    Requires measured tilt_deg <= 10 on entry. Otherwise use move_l or move_j first.
    Table metres, yaw in [-180,180] degrees CCW about +z as viewed from above.
    At yaw 0 the jaws open along y and the TCP quaternion [qw,qx,qy,qz] is [0,1,0,0].
    Use [[...]] for one pose. Preserves grip. No automatic lift or obstacle avoidance.
    Returns one measured state and RGB after the sequence or a stall.
    """
    return drive("move_xyzyaw", points)


@server.tool()
def gripper(width: float) -> CallToolResult:
    """Command a total finger gap in metres, 0 closed to 0.08 open. Returns measured state and RGB."""
    if not 0 <= width <= 0.08:
        raise ValueError("width must be in [0, 0.08] metres")
    return drive("gripper", [[width]])


if __name__ == "__main__":
    episode = Path(sys.argv[1]).resolve()
    out = episode / "obs"
    with redirect_stdout(sys.stderr):  # stdio stdout belongs to MCP.
        env, arm, _ = task.setup(camera=False)
    tcp = arm.find_link_by_name("panda_hand_tcp")
    model = arm.create_pinocchio_model()
    limits = arm.qlimits[:7].astype(float).round(7)
    origin = np.array([0, 0, env.table["height"]])
    step = 0
    state = threading.Condition()
    tick, job = 0, None
    measurements = {}
    with task.frame_buffer(episode / "trace") as camera_slot, \
            (episode / "trace/panda.jsonl").open("x", buffering=1) as log, \
            (episode / "trace/frames.pending").open("w", buffering=1) as frames:
        mark("begin")
        start_ns = sample()
        shutdown = threading.Event()
        thread = threading.Thread(target=clock, daemon=True)
        thread.start()
        try:
            server.run()
        finally:
            shutdown.set()
            thread.join()
