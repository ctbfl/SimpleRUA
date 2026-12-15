"""One simulated Panda per MCP stdio connection. Coordinates are relative to the tabletop."""

import json
import sys
import threading
import time
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path

import numpy as np
import sapien
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import CallToolResult, TextContent
from PIL import Image as PILImage

import sandbox
import task


server = FastMCP("panda", log_level="WARNING")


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
    """Read a complete frame before H.264 encoding. Never delay the physics clock."""
    requested_ns = time.monotonic_ns()
    while True:
        with camera_slot() as data:
            sampled_tick, sampled_ns = task.FRAME_HEADER.unpack_from(data)
            if sampled_ns and sampled_tick >= min_tick:
                pixels = data[task.FRAME_HEADER.size:]
                break
        if time.monotonic_ns() - requested_ns > 2_000_000_000:
            raise TimeoutError(f"Camera stalled at tick {sampled_tick}, need tick {min_tick}")
        time.sleep(.001)
    with state:
        measured = measurements.get(sampled_tick)
    if measured is None:
        raise RuntimeError(f"Camera frame {sampled_tick} too old for state history at tick {tick}")
    name = name or f"look-{sampled_tick}.png"
    buffer = BytesIO()
    image = PILImage.frombytes("RGB", (task.WIDTH, task.HEIGHT), pixels)
    image.save(buffer, format="png", compress_level=1)
    png = buffer.getvalue()
    (out / name).write_bytes(png)
    mark("observation", image=name, sampled_tick=sampled_tick, sampled_ns=sampled_ns,
         requested_ns=requested_ns, min_tick=min_tick)
    return Image(data=png, format="png"), {**measured, "sampled_tick": sampled_tick}


@server.tool()
def observe_goal() -> Image:
    """Return the original goal RGB image without changing the current scene."""
    return Image(path=out / "goal.png")


@server.tool()
def get_robot_state() -> dict:
    """Measured TCP xyz (m), quaternion wxyz, projected yaw (degrees), joint angles and limits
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
        "yaw_deg": round(float(np.degrees(np.arctan2(axis[1], axis[0]))), 2),
        "joints": qpos[:7].astype(float).round(7).tolist(),
        "joint_limits": limits.tolist(),
        "width": round(float(qpos[7:].sum()), 5),
        "left_contact": "panda_leftfinger" in touching,
        "right_contact": "panda_rightfinger" in touching,
    }


@server.tool()
def solve_ik(x: float, y: float, z: float, yaw: float) -> dict:
    """Compute a downward-facing fingertip pose without moving. Returns joints for move_joint.
    Table-relative metres: |x|<=0.60, |y|<=0.35, 0.012<=z<=0.55. Yaw in degrees [-180,180]
    CCW about +z, 0 opens along y. Checks joint limits only, no collision checking.
    """
    if not (-0.6 <= x <= 0.6 and -0.35 <= y <= 0.35 and 0.012 <= z <= 0.55 and -180 <= yaw <= 180):
        raise ValueError("Expected |x|<=0.60, |y|<=0.35, 0.012<=z<=0.55 metres, |yaw|<=180 degrees")
    angle = np.deg2rad(yaw)
    pose = sapien.Pose(origin + [x, y, z], [0, np.cos(angle/2), np.sin(angle/2), 0])
    # Prefer continuity. A base heading aimed at the target gives a second seed for large moves.
    seed = task.HOME.copy()
    with state:
        current, base = arm.qpos.copy(), arm.pose
    seed[0] = np.arctan2(x - base.p[0], base.p[1] - y)
    seed[6] = (seed[0] - np.pi/4 - angle + np.pi) % (2*np.pi) - np.pi
    for initial in (current, seed):
        q, ok, _ = model.compute_inverse_kinematics(
            tcp.index, base.inv() * pose, initial_qpos=initial, active_qmask=[1]*7 + [0, 0],
            eps=1e-5, max_iterations=250, dt=0.4,
        )
        if ok and np.all((limits[:, 0] <= q[:7]) & (q[:7] <= limits[:, 1])):
            return {"joints": q[:7].round(7).tolist()}
    raise ValueError(f"No valid IK for {(x, y, z, yaw)}. Try a different yaw or height.")


def mark(event, **fields):
    row = dict(wall_ns=time.time_ns(), mono_ns=time.monotonic_ns(), tick=tick, event=event, **fields)
    print(json.dumps(row), file=log)


def snapshot():
    return dict(wall_ns=time.time_ns(), mono_ns=time.monotonic_ns(), tick=tick, q=arm.qpos.tolist(),
                poses={k: obj.entity.pose.p.tolist() + obj.entity.pose.q.tolist()
                       for k, obj in env.objects.items()})


def sample():
    # Keep only the last two seconds of public state to pair with camera frames.
    frame = snapshot()
    measurements[tick] = get_robot_state()
    measurements.pop(tick - 500, None)
    print(json.dumps(frame, separators=(",", ":")), file=frames)
    return frame["mono_ns"]


def clock():
    """Sole physics writer. Sample at 25 Hz even between MCP calls."""
    global tick, job
    while not shutdown.is_set():
        delay = (start_ns + (tick + 1) * 4_000_000 - time.monotonic_ns()) / 1e9
        if delay > 0:
            time.sleep(delay)
        with state:
            if job:
                elapsed = tick + 1 - job["start"]
                t = min(elapsed / job["n"], 1.0)
                q = job["from"] + (target - job["from"]) * t*t*(3 - 2*t)
                for joint, value in zip(arm.active_joints, q, strict=True):
                    joint.set_drive_target(value)
            arm.qf = arm.compute_passive_force()
            env.scene.step()
            tick += 1
            if job and elapsed >= job["n"] + 75:
                motion = "completed"
                if np.max(np.abs(arm.qpos[:7] - target[:7])) > 0.06:
                    motion = "stalled"
                    target[:7] = arm.qpos[:7]
                    for joint, value in zip(arm.active_joints[:7], target[:7], strict=True):
                        joint.set_drive_target(value)
                job.update(end_tick=tick, motion=motion)
                mark("motion.end", step=step, measured={**get_robot_state(), "motion": motion})
                job = None
                state.notify_all()
            if tick % 10 == 0:
                sample()


def drive(command) -> CallToolResult:
    global job, step
    with state:
        if job is not None:
            raise RuntimeError("Motion already in progress")
        start = target.copy()
        if np.isscalar(command):
            target[7:] = command / 2
            n = 100
        else:
            target[:7] = command
            n = max(180, int(np.max(np.abs(target - start)) * 340))
        step += 1
        job = request = {"start": tick, "from": start, "n": n, "step": step}
        mark("motion.begin", step=step)
        if not state.wait_for(lambda: "end_tick" in request, timeout=30):
            raise TimeoutError("Physics clock stopped during motion")
    image, measured = latest_image(request["end_tick"], f"step-{request['step']:03}.png")
    result = {**measured, "step": request["step"], "motion": request["motion"]}
    return CallToolResult(content=[
        TextContent(type="text", text=json.dumps(result)), image.to_image_content()
    ])


@server.tool()
def move_joint(joints: list[float]) -> CallToolResult:
    """Move to seven absolute angles [J1,...,J7] in radians, preserving grip. No obstacle avoidance.
    Accepts solve_ik's joints. Returns measured state and current RGB.
    """
    q = np.asarray(joints, dtype=float)
    if q.shape != (7,):
        raise ValueError("Expected exactly seven angles [J1,...,J7] in radians")
    for i, (value, (lo, hi)) in enumerate(zip(q, limits, strict=True), 1):
        if not lo <= value <= hi:
            raise ValueError(f"J{i}={value} outside [{lo}, {hi}] radians")
    return drive(q)


@server.tool()
def move_eef(x: float, y: float, z: float, yaw: float) -> CallToolResult:
    """Move downward-facing fingertips to absolute table xyz (m), preserving grip. Same inputs as
    solve_ik. Yaw in degrees CCW about +z. Joint interpolation without obstacle avoidance.
    Returns measured state and current RGB.
    """
    return move_joint(**solve_ik(x, y, z, yaw))


@server.tool()
def gripper(width: float) -> CallToolResult:
    """Command a total finger gap in metres, 0 closed to 0.08 open. Returns measured state and RGB."""
    if not 0 <= width <= 0.08:
        raise ValueError("width must be in [0, 0.08] metres")
    return drive(width)


if __name__ == "__main__":
    episode = Path(sys.argv[1]).resolve()
    out = episode / "obs"
    with redirect_stdout(sys.stderr):  # stdio stdout belongs to MCP.
        env, arm, _ = task.setup(camera=False)
    tcp = arm.find_link_by_name("panda_hand_tcp")
    model = arm.create_pinocchio_model()
    limits = arm.qlimits[:7].astype(float).round(7)
    origin = np.array([0, 0, env.table["height"]])
    target, step = task.HOME.copy(), 0
    state = threading.Condition()
    tick, job = 0, None
    measurements = {}
    with task.frame_buffer(episode / "trace") as camera_slot, \
            (episode / "trace/panda.jsonl").open("x", buffering=1) as log, \
            (episode / "trace/frames.pending").open("x", buffering=1) as frames:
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
