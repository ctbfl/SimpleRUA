"""Render an image pair. Add --codex to run a fresh episode using the project's .venv."""

import argparse
import fcntl
import json
import mmap
import os
import select
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import sapien
from PIL import Image

import sandbox

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "open-source-repo/OrganizeIt/src"))
from organize_it.config import DATASET_ROOT
from organize_it.sim.robotwin_utils import create_entity_box
from organize_it.sim.scene import LIBRARY, add_camera, create_scene, spawn

TASK = DATASET_ROOT / "organize_it_dataset/oi_0243"
PANDA = (
    Path.home() / "miniconda3/envs/teleoperate/lib/python3.10/site-packages"
    / "mani_skill/assets/robots/panda/panda_v3.urdf"
)
HOME = np.array([0.68, -0.4, 0, -2, 0, 1.6, np.pi / 4, 0.04, 0.04])
WIDTH, HEIGHT = 960, 720  # Preserve the 4:3 field of view.
PHYSICS_HZ, CAMERA_HZ = 250, 60
RT_SAMPLES, RT_DEPTH = 4, 3
FRAME_HEADER = struct.Struct("<QQ")  # physics tick, sampling time in monotonic ns
FRAME_BYTES = FRAME_HEADER.size + WIDTH * HEIGHT * 3


def setup(width=WIDTH, height=HEIGHT, *, camera=True):
    """Load the starting layout. Only the offline renderer needs the tidy poses."""
    start = json.loads((TASK / "messy.json").read_text())
    table = start["table"]
    env = create_scene(
        headless=True, render_freq=0, scene_fps=PHYSICS_HZ,
        table_texture_id=start["table_texture"],
        **{f"table_{key}": value for key, value in table.items()},
    )
    scene = env.scene
    for item in start["items"]:
        slot = item["slot"]
        obj = spawn(scene, LIBRARY[item["asset_id"]], slot)
        obj.set_pose(sapien.Pose(np.array(item["transform"])))
        env.objects[slot] = obj

    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    arm = loader.load(str(PANDA))
    # The flared back of the Panda base extends farther than its front.
    x, y, h = -0.04, table["width"] / 2 + 0.14, table["height"]
    create_entity_box(
        scene, sapien.Pose([x, y + 0.04, h / 2]), half_size=[0.11, 0.125, h / 2],
        color=(0.13, 0.16, 0.19), is_static=True, name="pedestal",
    )
    arm.pose = sapien.Pose([x, y, h], [np.sqrt(0.5), 0, 0, -np.sqrt(0.5)])
    arm.qpos = HOME
    for i, joint in enumerate(arm.active_joints):
        if i < 7:
            joint.set_drive_properties(1500, 85, 87 if i < 4 else 12)
        else:
            joint.set_drive_properties(400, 20, 10)
        joint.set_drive_target(HOME[i])

    cv2.setNumThreads(1)
    if not camera:
        return env, arm, None
    # OrganizeIt resets these to 32 and 8 on scene creation. Keep OptiX denoising.
    sapien.render.set_ray_tracing_samples_per_pixel(RT_SAMPLES)
    sapien.render.set_ray_tracing_path_depth(RT_DEPTH)
    camera = add_camera(
        env, width=width, height=height, eye=(0, -1.36, 2.64), target=(0, 0.085, 1.09), fovy=0.62
    )
    return env, arm, camera


def observe(scene, camera):
    scene.update_render()
    camera.take_picture()
    rgba = camera.get_picture("Color")
    # Pack RGB first so scaling and clipping run on a contiguous buffer.
    rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
    rgb *= 255
    np.clip(rgb, 0, 255, out=rgb)
    return rgb.astype(np.uint8)


@contextmanager
def frame_buffer(trace, *, writer=False):
    """One private RGB slot per episode. Lock only while publishing or copying pixels."""
    path = trace / "latest.rgb"
    with path.open("x+b" if writer else "rb") as f:
        if writer:
            f.truncate(FRAME_BYTES)
        access = mmap.ACCESS_WRITE if writer else mmap.ACCESS_READ
        with mmap.mmap(f.fileno(), FRAME_BYTES, access=access) as data:
            @contextmanager
            def locked():
                fcntl.flock(f, fcntl.LOCK_EX if writer else fcntl.LOCK_SH)
                try:
                    yield data
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)
            yield locked
    if writer:
        path.unlink()


def render_pair(out):
    env, arm, camera = setup()
    Image.fromarray(observe(env.scene, camera)).save(out / "start.png")

    # Render the recorded reference layout with exactly the same camera and robot pose.
    for item in json.loads((TASK / "tidy.json").read_text())["items"]:
        env.objects[item["slot"]].set_pose(sapien.Pose(np.array(item["transform"])))
    Image.fromarray(observe(env.scene, camera)).save(out / "goal.png")


def prepare_run(out):
    for name in ("work", "obs", "trace", "video"):
        (out / name).mkdir(mode=0o700)
    sandbox.check(out)


def codex_command(out):
    # Supply the local server only for this run. Keep the policy out of the simulator's filesystem.
    server = (
        f'mcp_servers.panda={{command="{ROOT}/.venv/bin/python", '
        f'args=["-B","{ROOT}/robot.py","{out}"], cwd="{out}", required=true, '
        'startup_timeout_sec=90, tool_timeout_sec=90, default_tools_approval_mode="approve"}'
    )
    return [
        "codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
        "--cd", str(out), "--sandbox", "read-only", "--disable", "shell_tool",
        "--disable", "shell_snapshot", "--disable", "goals",
        "--disable", "view_image", "--disable", "apps", "--disable", "plugins",
        "--disable", "multi_agent", "--disable", "image_generation",
        "-c", 'web_search="disabled"', "-c", 'approval_policy="never"', "-c", server,
        "--image", str(out / "obs/start.png"), "--image", str(out / "obs/goal.png"),
        "--output-last-message", str(out / "trace/result.txt"),
        "Use only the panda tools to physically rearrange the objects in the first image "
        "to match the second image. Both use the same fixed RGB camera. Use observe_goal to "
        "see the target again and get_robot_state for the current arm pose and joint limits. "
        "Coordinates are metres relative to the table centre, x right, y away, z up. "
        "Use ordered absolute waypoints in points=[[...], ...]. move_j interpolates seven "
        "joint angles in radians. move_l uses straight TCP segments with [x,y,z,qw,qx,qy,qz]. "
        "move_xyzyaw uses [x,y,z,yaw_degrees] and requires tilt_deg <= 10 on entry. "
        "Top-down yaw 0 corresponds to quat_wxyz=[0,1,0,0] with the jaws opening along y. "
        "All xyz targets in metres: |x|<=0.60, |y|<=0.35, 0.012<=z<=0.55. "
        "No automatic lift or obstacle avoidance. Specify every waypoint yourself. "
        "Only the end or a stall returns a frame. solve_ik computes angles without moving. "
        "Images are 960x720. Each movement returns the measured state and an RGB frame "
        "sampled together at or after motion completion. Check the outcome "
        "before choosing the next action. Motion completion does not guarantee a grasp. "
        "The panda run tool runs bash in your writable work directory. You can use python3 "
        "for notes and image analysis. Observations are read-only in $OBS. Use panda view_image "
        "for PNGs in work or for absolute paths under $OBS. "
        "Inspect the result with observe before finishing. Report any differences that remain. "
        "Write your public updates and final report in English.",
    ]


def collect(proc, trace):
    with (trace / "codex.jsonl").open("x", buffering=1) as log:
        for line in proc.stdout:
            row = dict(wall_ns=time.time_ns(), mono_ns=time.monotonic_ns(), event=json.loads(line))
            print(json.dumps(row, ensure_ascii=False), file=log)
            event = row["event"]
            item = event.get("item", {})
            if event["type"] == "item.started" and item.get("type") == "mcp_tool_call":
                print(f"  panda.{item['tool']}", flush=True)
            if event["type"] == "item.completed" and item.get("type") == "agent_message":
                print(item["text"], flush=True)
            if event["type"] in {"error", "turn.failed"}:
                print(event, file=sys.stderr)
    code = proc.wait()
    (trace / "exit.json").write_text(json.dumps({"wall_ns": time.time_ns(), "code": code}))
    return code


def samples(path, run):
    """Wait for the first writer without hanging if Codex fails to start MCP."""
    # Even a named pipe can block on filesystem journal writes for access times.
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOATIME)) as f:
        os.set_blocking(f.fileno(), True)
        while not select.select([f], [], [], .1)[0]:
            if run.done():
                raise RuntimeError(f"No frames produced. Codex exited with {run.result()}. See {path.parent}")
        for line in f:
            if not line.endswith("\n"):
                raise ValueError(f"Incomplete sample in {path}")
            sample = json.loads(line)
            if "error" in sample:
                raise RuntimeError(sample["error"])
            yield sample


def moved(key, previous):
    # Compare to the last render, never the previous sample, so slow motion accumulates.
    delta = np.abs(key - previous)
    return (delta[:7].sum() >= 0.00015 or delta[7:9].max() >= 0.00005
            or np.any(delta[9:] >= 0.0001))


def record(out, run, scene, camera_slot):
    import av
    env, arm, camera = scene
    dest = out / "video"
    options = {"video_track_timescale": "1000000", "movflags": "frag_keyframe+empty_moov+default_base_moof"}
    with av.open(str(dest / "scene.mp4"), "w", options=options) as movie, \
            (dest / "frames.jsonl").open("x", buffering=1) as index:
        stream = movie.add_stream("libx264", rate=CAMERA_HZ)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1_000_000)
        stream.options = dict(preset="veryfast", crf="17", tune="zerolatency", bf="0", g=str(CAMERA_HZ), threads="3")
        converter = av.video.reformatter.VideoReformatter()
        previous = activity = None
        last_render = 0
        for n, row in enumerate(samples(out / "trace/frames.pending", run)):
            if n == 0:
                zero = row["mono_ns"]
            # Playback advances on task time. Keep the real capture clocks separately.
            pts = (row["mono_ns"] - zero - row["paused_ns"] + 500) // 1000
            key = np.array(row["q"] + sum(row["poses"].values(), []))
            changed = (previous is None or row["activity"] != activity
                       or n - last_render >= CAMERA_HZ // 4 or moved(key, previous))
            if changed:
                arm.qpos = key[:9]
                for name, p in row["poses"].items():
                    env.objects[name].entity.set_pose(sapien.Pose(p[:3], p[3:]))
                rgb = observe(env.scene, camera)
                previous, activity, last_render = key, row["activity"], n
            with camera_slot() as data:
                if changed:
                    data[FRAME_HEADER.size:] = memoryview(rgb).cast("B")
                FRAME_HEADER.pack_into(data, 0, row["tick"], row["mono_ns"])
            published_ns = time.monotonic_ns()
            if changed:
                frame = converter.reformat(av.VideoFrame.from_ndarray(rgb, format="rgb24"), format=stream.pix_fmt)
            frame.pts, frame.time_base = pts, Fraction(1, 1_000_000)
            for packet in stream.encode(frame):
                movie.mux(packet)
            meta = {k: row[k] for k in ("wall_ns", "mono_ns", "tick", "paused_ns")}
            if n == 0:
                meta.update(fps=CAMERA_HZ, physics_hz=PHYSICS_HZ, rt_samples=RT_SAMPLES, rt_depth=RT_DEPTH)
            gap = round(sum(row["q"][7:]) * 1000, 3)
            print(json.dumps(dict(frame=n, pts_us=pts, gap_mm=gap, published_ns=published_ns,
                                  rendered=bool(changed), source_frame=last_render, **meta)), file=index)
        for packet in stream.encode():
            movie.mux(packet)
    if previous is None:
        raise ValueError("No camera samples recorded")
    return row["tick"]


def close_camera(trace, final_tick):
    # Codex can terminate the MCP process mid-pause before its finally block runs.
    # Only the supervisor knows when both the process and the recording have stopped.
    path = trace / "panda.jsonl"
    with path.open() as f:
        pauses = [e for e in map(json.loads, f) if e["event"].startswith("camera.")]
    if pauses and pauses[-1]["event"] == "camera.pause":
        if pauses[-1]["tick"] != final_tick:
            raise ValueError("Physics advanced past an unclosed camera pause")
        with path.open("a") as f:
            print(json.dumps(dict(event="camera.stop", source="runner", tick=final_tick,
                                  published_tick=final_tick, wall_ns=time.time_ns(),
                                  mono_ns=time.monotonic_ns())), file=f)


def run_episode(out):
    import av
    import replay
    av.codec.Codec("libx264", "w")
    for program in ("ffmpeg", "ffprobe"):
        subprocess.run([program, "-version"], stdout=subprocess.DEVNULL, check=True)
    trace = out / "trace"
    scene = setup()
    observe(scene[0].scene, scene[2])  # Warm up the recorder before starting the clock.
    cmd = codex_command(out)
    os.mkfifo(trace / "frames.pending", mode=0o600)
    (trace / "invocation.json").write_text(json.dumps(dict(start_ns=time.time_ns(), argv=cmd), indent=2))
    with frame_buffer(trace, writer=True) as camera_slot, \
            (trace / "stderr.log").open("x") as err, ThreadPoolExecutor(1) as pool, \
            subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, text=True,
                             env=dict(os.environ, TMPDIR=str(out))) as proc:
        log = pool.submit(collect, proc, trace)
        try:
            final_tick = record(out, log, scene, camera_slot)
            code = log.result()
        finally:
            if proc.poll() is None:
                proc.terminate()
    close_camera(trace, final_tick)
    (trace / "frames.pending").unlink()
    replay.build(out)
    return code


def launch_detached(out):
    """Keep a long rollout alive if its launching terminal goes away."""
    unit = f"panda-{out.name}"
    log = out / "trace/runner.log"
    env = [f"--setenv={key}" for key in ("PATH", "CODEX_HOME") if key in os.environ]
    subprocess.run([
        "systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}",
        f"--working-directory={ROOT}", f"--property=StandardOutput=append:{log}",
        "--property=StandardError=inherit", *env, sys.executable, "-uB", "-c",
        "import sys, task; from pathlib import Path; sys.exit(task.run_episode(Path(sys.argv[1])))",
        str(out),
    ], check=True)
    print(f"{unit}.service", log, sep="\n", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", action="store_true", help="Start a model run with the Panda MCP tools")
    parser.add_argument("--detach", action="store_true", help="Run Codex and recording under user systemd")
    args = parser.parse_args()
    if args.detach and not args.codex:
        parser.error("--detach requires --codex")
    out = ROOT / "output" / datetime.now().strftime("%y%m%d-%H%M%S-oi_0243")
    out.mkdir(parents=True, mode=0o700)
    if args.codex:
        prepare_run(out)
    images = out / "obs" if args.codex else out
    render_pair(images)
    print(images / "start.png", images / "goal.png", sep="\n", flush=True)
    if args.detach:
        launch_detached(out)
    elif args.codex:
        sys.exit(run_episode(out))
