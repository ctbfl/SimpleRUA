"""A SAPIEN renderer and physics process shared by the two bundled environments."""
import multiprocessing as mp

import numpy as np
import sapien

from simple_rua.environment import Event, Frame, TaskSpec

from . import physics
from .motion import TOPDOWN_DEG, XYZ_LIMITS_TEXT
from .robot import (
    CAMERA_HZ,
    GRIPPERS,
    PHYSICS_HZ,
    RT_DEPTH,
    RT_SAMPLES,
    attach,
    observe,
)


def instructions(gripper):
    geometry = ("Each pad is 0.010 m thick and the palm spans 0.178 m along the opening axis. "
                if gripper == "linear140" else "Each pad is 0.0152 m thick. ")
    return (
        "Panda with seven revolute joints. Coordinates are metres relative to the table centre, "
        "x right, y away, z up. Use ordered absolute waypoints. move_j takes seven joint radians. "
        "move_l takes [x,y,z,qw,qx,qy,qz]. move_xyzyaw takes [x,y,z,yaw_degrees] and requires "
        f"tilt_deg <= {TOPDOWN_DEG} on entry. Yaw is CCW about +z in [-180,180]. At yaw 0, top-down is "
        "quat_wxyz=[0,1,0,0] with jaws opening along y. "
        f"The {gripper} gripper takes a total gap from 0 to {GRIPPERS[gripper]} m. {geometry}"
        "Allow clearance for both fingers and the palm. All xyz targets in metres have "
        f"{XYZ_LIMITS_TEXT}. No automatic lift or obstacle avoidance. "
        "Specify every waypoint yourself. Motion completion does not guarantee a grasp."
    )


def moved(key, previous):
    # Compare to the last render so small changes accumulate.
    delta = np.abs(key - previous)
    return (delta[:7].sum() >= .00015 or delta[7:9].max() >= .00005
            or np.any(delta[9:] >= .0001))


class Panda:
    policy = None
    process = None

    def __init__(self, directory, gripper, *, camera_hz=CAMERA_HZ):
        if gripper not in GRIPPERS:
            raise ValueError(f"Expected one of {tuple(GRIPPERS)}, got {gripper!r}")
        if type(camera_hz) is not int or not 1 <= camera_hz <= PHYSICS_HZ:
            raise ValueError(f"camera_hz must be an integer from 1 to {PHYSICS_HZ}")
        self.directory, self.gripper = directory, gripper
        self.scene = self.load(directory)
        self.arm, self.camera = attach(self.scene, gripper, camera=True)
        start = observe(self.scene.scene, self.camera)
        # Only the renderer ever loads the goal poses. The worker starts from scratch.
        self.arrange_goal(self.scene)
        goal = observe(self.scene.scene, self.camera)
        self.spec = TaskSpec(directory.name, self.instruction, instructions(gripper), start,
                             camera_hz, goal, policy=self.policy,
                             metadata=dict(gripper=gripper, max_width=GRIPPERS[gripper],
                                           physics_hz=PHYSICS_HZ, camera_hz=camera_hz,
                                           rt_samples=RT_SAMPLES, rt_depth=RT_DEPTH))

    def execute(self, tool, arguments):
        self.commands.send((tool, arguments))
        if not self.commands.poll(90):
            raise TimeoutError(f"Physics did not finish {tool} in 90 s")
        result = self.commands.recv()
        if isinstance(result, Exception):
            raise result
        return result

    def stream(self, stop):
        ctx = mp.get_context("spawn")
        self.shutdown = ctx.Event()
        self.samples, output = ctx.Pipe(duplex=False)
        self.commands, worker = ctx.Pipe()
        published = ctx.Value("q", -1)
        self.process = ctx.Process(target=physics.run, daemon=True, args=(
            self.load, self.directory, self.gripper, output, published, self.shutdown, worker, self.spec.fps))
        self.process.start()
        output.close()
        worker.close()
        previous = activity = zero = last_render = None
        refresh_frames = max(1, self.spec.fps // 4)
        n = 0
        while True:
            if stop.is_set():
                self.shutdown.set()
            if not self.samples.poll(60 if zero is None else 6):
                raise TimeoutError("Panda physics stopped publishing camera samples")
            try:
                row = self.samples.recv()
            except EOFError:
                self.process.join(2)
                if not stop.is_set() or self.process.exitcode != 0:
                    raise RuntimeError(f"Panda physics stopped (exit {self.process.exitcode})") from None
                return
            if isinstance(row, Event):
                yield row
                continue
            if zero is None:
                zero = row["mono_ns"]
            state = row["state"]
            now = (row["step"], row["moving"], state["left_contact"], state["right_contact"])
            key = np.array(row["q"] + [v for pose in row["poses"].values() for v in pose])
            rgb = None
            if previous is None or now != activity or n - last_render >= refresh_frames or moved(key, previous):
                self.arm.qpos = key[:9]
                for name, p in row["poses"].items():
                    self.scene.objects[name].entity.set_pose(sapien.Pose(p[:3], p[3:]))
                rgb = observe(self.scene.scene, self.camera)
                previous, activity, last_render = key, now, n
            seconds = (row["mono_ns"] - zero - row["paused_ns"]) / 1e9
            evaluation = self.evaluate(row, seconds)
            published.value = row["tick"]
            yield Frame(row["tick"], rgb, state, evaluation, row["step"], row["moving"],
                        row["paused_ns"], row["wall_ns"], row["mono_ns"], gripper_gap_m=state["width"])
            n += 1

    def close(self):
        if self.process is None:
            return
        self.shutdown.set()
        self.process.join(2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.samples.close()
        self.commands.close()
        self.process.close()
        self.process = None
