"""A SAPIEN renderer and physics process shared by the two bundled environments."""
import multiprocessing as mp

import numpy as np
import sapien

from simple_rua.environment import Event, Frame, TaskSpec

from . import physics
from .motion import MAX_ABS_X, MAX_ABS_Y, MAX_Z, MIN_Z, TOPDOWN_DEG
from .robot import (
    CAMERA_HZ,
    CONTACT_OFFSET_M,
    GRIPPERS,
    LINEAR140_PAD_SIZE,
    PHYSICS_HZ,
    RT_DEPTH,
    RT_SAMPLES,
    attach,
    observe,
)


def robot_spec(arm, gripper):
    hand = dict(type=gripper, width_limits=[0, GRIPPERS[gripper]], finger_thickness=.0152)
    if gripper == "linear140":
        touch_z = LINEAR140_PAD_SIZE / 2
        hand.update(
            finger_thickness=.010, palm_width=.178,
            tcp="xyz tracks the TCP fixed to the hand. With symmetric opening along local ±y, "
                "the TCP is midway between the centers of the two inner pad faces "
                f"({LINEAR140_PAD_SIZE * 1000:g} mm square). With local +z straight down, the pad bottoms "
                f"are flush with the table at TCP z={touch_z:g} m. The lowest Cartesian target "
                f"z={MIN_Z:g} m leaves {MIN_Z - touch_z:g} m of geometric clearance.",
        )
    return dict(
        robot="Panda",
        description="Metres from table centre, x right, y away, z up. Joint angles in radians. "
                    "width is the measured total finger gap. Allow clearance for fingers and palm. "
                    "Yaw is CCW about +z in degrees [-180,180]. At zero, quat_wxyz=[0,1,0,0], jaws open along y. "
                    f"yaw_deg is provided when move_xyzyaw can start (within {TOPDOWN_DEG}° of top-down). "
                    "Specify every waypoint. No automatic lift or obstacle avoidance. Check grasps visually. "
                    f"Arm motion stalls at {physics.WRIST_LIMIT_N:g} N wrist load and retraces the last "
                    f"{physics.BACKTRACK_TICKS / PHYSICS_HZ:g} s once.",
        joint_limits=arm.qlimits[:7].astype(float).round(7).tolist(),
        gripper=hand,
        workspace=dict(x=[-MAX_ABS_X, MAX_ABS_X], y=[-MAX_ABS_Y, MAX_ABS_Y], z=[MIN_Z, MAX_Z]),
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
        contact_physics = dict(solver="tgs" if self.scene.scene.physx_system.config.enable_tgs else "pgs",
                               position_iterations=self.arm.solver_position_iterations,
                               contact_offset_m=CONTACT_OFFSET_M, wrist_limit_n=physics.WRIST_LIMIT_N,
                               backtrack_ticks=physics.BACKTRACK_TICKS)
        self.spec = TaskSpec(directory.name, self.instruction, robot_spec(self.arm, gripper), start,
                             camera_hz, goal, policy=self.policy,
                             metadata=dict(gripper=gripper, max_width=GRIPPERS[gripper],
                                           physics_hz=PHYSICS_HZ, camera_hz=camera_hz,
                                           contact_physics=contact_physics,
                                           rt_samples=RT_SAMPLES, rt_depth=RT_DEPTH))

    def validate_actions(self, actions):
        self.execute("validate_actions", {"actions": actions})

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
            public = {k: state[k] for k in ("joints", "xyz", "quat_wxyz", "width", "yaw_deg") if k in state}
            yield Frame(row["tick"], rgb, public, evaluation, row["step"], row["moving"],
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
