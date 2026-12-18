"""Panda control and the real-time physics loop in a dedicated worker."""
import threading
import time
from collections import deque

import numpy as np

from simple_rua.environment import Event, MotionResult

from .motion import TOPDOWN_DEG, MotionPlanner, tilt_deg, timed_segment
from .robot import ARM_DAMPING, CAMERA_HZ, GRIPPERS, HOME, PHYSICS_HZ, attach

FINGER_SPEED = .2
WRIST_LIMIT_N = 50.
BACKTRACK_TICKS = PHYSICS_HZ // 10
MAX_PENDING = 3
CAMERA_TIMEOUT_NS = 5_000_000_000


def deadlines(tick, frame, physics_hz=PHYSICS_HZ, camera_hz=CAMERA_HZ):
    return ((tick + 1) * 1_000_000_000 // physics_hz, frame * 1_000_000_000 // camera_hz)


class Physics:
    def __init__(self, env, gripper, output, published, stop):
        self.env, self.gripper = env, gripper
        self.arm, _ = attach(env, gripper, camera=False)
        self.tcp = self.arm.find_link_by_name("panda_hand_tcp")
        self.hand = self.arm.find_link_by_name("panda_hand")
        self.sensor = self.hand.joint.pose_in_child
        # The hand is the root of the gripper and camera subtree.
        mass = sum(link.mass for link in self.arm.links[self.hand.index:])
        self.weight = mass * env.scene.physx_system.config.gravity
        self.history = np.empty((BACKTRACK_TICKS, 7), dtype=np.float32)
        self.origin = np.array([0, 0, env.table["height"]])
        self.planner = MotionPlanner(self.arm, self.tcp, self.origin)
        self.tick = self.step = 0
        self.job = None
        self.lock = threading.Condition()
        self.pending = deque()
        self.output, self.published, self.stop = output, published, stop

    def mark(self, event, **data):
        row = Event(event, self.tick, data)
        self.output.send(row)
        return row.mono_ns

    def measure(self):
        pose, q = self.tcp.entity_pose, self.arm.qpos
        # Ignore nearby pairs without a contact impulse.
        touching = {b.entity.name for c in self.env.scene.get_contacts()
                    if any(p.impulse @ p.impulse > 1e-12 for p in c.points) for b in c.bodies}
        state = dict(xyz=(pose.p - self.origin).round(5).tolist(),
                     quat_wxyz=pose.q.astype(float).round(7).tolist(),
                     joints=q[:7].astype(float).round(7).tolist(),
                     width=round(float(q[7:].sum()), 5),
                     left_contact="panda_leftfinger" in touching,
                     right_contact="panda_rightfinger" in touching)
        if tilt_deg(pose) <= TOPDOWN_DEG:
            axis = pose.to_transformation_matrix()[:2, 0]
            state["yaw_deg"] = round(float(np.degrees(np.arctan2(axis[1], axis[0]))), 2)
        return state

    def solve_ik(self, x, y, z, yaw=None, quat_wxyz=None):
        if (yaw is None) == (quat_wxyz is None) or (quat_wxyz is not None and len(quat_wxyz) != 4):
            raise ValueError("Provide either yaw or a four-component quat_wxyz")
        goal = self.planner.tcp_goal([x, y, z, yaw] if yaw is not None else [x, y, z, *quat_wxyz])
        with self.lock:
            current, base = self.arm.qpos.copy(), self.arm.pose
        seed = HOME.copy()
        seed[7:] = current[7:]
        seed[0] = np.arctan2(x - base.p[0], base.p[1] - y)
        if yaw is not None:
            seed[6] = (seed[0] - np.pi/4 - np.deg2rad(yaw) + np.pi) % (2*np.pi) - np.pi
        for initial in (current, seed):
            q = self.planner.pose_ik(base.inv() * goal, initial)
            if q is not None:
                return {"joints": q[:7].round(7).tolist()}
        raise ValueError("No valid IK for the requested pose. Try a different orientation or position.")

    def plan(self, tool, args, current, pose, base):
        if tool == "gripper":
            width = args["width"]
            if not 0 <= width <= GRIPPERS[self.gripper]:
                raise ValueError(f"Expected a gap in [0, {GRIPPERS[self.gripper]}] m for {self.gripper}")
            points = [[width]]
            delta = width / 2 - current[7:]
            n = max(100, int(np.ceil(1.5 * np.max(np.abs(delta)) * PHYSICS_HZ / FINGER_SPEED)))
            t = np.arange(1, n+1)[:, None] / n
            path = current[7:] + delta * t*t*(3-2*t)
            return points, path, [len(path)]
        points = args["points"]
        path, ends = self.planner.plan(tool, points, current, pose, base)
        return points, path, ends

    def validate_actions(self, actions):
        # Predict each endpoint without touching the live robot. drive() replans
        # from measurements because contacts can change the actual endpoint.
        with self.lock:
            q, pose, base = self.arm.qpos.copy(), self.tcp.entity_pose, self.arm.pose
        seconds = 0.
        for index, action in enumerate(actions, 1):
            tool = action["tool"]
            try:
                _, path, _ = self.plan(tool, action, q, pose, base)
            except ValueError as exc:
                raise ValueError(f"Action {index} ({tool}) rejected before execution. {exc}") from exc
            seconds += (len(path) + 75) / PHYSICS_HZ
            if seconds >= 89:
                raise ValueError("Sequence exceeds the 90 s tool timeout. Split the actions.")
            if tool == "gripper":
                q[7:] = path[-1]
            else:
                q[:7] = path[-1]
                self.planner.model.compute_forward_kinematics(q)
                pose = base * self.planner.model.get_link_pose(self.planner.tip)

    def arm_velocity_targets(self, path, ends, current):
        """Add inertial feedforward through the existing torque-limited PD drives."""
        velocity = np.diff(path, axis=0, prepend=current[None, :7]) * PHYSICS_HZ
        velocity[np.array(ends)-1] = 0
        acceleration = np.diff(velocity, axis=0, prepend=np.zeros((1, 7))) * PHYSICS_HZ
        q = current.copy()
        for ref, a, v in zip(path, acceleration, velocity, strict=True):
            q[:7] = ref
            mass = self.planner.model.compute_generalized_mass_matrix(q)
            # A velocity bias of tau / Kd adds tau = M(q) @ qdd before saturation.
            v += mass[:7, :7] @ a / ARM_DAMPING
        return velocity

    def drive(self, tool, args):
        with self.lock:
            if self.job is not None:
                raise RuntimeError("Motion already in progress")
            current, pose, base = self.arm.qpos.copy(), self.tcp.entity_pose, self.arm.pose
        begin = time.monotonic_ns()
        points, path, ends = self.plan(tool, args, current, pose, base)
        if tool == "gripper":
            joints, velocity = self.arm.active_joints[7:], np.zeros_like(path)
        else:
            joints = self.arm.active_joints[:7]
            velocity = self.arm_velocity_targets(path, ends, current)
        plan_ms = (time.monotonic_ns() - begin) / 1e6
        if len(path) / PHYSICS_HZ >= 89:
            raise ValueError("Trajectory exceeds the 90 s tool timeout. Split the waypoint list.")
        with self.lock:
            if self.stop.is_set():
                raise RuntimeError("Physics clock stopped")
            if tool == "move_xyzyaw" and tilt_deg(self.tcp.entity_pose) > TOPDOWN_DEG:
                raise ValueError("TCP left the top-down range during planning. No motion submitted.")
            if np.max(np.abs(self.arm.qpos[:7] - current[:7])) > .01:
                raise RuntimeError("Arm moved during planning. Check the state and retry.")
            self.step += 1
            self.job = req = dict(start=self.tick, path=path, velocity=velocity, ends=ends,
                                  index=0, joints=joints, tool=tool)
            self.mark("motion.begin", step=self.step, tool=tool, points=points, end_offsets=ends,
                      plan_ms=round(plan_ms, 4))
            self.lock.wait_for(lambda: "result" in req or self.stop.is_set(),
                               timeout=30 + len(path) / PHYSICS_HZ)
            if "result" not in req:
                raise TimeoutError(f"Physics clock stopped during motion {self.step} at tick {self.tick}")
            return req["result"]

    def commands(self, connection):
        """Serialize planning. The clock runs even when no client is connected."""
        try:
            while not self.stop.is_set():
                if not connection.poll(.1):
                    continue
                tool, args = connection.recv()
                try:
                    if tool == "get_robot_state":
                        with self.lock:
                            result = self.measure()
                    elif tool == "solve_ik":
                        result = self.solve_ik(**args)
                    elif tool == "validate_actions":
                        result = self.validate_actions(**args)
                    else:
                        result = self.drive(tool, args)
                except (ValueError, RuntimeError, TimeoutError) as error:
                    connection.send(error)
                else:
                    connection.send(result)
        finally:
            self.stop.set()

    def wrist_force(self):
        # PhysX reports the supporting reaction in the incoming joint frame.
        reading = self.arm.get_link_incoming_joint_forces()[self.hand.index, :3]
        rotation = (self.hand.entity_pose * self.sensor).to_transformation_matrix()[:3, :3]
        return float(np.linalg.norm(rotation @ reading + self.weight))

    def backtrack(self, force, elapsed):
        job = self.job
        q = self.arm.qpos[:7]
        error = np.max(np.abs(q - job["path"][min(elapsed, len(job["path"]))-1]))
        n = min(self.tick, BACKTRACK_TICKS)
        indices = (self.tick - 1 - np.arange(n)) % BACKTRACK_TICKS
        # Replay measured joints in reverse, easing in and out within velocity limits.
        path = timed_segment(np.vstack((q, self.history[indices])))
        velocity = np.diff(path, axis=0, prepend=q[None, :]) * PHYSICS_HZ
        velocity[-1] = 0
        interrupted = job["index"] + 1
        self.mark("motion.backtrack", step=self.step, waypoint=interrupted, force_n=force,
                  joint_error_rad=float(error), source_tick=self.tick-n, target=path[-1].tolist(),
                  duration_ticks=len(path))
        job.update(start=self.tick, path=path, velocity=velocity, ends=[len(path)], index=0,
                   interrupted=interrupted, detail=f"Wrist force {force:.1f} N reached the {WRIST_LIMIT_N:g} N "
                   f"limit. Commanded one retreat to the pose from {1000*n/PHYSICS_HZ:g} ms earlier")

    def waypoint(self, elapsed):
        job, arm = self.job, self.arm
        i = job["index"]
        end = job["ends"][i]
        final = i + 1 == len(job["ends"])
        gripping = job["tool"] == "gripper"
        error = 0 if gripping else np.max(np.abs(arm.qpos[:7] - job["path"][end-1]))
        if final and elapsed-end < 75:
            if gripping or error > .01 or np.max(np.abs(arm.qvel[:7])) > .04:
                return
        motion = "completed" if "interrupted" not in job and error <= .06 else "stalled"
        waypoint = job.get("interrupted", i+1)
        measured = self.measure()
        self.mark("motion.waypoint", step=self.step, index=waypoint, measured=measured, motion=motion)
        if motion == "stalled":
            for joint, value in zip(job["joints"], arm.qpos[:7], strict=True):
                joint.set_drive_target(value)
                joint.set_drive_velocity_target(0)
        elif not final:
            job["index"] += 1
            return
        job["result"] = MotionResult(self.step, self.tick, motion, waypoint, job.get("detail", ""))
        self.mark("motion.end", step=self.step, motion=motion, measured=measured)
        self.job = None
        self.lock.notify_all()

    def sample(self, paused_ns):
        now = time.monotonic_ns()
        state = self.measure()
        self.output.send(dict(wall_ns=time.time_ns(), mono_ns=now, tick=self.tick,
                              paused_ns=paused_ns, q=self.arm.qpos.tolist(), state=state,
                              step=self.step, moving=self.job is not None,
                              poses={k: obj.entity.pose.p.tolist() + obj.entity.pose.q.tolist()
                                     for k, obj in self.env.objects.items()}))
        self.pending.append(self.tick)
        return now

    def drain(self):
        published = self.published.value
        while self.pending and self.pending[0] <= published:
            self.pending.popleft()
        if len(self.pending) < MAX_PENDING:
            return 0
        begin = self.mark("camera.pause", pending=len(self.pending), published_tick=published)
        while self.published.value < self.tick:
            if self.stop.wait(.002):
                return self.mark("camera.stop", published_tick=self.published.value) - begin
            if time.monotonic_ns() - begin >= CAMERA_TIMEOUT_NS:
                self.mark("camera.timeout")
                raise TimeoutError(f"Camera failed to drain at tick {self.tick}")
        return self.mark("camera.resume", published_tick=self.published.value) - begin

    def advance(self):
        self.history[self.tick % BACKTRACK_TICKS] = self.arm.qpos[:7]
        job = self.job
        if job:
            elapsed = self.tick + 1 - job["start"]
            if elapsed <= len(job["path"]):
                pos, vel = job["path"][elapsed-1], job["velocity"][elapsed-1]
                for joint, p, v in zip(job["joints"], pos, vel, strict=True):
                    joint.set_drive_target(p)
                    joint.set_drive_velocity_target(v)
        self.arm.qf = self.arm.compute_passive_force()
        self.env.scene.step()
        self.tick += 1
        if not job:
            return
        if elapsed == len(job["path"]) and job["tool"] != "gripper":
            # The final braking torque applies for one tick only.
            for joint in job["joints"]:
                joint.set_drive_velocity_target(0.)
        if job["tool"] != "gripper" and "interrupted" not in job:
            force = self.wrist_force()
            if force >= WRIST_LIMIT_N:
                self.backtrack(force, elapsed)
                return
        if elapsed >= job["ends"][job["index"]]:
            self.waypoint(elapsed)

    def clock(self, camera_hz):
        paused_ns, frame = 0, 1
        start = self.sample(0)
        while not self.stop.is_set():
            step_ns, sample_ns = deadlines(self.tick, frame, camera_hz=camera_hz)
            delay = (start + paused_ns + min(step_ns, sample_ns) - time.monotonic_ns()) / 1e9
            if delay > 0 and self.stop.wait(delay):
                return
            with self.lock:
                if sample_ns < step_ns:
                    self.sample(paused_ns)
                    frame += 1
                    paused_ns += self.drain()
                    continue
                self.advance()


def run(load, directory, gripper, output, published, stop, commands, camera_hz):
    physics = Physics(load(directory), gripper, output, published, stop)
    worker = threading.Thread(target=physics.commands, args=(commands,), daemon=True)
    worker.start()
    try:
        physics.clock(camera_hz)
    finally:
        stop.set()
        with physics.lock:
            physics.lock.notify_all()
        worker.join(timeout=1)
