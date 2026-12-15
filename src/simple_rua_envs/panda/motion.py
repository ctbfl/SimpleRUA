"""Robot kinematics and path planning, independent of MCP."""
import numpy as np
import sapien

from .robot import PHYSICS_HZ

TOPDOWN_DEG = 10
# Cartesian targets in the table frame, in metres. Shared by both Panda scenes.
MAX_ABS_X, MAX_ABS_Y = 0.60, 0.35
MIN_Z, MAX_Z = 0.012, 0.55
XYZ_LIMITS_TEXT = f"|x|<={MAX_ABS_X:.2f}, |y|<={MAX_ABS_Y:.2f}, {MIN_Z}<=z<={MAX_Z}"
JOINT_SPEED = np.array([2.175]*4 + [2.61]*3)  # rad/s, from panda_v3.urdf


def tilt_deg(pose):
    """Angle between the TCP approach axis (+Z) and the downward table normal."""
    return float(np.degrees(np.arccos(np.clip(-pose.to_transformation_matrix()[2, 2], -1, 1))))


def timed_segment(knots):
    # Cubic ease-in/out has peak slope 1.5 and peak acceleration 6.
    slope = np.max(np.abs(np.diff(knots, axis=0)), axis=0) * (len(knots)-1)
    seconds = max(1.5 * np.max(slope / JOINT_SPEED), np.sqrt(6 * slope.max() / 10))
    n = max(2, int(np.ceil(seconds * PHYSICS_HZ)))
    t = np.arange(1, n+1) / n
    u = t*t*(3 - 2*t) * (len(knots)-1)
    i = np.minimum(u.astype(int), len(knots)-2)
    return knots[i] + (u-i)[:, None] * (knots[i+1] - knots[i])


class MotionPlanner:
    def __init__(self, arm, tcp, origin):
        self.model = arm.create_pinocchio_model()
        self.tip = tcp.index
        self.limits = arm.qlimits[:7].astype(float).round(7)
        self.origin = origin

    def tcp_goal(self, point):
        x, y, z = point[:3]
        if not (abs(x) <= MAX_ABS_X and abs(y) <= MAX_ABS_Y and MIN_Z <= z <= MAX_Z):
            raise ValueError(f"Expected {XYZ_LIMITS_TEXT} metres")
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
        return sapien.Pose(self.origin + [x, y, z], quat)

    def pose_ik(self, pose, initial):
        q, ok, _ = self.model.compute_inverse_kinematics(
            self.tip, pose, initial_qpos=initial, active_qmask=[1]*7 + [0, 0],
            eps=1e-5, max_iterations=100, dt=.9,
        )
        if ok and np.all((self.limits[:, 0] <= q[:7]) & (q[:7] <= self.limits[:, 1])):
            return q

    def cartesian_knots(self, initial, begin, end, index, alternate=False):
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
        for i, (p, quat) in enumerate(zip(positions, quats, strict=True), 1):
            q = self.pose_ik(sapien.Pose(p, quat), q)
            if q is None or np.max(np.abs(q[:7] - knots[i-1])) > .12:
                # Close to 180°, tracking error can select the wrist-limited arc.
                if not alternate and 2*angle >= np.deg2rad(179):
                    return self.cartesian_knots(initial, begin, end, index, alternate=True)
                raise ValueError(f"No continuous IK to point {index} at {i/n:.1%}. No motion submitted.")
            knots[i] = q[:7]
        return knots

    def plan(self, tool, points, current, pose, base):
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
                invalid = (goal < self.limits[:, 0]) | (goal > self.limits[:, 1])
                if invalid.any():
                    raise ValueError(f"Point {index}: J{invalid.argmax()+1} outside joint limits")
                knots = np.stack([q[:7], goal])
            else:
                end = inv * self.tcp_goal(point)
                knots = self.cartesian_knots(q, start, end, index)
                start = end
            segments.append(timed_segment(knots))
            q[:7] = knots[-1]
        return np.concatenate(segments), np.cumsum([len(s) for s in segments]).tolist()
