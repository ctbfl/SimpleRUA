import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote
from urllib.request import urlopen

from simple_rua.recording.clock import task_clock
from simple_rua_envs import ASSETS, BUNDLED, DATA, TASKS
from simple_rua_envs.pick_place.score import CubeScore


async def pick_in_sequence(call, update):
    reach = dict(tool="move_xyzyaw", points=[[-.13, .04, .23, 0], [-.13, .04, .021, 0]])
    for invalid in (dict(tool="gripper", width=1), dict(tool="move_j", points=[[0]*7])):
        try:
            await call("execute", actions=[reach, invalid])
        except RuntimeError as exc:
            if "Action 2" not in str(exc):
                raise
        else:
            raise AssertionError("Invalid second primitive accepted")
    await call("gripper", width=.075)
    await call("execute", actions=[reach, dict(tool="gripper", width=.018)])
    await call("execute", actions=[
        dict(tool="move_xyzyaw", points=[[-.13, .04, .18, 0], [.13, .04, .18, 0], [.13, .04, .023, 0]]),
        dict(tool="gripper", width=.075),
        dict(tool="move_l", points=[[.13, .04, .23, 0, 1, 0, 0]]),
    ])


class CoreTests(unittest.TestCase):
    def test_core_imports_without_any_environment(self):
        subprocess.run([sys.executable, "-B", "-c", """
import sys
from simple_rua import runner, cli, environment
from simple_rua.replay import server, export
assert not {'sapien', 'cv2', 'simple_rua_envs', 'mcp', 'av', 'numpy'} & sys.modules.keys()
"""], check=True)

    def test_assets_in_install(self):
        for row in (ASSETS / "SHA256SUMS").read_text().splitlines():
            digest, name = row.split("  ", 1)
            self.assertEqual(hashlib.sha256((DATA / name).read_bytes()).hexdigest(), digest, name)
        objects = json.loads((ASSETS / "objects.json").read_text())
        for task in BUNDLED[1:]:
            layouts = [json.loads((TASKS / task / f"{name}.json").read_text()) for name in ("messy", "tidy")]
            slots = [{o["slot"]: o["asset_id"] for o in layout["items"]} for layout in layouts]
            self.assertEqual(*slots)
            for key in slots[0].values():
                for field in ("visual", "collision"):
                    self.assertTrue((ASSETS / objects[key][field]).is_file())

    def test_clock(self):
        events = [dict(event="camera.pause", mono_ns=300, wall_ns=300, tick=2, pending=3),
                  dict(event="camera.resume", mono_ns=900, wall_ns=900, tick=2)]
        clock, pauses = task_clock(events, 100)
        self.assertEqual([clock(i) for i in (200, 300, 700, 900, 950)], [100, 200, 200, 200, 250])
        self.assertEqual(len(pauses), 1)
        with self.assertRaises(ValueError):
            task_clock(events[:1], 100)

    def test_pauses_are_not_specific_to_camera_queues(self):
        def event(kind, t, **data):
            return dict(event=kind, source="environment", tick=1, mono_ns=t, wall_ns=t, data=data)

        events = [event("operator.pause", 300, reason="Calibration"), event("operator.resume", 900),
                  event("camera.pause", 950), event("camera.resume", 1000)]
        clock, pauses = task_clock(events, 100)
        self.assertEqual([clock(i) for i in (300, 800, 900, 950, 1050)], [200, 200, 200, 250, 300])
        self.assertEqual([p["kind"] for p in pauses], ["operator", "camera"])
        self.assertEqual(pauses[0]["reason"], "Calibration")
        with self.assertRaises(ValueError):
            task_clock([events[0], events[-1]], 100)
        with self.assertRaises(ValueError):
            task_clock(events[:1], 100)

    def test_web_viewer_can_open_a_unicode_run_without_an_export(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "中文任务"
            replay = run / "video/replay"
            replay.mkdir(parents=True)
            (replay / "index.json").write_text('{"complete":true}')
            cmd = [sys.executable, "-B", "-m", "simple_rua.cli", "replay", "--root", folder, "--port", "0"]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as server:
                try:
                    base = server.stdout.readline().strip()
                    with urlopen(base + "runs", timeout=5) as response:
                        self.assertEqual(json.load(response), [run.name])
                    with urlopen(base + quote(run.name) + "/index.json", timeout=5) as response:
                        self.assertTrue(json.load(response)["complete"])
                finally:
                    server.terminate()

    def test_success_requires_lift_release_and_settling(self):
        spec = json.loads((TASKS / "toy_pick_place/task.json").read_text())
        scorer = CubeScore(spec)

        def update(time, dz=0, touching=False):
            pose = [*spec["goal_xy"], scorer.floor + dz]
            state = dict(width=.08, left_contact=touching, right_contact=False)
            return scorer.update(dict(poses={"cube": pose}, state=state), time).success

        self.assertFalse(update(0))
        self.assertFalse(update(1))
        self.assertFalse(update(2, .05, True))
        self.assertFalse(update(3, touching=True))
        self.assertFalse(update(4))
        self.assertFalse(update(4.49))
        self.assertTrue(update(4.5))
        self.assertFalse(update(5, .02))


@unittest.skipUnless(os.environ.get("SIMPLE_RUA_GPU_TESTS") == "1", "requires a GPU and simulator")
class SimulationTests(unittest.TestCase):
    def test_recorded_descents_track_and_hold_above_table(self):
        from types import SimpleNamespace
        import numpy as np
        from simple_rua_envs.panda.physics import Physics
        from simple_rua_envs.panda.robot import DEFAULT_GRIPPER
        from simple_rua_envs.pick_place.env import PickPlace

        # Recorded starts and waypoints from oi_0610 step 7 and oi_0238 step 46.
        cases = [
            ([.69327, -.6571693, -.335866, -2.7322862, -.2329315, 2.0902064, -.2457326], .13992,
             [[.2466, -.1654, z, 53.2] for z in (.30, .08, .013)]),
            ([.6867153, -.3954108, -.0034977, -2.0032973, -.0015955, 1.6010964, .7849916], .12001,
             [[.377, .002, z, 49.] for z in (.194, .05)]),
        ]
        for joints, width, points in cases:
            with self.subTest(target=points[-1]):
                scene = PickPlace.load(TASKS / "toy_pick_place")
                events, heights = [], []
                robot = Physics(scene, DEFAULT_GRIPPER, SimpleNamespace(send=events.append), None, threading.Event())
                robot.arm.qpos = np.r_[joints, width / 2, width / 2]
                for joint, value in zip(robot.arm.active_joints, robot.arm.qpos, strict=True):
                    joint.set_drive_target(value)

                def advance_until(done, timeout):
                    for _ in range(len(robot.job["path"]) + 300):
                        if done():
                            return True
                        robot.advance()
                        heights.append(robot.tcp.entity_pose.p[2] - robot.origin[2])
                    self.fail("Motion did not complete")

                with patch.object(robot.lock, "wait_for", advance_until):
                    result = robot.drive("move_xyzyaw", dict(points=points))
                self.assertEqual(result.motion, "completed")
                actual = [e.data["measured"]["xyz"] for e in events if e.kind == "motion.waypoint"]
                for xyz, target in zip(actual, points, strict=True):
                    self.assertLess(np.linalg.norm(np.subtract(xyz, target[:3])), .001)
                self.assertGreater(min(heights), points[-1][2] - .0005)
                for _ in range(50):
                    robot.advance()
                held = robot.tcp.entity_pose.p - robot.origin
                self.assertLess(np.linalg.norm(held - points[-1][:3]), .001)

    def test_panda_retraces_measured_joints_once_at_the_wrist_limit(self):
        from types import SimpleNamespace
        import numpy as np
        from simple_rua_envs.panda.physics import Physics
        from simple_rua_envs.panda.robot import DEFAULT_GRIPPER
        from simple_rua_envs.pick_place.env import PickPlace

        scene = PickPlace.load(TASKS / "toy_pick_place")
        published = SimpleNamespace(value=-1)
        retreats, measured = [], []

        def receive(row):
            if isinstance(row, dict):
                published.value = row["tick"]
            elif row.kind == "motion.backtrack":
                retreats.append(row)

        stop = threading.Event()
        robot = Physics(scene, DEFAULT_GRIPPER, SimpleNamespace(send=receive), published, stop)
        system = scene.scene.physx_system
        self.assertFalse(system.config.enable_tgs)
        self.assertEqual(robot.arm.solver_position_iterations, 255)
        for body in [*robot.arm.links, *system.rigid_dynamic_components]:
            for shape in body.collision_shapes:
                self.assertAlmostEqual(shape.contact_offset, .002)

        def load():
            measured.append(robot.arm.qpos[:7].copy())
            return 49.99 if len(measured) < 40 else 50.

        worker = threading.Thread(target=robot.clock, args=(30,), daemon=True)
        worker.start()
        try:
            with patch.object(robot, "wrist_force", load):
                result = robot.drive("move_xyzyaw", dict(points=[[.14, .20, .25, 20]]))
        finally:
            stop.set()
            worker.join(3)
        self.assertEqual(result.motion, "stalled")
        self.assertIn("50 N", result.detail)
        self.assertEqual(len(measured), 40)
        self.assertEqual(len(retreats), 1)
        event = retreats[0]
        self.assertEqual(event.tick - event.data["source_tick"], 25)
        np.testing.assert_allclose(event.data["target"], measured[14], atol=1e-7)

    def test_top_down_yaw_and_preflight_use_the_same_tilt_limit(self):
        from simple_rua_envs.panda.physics import Physics
        from simple_rua_envs.panda.robot import DEFAULT_GRIPPER
        from simple_rua_envs.pick_place.env import PickPlace

        robot = Physics(PickPlace.load(TASKS / "toy_pick_place"), DEFAULT_GRIPPER, None, None, None)
        tilted = robot.arm.qpos.copy()
        tilted[5] -= .4
        with self.assertRaisesRegex(ValueError, "Action 2 .*tilt"):
            robot.validate_actions([
                dict(tool="move_j", points=[tilted[:7].tolist()]),
                dict(tool="move_xyzyaw", points=[[0, 0, .15, 0]]),
            ])
        self.assertIn("yaw_deg", robot.measure())
        robot.arm.qpos = tilted
        self.assertNotIn("yaw_deg", robot.measure())

    def test_sequence_preflight_feedback_and_replay(self):
        from simple_rua.runner import run_episode
        from simple_rua_envs.pick_place.env import make

        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)):
                root = run_episode(make(), output=folder, policy=__name__ + ":pick_in_sequence")
            data = json.loads((root / "video/replay/index.json").read_text())
            self.assertTrue(data["result"]["success"])
            self.assertEqual([c.get("steps") for c in data["calls"]], [None, None, None, [2, 3], [4, 5, 6]])
            self.assertEqual([m["name"] for m in data["motions"]],
                             ["gripper", "move_xyzyaw", "gripper", "move_xyzyaw", "gripper", "move_l"])
            self.assertEqual([v["file"] for v in data["views"]],
                             ["start.png", "step-001.png", "step-003.png", "step-006.png"])
            manifest = json.loads((root / "trace/invocation.json").read_text())
            self.assertEqual(set(manifest["initial_observation"]["state"]),
                             {"joints", "xyz", "quat_wxyz", "width", "yaw_deg"})
            self.assertEqual(len(manifest["robot"]["joint_limits"]), 7)

    def test_camera_rate_does_not_change_physics(self):
        from simple_rua.environment import Frame
        from simple_rua_envs.pick_place.env import make

        for invalid in (0, 30.5, True, 251):
            with self.assertRaisesRegex(ValueError, "camera_hz"):
                make(camera_hz=invalid)

        for config, hz in (({}, 30), ({"camera_hz": 60}, 60)):
            with self.subTest(hz=hz):
                env = make(**config)
                stop = threading.Event()
                ticks = []
                try:
                    self.assertEqual(env.spec.fps, hz)
                    self.assertAlmostEqual(env.scene.scene.get_timestep(), 1 / 250)
                    for row in env.stream(stop):
                        if isinstance(row, Frame):
                            ticks.append(row.tick)
                            if len(ticks) == 7:
                                stop.set()
                finally:
                    env.close()
                self.assertEqual(ticks[:7], [i * 250 // hz for i in range(7)])

    def test_gripper_motion_and_render(self):
        import numpy as np

        from simple_rua_envs import builtin
        from simple_rua_envs.panda.motion import MotionPlanner
        from simple_rua_envs.panda.physics import deadlines
        from simple_rua_envs.panda.robot import GRIPPERS
        self.assertEqual(deadlines(249, 30), (10**9, 10**9))
        self.assertEqual(deadlines(249, 60, camera_hz=60), (10**9, 10**9))
        for task in BUNDLED:
            poses = []
            for grip, width in GRIPPERS.items():
                env = builtin(None, task)[1](task, gripper=grip)
                self.assertEqual(env.spec.fps, 30)
                arm = env.arm
                self.assertEqual(env.spec.start.shape, (720, 960, 3))
                self.assertFalse(np.array_equal(env.spec.start, env.spec.goal))
                if task.startswith("oi_"):
                    self.assertIsNone(env.evaluate({}, 0).success)
                self.assertAlmostEqual(sum(arm.qpos[7:]), width, places=6)
                tcp = arm.find_link_by_name("panda_hand_tcp")
                poses.append(tcp.entity_pose.to_transformation_matrix())
                planner = MotionPlanner(arm, tcp, np.array([0., 0., env.scene.table["height"]]))
                args = (arm.qpos, tcp.entity_pose, arm.pose)
                path, ends = planner.plan("move_xyzyaw", [[.1, .04, .23, 0]], *args)
                self.assertEqual(ends, [len(path)])
                with self.assertRaisesRegex(ValueError, "Point 2"):
                    planner.plan("move_j", [arm.qpos[:7].tolist(), [0]*7], *args)
                env.close()
            np.testing.assert_allclose(*poses, atol=1e-6)
