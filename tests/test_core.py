import hashlib
import json
import os
import subprocess
import sys
import unittest

from simple_rua.recording.clock import task_clock
from simple_rua_envs import ASSETS, BUNDLED, DATA, TASKS
from simple_rua_envs.pick_place.score import CubeScore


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
    def test_gripper_motion_and_render(self):
        import numpy as np

        from simple_rua_envs import builtin
        from simple_rua_envs.panda.motion import MotionPlanner
        from simple_rua_envs.panda.physics import deadlines
        from simple_rua_envs.panda.robot import GRIPPERS
        self.assertEqual(deadlines(249, 60), (10**9, 10**9))
        for task in BUNDLED:
            poses = []
            for grip, width in GRIPPERS.items():
                env = builtin(None, task)[1](task, gripper=grip)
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
