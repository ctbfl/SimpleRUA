"""A single cube on a table, with a release and settling test."""
import json
from types import SimpleNamespace

import sapien

from .. import TASKS
from ..panda.environment import Panda
from ..panda.robot import CAMERA_HZ, DEFAULT_GRIPPER, PHYSICS_HZ
from ..panda.scene import SceneObject, create_scene, create_table
from .score import CubeScore


def toy_pose(spec, key):
    z = spec["table"]["height"] + spec["size"] / 2
    return sapien.Pose([*spec[key], z])


class PickPlace(Panda):
    instruction = "Lift the red cube, move it to the location in the goal image, release it and retract."
    policy = "simple_rua_envs.pick_place.policy:pick_place"

    @staticmethod
    def load(directory):
        spec = json.loads((directory / "task.json").read_text())
        scene = create_scene(PHYSICS_HZ)
        create_table(scene, **spec["table"])
        half = [spec["size"] / 2] * 3
        builder = scene.create_actor_builder()
        builder.add_box_collision(half_size=half, density=600,
                                  material=scene.create_physical_material(1.2, 1.2, 0))
        builder.add_box_visual(half_size=half, material=(.95, .14, .04))
        builder.set_initial_pose(toy_pose(spec, "start_xy"))
        cube = SceneObject(builder.build(name="cube"), sapien.Pose())
        return SimpleNamespace(scene=scene, table=spec["table"], objects={"cube": cube}, spec=spec)

    def arrange_goal(self, env):
        self.score = CubeScore(env.spec)
        env.objects["cube"].set_pose(toy_pose(env.spec, "goal_xy"))

    def evaluate(self, sample, seconds):
        return self.score.update(sample, seconds)


def make(task_id=None, *, gripper=DEFAULT_GRIPPER, camera_hz=CAMERA_HZ):
    if task_id not in (None, "toy_pick_place"):
        raise ValueError(f"Unknown pick_place task: {task_id!r}")
    return PickPlace(TASKS / "toy_pick_place", gripper, camera_hz=camera_hz)
