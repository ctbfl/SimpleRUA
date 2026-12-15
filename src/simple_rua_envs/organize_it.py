"""OrganizeIt image-goal environment. See THIRD_PARTY_NOTICES.md."""
import json
import re
import sys
from types import SimpleNamespace

import numpy as np
import sapien
from PIL import Image

from simple_rua.environment import Evaluation

from . import ASSETS, DATA, TASKS
from .panda.environment import Panda
from .panda.robot import CAMERA_HZ, DEFAULT_GRIPPER, PHYSICS_HZ
from .panda.scene import SceneObject, create_scene, create_table


def spawn(scene, root, asset, slot):
    phys, scale = asset["physics"], asset["scale"]
    material = sapien.physx.PhysxMaterial(phys["friction"], phys["friction"], phys["restitution"])
    builder = scene.create_actor_builder()
    builder.add_multiple_convex_collisions_from_file(
        filename=str(root / asset["collision"]), scale=scale, material=material)
    builder.add_visual_from_file(filename=str(root / asset["visual"]), scale=scale)
    entity = builder.build(name=slot)
    body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    inertia = body.inertia.astype(float) * (phys["mass"] / body.mass)
    body.set_mass(phys["mass"])
    body.set_inertia(inertia)
    body.set_max_depenetration_velocity(.5)
    stable = np.eye(4)
    stable[:3, :3] = asset["stable_rotation"]
    return SceneObject(entity, sapien.Pose(stable))


def table_material(folder, length, width):
    tile = json.loads((folder / "meta.json").read_text())["tile_m"]

    def texture(name):
        with Image.open(folder / (name + ".jpg")) as image:
            rgba = np.asarray(image.convert("RGBA"))
        pixels = np.tile(rgba, (max(1, round(width/tile)), max(1, round(length/tile)), 1))
        return sapien.render.RenderTexture2D(pixels, "R8G8B8A8Unorm", address_mode="repeat",
                                             srgb=name == "albedo")

    material = sapien.render.RenderMaterial(base_color=[1, 1, 1, 1], metallic=0, roughness=1)
    material.set_base_color_texture(texture("albedo"))
    material.set_normal_texture(texture("normal"))
    material.set_roughness_texture(texture("roughness"))
    return material


def task_path(name):
    if not re.fullmatch(r"oi_[0-9]{4}", name):
        raise ValueError(f"Invalid OrganizeIt task ID: {name!r}")
    if (TASKS / name).is_dir():
        return TASKS / name
    # Other tasks are optional and use a separately installed OrganizeIt checkout.
    checkout = DATA.parent / "open-source-repo/OrganizeIt/src"
    if checkout.is_dir():
        sys.path.insert(0, str(checkout))
    from organize_it.config import DATASET_ROOT
    return DATASET_ROOT / "organize_it_dataset" / name


def load_external(start):
    from organize_it.sim.scene import LIBRARY, create_scene, spawn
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
    return env


class OrganizeIt(Panda):
    instruction = ("Rearrange the objects in the first image to match the second image. "
                   "Both use the same fixed camera. Inspect the result and report any remaining differences.")

    @staticmethod
    def load(directory):
        start = json.loads((directory / "messy.json").read_text())
        if directory.parent != TASKS:
            return load_external(start)
        scene = create_scene(PHYSICS_HZ)
        table = start["table"]
        texture = ASSETS / "tables" / start["table_texture"]
        material = table_material(texture, table["length"], table["width"])
        create_table(scene, **table, material=material)
        assets = json.loads((ASSETS / "objects.json").read_text())
        objects = {}
        for item in start["items"]:
            slot = item["slot"]
            obj = spawn(scene, ASSETS, assets[item["asset_id"]], slot)
            obj.set_pose(sapien.Pose(np.array(item["transform"])))
            objects[slot] = obj
        return SimpleNamespace(scene=scene, objects=objects, table=table)

    def arrange_goal(self, env):
        for item in json.loads((self.directory / "tidy.json").read_text())["items"]:
            env.objects[item["slot"]].set_pose(sapien.Pose(np.array(item["transform"])))

    def evaluate(self, sample, seconds):
        # These scenes require a human judgement. Never infer success from agent exit.
        return Evaluation(reason="Visual review")


def make(task_id=None, *, gripper=DEFAULT_GRIPPER, camera_hz=CAMERA_HZ):
    return OrganizeIt(task_path(task_id or "oi_0777"), gripper, camera_hz=camera_hz)
