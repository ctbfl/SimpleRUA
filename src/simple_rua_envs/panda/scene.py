"""Shared SAPIEN tabletop and camera. Adapted from OrganizeIt and RoboTwin."""
from dataclasses import dataclass

import numpy as np
import sapien


@dataclass
class SceneObject:
    entity: sapien.Entity
    stable: sapien.Pose

    def set_pose(self, pose):
        self.entity.set_pose(pose * self.stable)


def create_table(scene, length, width, height, thickness, material=None):
    builder = scene.create_actor_builder()
    top = sapien.Pose([0, 0, -thickness/2])
    half = [length/2, width/2, thickness/2]
    builder.add_box_collision(top, half, material=scene.default_physical_material)
    if material is None:
        material = (.48, .58, .64)
    builder.add_box_visual(top, half, material=material)
    for i in (-1, 1):
        for j in (-1, 1):
            leg = sapien.Pose([i*(length/2-.05), j*(width/2-.05), -height/2-.002])
            half = [thickness/2, thickness/2, height/2-.002]
            builder.add_box_collision(leg, half)
            builder.add_box_visual(leg, half, material=(1, 1, 1))
    builder.set_initial_pose(sapien.Pose([0, 0, height]))
    builder.build_static(name="table")


def create_scene(hz):
    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_ray_tracing_denoiser("optix")
    # Use PGS for light objects squeezed against the table. SAPIEN's scene
    # defaults are process-wide, so restore them immediately after creation.
    defaults = sapien.physx.get_scene_config()
    config = sapien.physx.get_scene_config()
    config.enable_tgs = False
    sapien.physx.set_scene_config(config)
    try:
        scene = sapien.Scene()
    finally:
        sapien.physx.set_scene_config(defaults)
    scene.set_timestep(1 / hz)
    scene.add_ground(0)
    scene.default_physical_material = scene.create_physical_material(.5, .5, 0)
    scene.set_ambient_light([.5, .5, .5])
    scene.add_directional_light([0, .5, -1], [.5, .5, .5], shadow=True)
    for x in (1, -1):
        scene.add_point_light([x, 0, 1.8], [1, 1, 1], shadow=True)
    return scene


def add_camera(env, width, height, eye, target, fovy):
    forward = np.subtract(target, eye)
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
    matrix[:3, 3] = eye
    camera = env.scene.add_camera("editor_cam", width, height, fovy, near=.05, far=100)
    camera.set_local_pose(sapien.Pose(matrix))
    return camera
