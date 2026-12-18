"""Panda hardware, kinematics conventions and camera settings."""
import cv2
import numpy as np
import sapien

from simple_rua_envs import ASSETS

from .scene import add_camera

PANDA = ASSETS / "panda/panda_v3.urdf"
DEFAULT_GRIPPER = "linear140"
GRIPPERS = {"linear140": 0.14, "panda80": 0.08}  # Maximum total gap in metres.
LINEAR140_PAD_SIZE = .018  # Side of the square contact face in metres.
HOME = np.r_[[0.68, -0.4, 0, -2, 0, 1.6, np.pi / 4], np.full(2, GRIPPERS[DEFAULT_GRIPPER] / 2)]
WIDTH, HEIGHT = 960, 720  # Preserve the 4:3 field of view.
PHYSICS_HZ = 250
ARM_DAMPING = 85
POSITION_ITERATIONS = 255
CONTACT_OFFSET_M = .002
CAMERA_HZ = 30
RT_SAMPLES, RT_DEPTH = 4, 3


def install_linear140(builder):
    """Replace only the palm and fingers. Keep the Panda flange, TCP and joint axes."""
    links = {link.name: link for link in builder.link_builders}
    dark, steel, white = (.12, .15, .18), (.45, .49, .52), (.88, .90, .93)

    def replace(name, mass, center, inertia):
        link = links[name]
        link.visual_records.clear()
        link.collision_records.clear()
        link.set_mass_and_inertia(mass, sapien.Pose(center), inertia)
        return link

    def box(link, center, size, color):
        pose, half = sapien.Pose(center), np.array(size) / 2
        link.add_box_collision(pose, half)
        link.add_box_visual(pose, half, material=color)

    hand = replace("panda_hand", .73, [0, 0, .028], [.00157, .00036, .00154])
    mount = sapien.Pose([0, 0, .012], [.7071068, 0, .7071068, 0])
    hand.add_cylinder_collision(mount, .041, .012)
    hand.add_cylinder_visual(mount, .041, .012, material=dark)
    box(hand, [0, 0, .035], [.046, .178, .022], white)
    box(hand, [0, 0, .0478], [.030, .174, .0036], dark)
    for side, sign in (("left", 1), ("right", -1)):
        finger = replace(f"panda_{side}finger", .035, [0, sign*.007, .018],
                         [.000014, .000015, .000002])
        finger.joint_record.limits = [[0, GRIPPERS["linear140"] / 2]]
        box(finger, [0, sign*.009, 0], [.026, .018, .0176], steel)
        box(finger, [0, sign*.0065, .0224], [.018, .007, .0272], steel)
        # The pad's inner face is at finger y=0 and centred at hand z=58.4+45 mm.
        box(finger, [0, sign*.005, .045], [LINEAR140_PAD_SIZE, .010, LINEAR140_PAD_SIZE], dark)


def attach(env, gripper, *, camera):
    stroke = GRIPPERS[gripper] / 2
    table = env.table
    scene = env.scene
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    builder = loader.load_file_as_articulation_builder(str(PANDA))
    if gripper == "linear140":
        install_linear140(builder)
    arm = builder.build()
    # Resolve contacts between the driven arm, light objects and the tabletop.
    arm.set_solver_position_iterations(POSITION_ITERATIONS)
    for body in [*arm.links, *scene.physx_system.rigid_dynamic_components]:
        for shape in body.collision_shapes:
            shape.set_contact_offset(CONTACT_OFFSET_M)
    if arm.dof != 9 or not np.allclose(arm.qlimits[7:], [0, stroke]):
        raise ValueError(f"Unexpected {gripper} finger limits: {arm.qlimits[7:]}")
    # The flared back of the Panda base extends farther than its front.
    x, y, h = -0.04, table["width"] / 2 + 0.14, table["height"]
    pedestal = scene.create_actor_builder()
    half = [.11, .125, h / 2]
    pedestal.add_box_collision(half_size=half, material=scene.default_physical_material)
    pedestal.add_box_visual(half_size=half, material=(.13, .16, .19))
    pedestal.set_initial_pose(sapien.Pose([x, y + .04, h / 2]))
    pedestal.build_static(name="pedestal")
    arm.pose = sapien.Pose([x, y, h], [np.sqrt(0.5), 0, 0, -np.sqrt(0.5)])
    home = HOME.copy()
    home[7:] = stroke
    arm.qpos = home
    for i, joint in enumerate(arm.active_joints):
        if i < 7:
            # The loader defaults to 0.05 even though the Panda URDF specifies zero.
            joint.set_friction(0.)
            joint.set_drive_properties(1500, ARM_DAMPING, 87 if i < 4 else 12)
        else:
            joint.set_drive_properties(400, 20, 10)
        joint.set_drive_target(home[i])

    cv2.setNumThreads(1)
    if not camera:
        return arm, None
    # Apply after scene creation so upstream defaults cannot override these.
    sapien.render.set_ray_tracing_samples_per_pixel(RT_SAMPLES)
    sapien.render.set_ray_tracing_path_depth(RT_DEPTH)
    camera = add_camera(
        env, width=WIDTH, height=HEIGHT, eye=(0, -1.36, 2.64), target=(0, 0.085, 1.09), fovy=0.62
    )
    return arm, camera


def observe(scene, camera):
    scene.update_render()
    camera.take_picture()
    rgba = camera.get_picture("Color")
    # Pack RGB first so scaling and clipping run on a contiguous buffer.
    rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
    rgb *= 255
    np.clip(rgb, 0, 255, out=rgb)
    return rgb.astype(np.uint8)
