"""Throw a cube upward into a stationary box on a raised pedestal."""
from dataclasses import replace
import math

from .....utils.registration import register_scene_variants
from ..throw_object.env_cfg import fixed_cuboid
from ..throw_object.progress import ObjectSpec
from ..throw_object_robocasa.scenes import throw_object_robocasa_task_variants
from ..throw_object_robocasa.throw_object_robocasa_env_cfg import throw_object_robocasa_env_cfg
from ...dynamic_destination.throw_moving_target.throw_moving_target_env_cfg import cube_cfg


TARGET_ELEVATION = 0.35
"""Box-floor underside above the pickup counter, in metres."""


def throw_elevated_target_env_cfg(variant, *, target_elevation=TARGET_ELEVATION):
    if not math.isfinite(target_elevation) or target_elevation <= 0:
        raise ValueError("Target elevation must be a positive finite height in metres")
    # Keep both the pickup surface and elevated opening in the external views.
    def raised(point):
        return (*point[:2], point[2] + target_elevation/2)

    view = replace(variant,
        cameras={name: replace(pose, eye=raised(pose.eye), target=raised(pose.target))
                 for name, pose in variant.cameras.items()},
        viewer_eye=raised(variant.viewer_eye), viewer_lookat=raised(variant.viewer_lookat))
    cfg = throw_object_robocasa_env_cfg(view,
        object_spec=ObjectSpec(shape="cuboid", size=(.05, .05, .05), mass=.10),
        object_factory=cube_cfg)
    cfg.containment_center_only = False
    arm = cfg.scene.robot.actuators["arm"]
    arm.stiffness = {k: v*(4 if k.startswith("wrist_") else 1) for k, v in arm.stiffness.items()}
    arm.damping = {k: v*(2 if k.startswith("wrist_") else 1) for k, v in arm.damping.items()}
    cfg.target_elevation = target_elevation
    for name in ("destination", "box_left", "box_right", "box_front", "box_back"):
        part = getattr(cfg.scene, name)
        x, y, z = part.init_state.pos
        part.init_state.pos = (x, y, z + target_elevation)
    x, y, z = cfg.destination_box.center
    cfg.destination_box.center = (x, y, z + target_elevation)

    floor = cfg.scene.destination
    underside = floor.init_state.pos[2] - floor.spawn.size[2]/2
    pedestal_height = underside - variant.surface_z
    cfg.scene.target_pedestal = fixed_cuboid("TargetPedestal",
        (x, y, variant.surface_z + pedestal_height/2),
        (*floor.spawn.size[:2], pedestal_height), (.42, .46, .50))
    cfg.scene.target_pedestal.spawn.activate_contact_sensors = True
    cfg.collision_prims += ("target_pedestal",)
    cfg.scene.object_contact.forbidden_asset_names += ("TargetPedestal",)
    # Pickup/lift and out-of-bounds checks still refer to the original counter.
    # Only the target cavity and its physical parts move upward.
    return cfg


TASK_IDS = register_scene_variants(
    suite="Inertial", task="ThrowElevatedTargetRobocasa",
    cfg_factory=throw_elevated_target_env_cfg,
    variants=throw_object_robocasa_task_variants(), randomize=False)
