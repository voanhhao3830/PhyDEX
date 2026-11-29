"""Throw into the gap exposed by a solid sliding wall over a moving box."""
import math
from isaaclab.managers import EventTermCfg
from isaaclab.sensors import ContactSensorCfg
from .....utils.registration import register_scene_variants
from ...static_destination.throw_object.env_cfg import fixed_cuboid
from ...static_destination.throw_object_robocasa.scenes import throw_object_robocasa_task_variants
from ..throw_moving_target.throw_moving_target_env_cfg import throw_moving_target_env_cfg
from .env import ApertureThrowContext, reset_aperture


def configure_panels(cfg):
    """Legacy helper name; the corrected geometry is exactly one solid body."""
    gate = cfg.aperture
    if gate.get("kind") != "sliding_wall_gap":
        raise ValueError("Old perforated-cover recordings are incompatible with the solid sliding-wall task")
    wall = fixed_cuboid("GateWall", gate["center"],
                        (*gate["wall_size"], gate["thickness"]), (.75, .55, .08))
    wall.spawn.activate_contact_sensors = True
    cfg.scene.gate_wall = wall
    gate["body_names"] = ("gate_wall",)
    return ("GateWall",)


def throw_timed_aperture_env_cfg(variant):
    cfg = throw_moving_target_env_cfg(variant)
    box = variant.placement("destination").pos
    cfg.aperture = {"kind": "sliding_wall_gap", "center": (*box[:2], variant.surface_z+.35),
        "wall_size": (.34, .36), "thickness": .02, "margin": .004,
        "motion": {"amplitude": (.22, 0., 0.), "period": 2.2, "phase": -math.pi/2}}
    prims = configure_panels(cfg)
    cfg.scene.gate_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/GateWall", update_period=0.)
    cfg.scene.object_contact.forbidden_asset_names += prims
    cfg.collision_prims += cfg.aperture["body_names"]
    cfg.events.reset_aperture = EventTermCfg(func=reset_aperture, mode="reset")
    cfg.rewards.task_context.func = ApertureThrowContext
    return cfg


TASK_IDS = register_scene_variants(suite="Inertial", task="ThrowTimedApertureRobocasa",
    cfg_factory=throw_timed_aperture_env_cfg, variants=throw_object_robocasa_task_variants(), randomize=False,
    entry_point="ExtrinsicDexterity.suites.uniform_object.dynamic_destination.throw_timed_aperture.env:ApertureThrowEnv")
