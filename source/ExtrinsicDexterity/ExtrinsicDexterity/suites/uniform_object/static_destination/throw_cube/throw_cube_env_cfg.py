"""Throw a solid cube into the stationary box in the RoboCasa hammer workcell."""
from .....envs.randomization import apply_domain_randomization
from .....utils.registration import register_scene_variants
from ...dynamic_destination.throw_moving_target.throw_moving_target_env_cfg import cube_cfg
from ..throw_object.progress import ObjectSpec
from ..throw_object_robocasa.throw_object_robocasa_env_cfg import throw_object_robocasa_env_cfg
from .scenes import throw_cube_task_variants


def throw_cube_env_cfg(variant):
    cfg = throw_object_robocasa_env_cfg(
        variant, object_spec=ObjectSpec(shape="cuboid", size=(.05, .05, .05), mass=.10),
        object_factory=cube_cfg)
    # Reuse the hammer task's randomization and body-centre containment rule.
    # The cube rests on the counter, so it needs no hammer cradle or handle mask.
    apply_domain_randomization(cfg)
    for name in ("dr_object_manipulated_object", "dr_com_manipulated_object"):
        if hasattr(cfg.events, name):
            setattr(cfg.events, name, None)
    return cfg


TASK_IDS = register_scene_variants(
    suite="Inertial", task="ThrowCubeRobocasa", cfg_factory=throw_cube_env_cfg,
    variants=throw_cube_task_variants(), randomize=False)
