"""Throw a cube into a bin moving sideways across the RoboCasa counter."""
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg
from .....utils.registration import register_scene_variants
from ...static_destination.throw_object.progress import ObjectSpec
from ...static_destination.throw_object_robocasa.scenes import throw_object_model_variants, throw_object_robocasa_task_variants
from ...static_destination.throw_object_robocasa.throw_object_robocasa_env_cfg import throw_object_robocasa_env_cfg
from .env import MovingTargetContext, reset_target


def cube_cfg(spec, position):
    material = sim.RigidBodyMaterialCfg(static_friction=.8, dynamic_friction=.6,
        restitution=0., restitution_combine_mode="min")
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
        spawn=sim.CuboidCfg(size=spec.size,
            mass_props=sim.MassPropertiesCfg(mass=spec.mass),
            rigid_props=sim.RigidBodyPropertiesCfg(solver_position_iteration_count=16,
                solver_velocity_iteration_count=4, max_depenetration_velocity=1.),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
            activate_contact_sensors=True, physics_material=material,
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.95, .25, .03))))


def throw_moving_target_env_cfg(variant):
    if variant.object_asset_id is None:
        cfg = throw_object_robocasa_env_cfg(variant,
            object_spec=ObjectSpec(shape="cuboid", size=(.05, .05, .05), mass=.10),
            object_factory=cube_cfg)
    else:  # A catalog model defines its own geometry and spawn.
        cfg = throw_object_robocasa_env_cfg(variant)
    cfg.containment_center_only = False
    cfg.target_motion = {"amplitude": (0., .10, 0.), "period": 3., "phase": 0.}
    if variant.object_asset_id is not None:
        cfg.target_motion["drive"] = "velocity"  # batched GPU physics; see MovingTargetEnv.drive_targets
    cfg.rewards.task_context.func = MovingTargetContext
    cfg.events.reset_target = EventTermCfg(func=reset_target, mode="reset")
    arm = cfg.scene.robot.actuators["arm"]
    arm.stiffness = {k: v*(4 if k.startswith("wrist_") else 1) for k, v in arm.stiffness.items()}
    arm.damping = {k: v*(2 if k.startswith("wrist_") else 1) for k, v in arm.damping.items()}
    return cfg


TASK_IDS = register_scene_variants(suite="Inertial", task="ThrowMovingTargetRobocasa",
    cfg_factory=throw_moving_target_env_cfg, variants=throw_object_robocasa_task_variants(),
    randomize=False,
    entry_point="ExtrinsicDexterity.suites.uniform_object.dynamic_destination.throw_moving_target.env:MovingTargetEnv")
TASK_IDS += register_scene_variants(suite="Inertial", task="ThrowMovingTargetRobocasa",
    cfg_factory=throw_moving_target_env_cfg, variants=throw_object_model_variants(),
    randomize=False,
    entry_point="ExtrinsicDexterity.suites.uniform_object.dynamic_destination.throw_moving_target.env:MovingTargetEnv")
