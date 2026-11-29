"""Throw a 100 g shell containing a passive 200 g sliding weight."""
from pathlib import Path

import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg

from .....envs.randomization import apply_domain_randomization
from .....utils.registration import register_scene_variants
from ....uniform_object.static_destination.throw_object.progress import ObjectSpec
from ....uniform_object.static_destination.throw_object_robocasa.throw_object_robocasa_env_cfg import throw_object_robocasa_env_cfg, BOTTLE_ROT
from .asset import SIZE, SHELL_MASS, SLIDER_MASS, TRAVEL
from .scenes import throw_sliding_mass_task_variants


def spawn_sliding_tube(prim_path, cfg, translation=None, orientation=None):
    root = sim.spawn_from_usd(prim_path.rsplit("/", 1)[0], cfg,
                             translation=translation, orientation=orientation)
    return root.GetChild("Shell")


def throw_sliding_mass_env_cfg(variant):
    spec = ObjectSpec(shape="cuboid", size=SIZE, mass=SHELL_MASS+SLIDER_MASS)
    def shell_cfg(spec, position):
        return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/SlidingTube/Shell",
            spawn=sim.UsdFileCfg(func=spawn_sliding_tube,
                usd_path=str(Path(__file__).with_name("sliding_tube.usda"))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=BOTTLE_ROT))
    cfg = throw_object_robocasa_env_cfg(variant, object_spec=spec, object_factory=shell_cfg)
    # The 300 g payload produced 0.033 rad of static wrist sag with the workcell's
    # unloaded gains. Raise wrist stiffness and scale damping to retain its ratio;
    # keep all actuator effort/velocity limits unchanged.
    arm = cfg.scene.robot.actuators["arm"]
    arm.stiffness = {name: value*(4 if name.startswith("wrist_") else 1)
                     for name, value in arm.stiffness.items()}
    arm.damping = {name: value*(2 if name.startswith("wrist_") else 1)
                   for name, value in arm.damping.items()}
    position = cfg.scene.manipulated_object.init_state.pos
    cfg.scene.internal_weight = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/SlidingTube/Slider", spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(position[0], position[1], position[2]-TRAVEL/2), rot=BOTTLE_ROT))
    cfg.scene.object_contact.prim_path = "{ENV_REGEX_NS}/SlidingTube/Shell"
    cfg.scene.object_contact.env_prim_path = "/World/envs/env_.*"
    cfg.payload_body_names = ("manipulated_object", "internal_weight")
    cfg.grasp_local_z_min = -.025
    apply_domain_randomization(cfg)
    # Independent perturbations would tear the connected assembly apart or
    # change its specified mass ratio. Camera/light/robot randomization remains.
    for body in cfg.payload_body_names:
        for kind in ("object", "mass", "com"):
            name = f"dr_{kind}_{body}"
            if hasattr(cfg.events, name):
                setattr(cfg.events, name, None)
    return cfg


TASK_IDS = register_scene_variants(
    suite="Inertial", task="ThrowSlidingMassRobocasa", cfg_factory=throw_sliding_mass_env_cfg,
    variants=throw_sliding_mass_task_variants(), randomize=False)
