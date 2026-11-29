"""Throw RoboTwin's textured hammer into the existing RoboCasa destination box."""
import json
import math
import os
from pathlib import Path

import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg

from .....envs.randomization import apply_domain_randomization
from ....uniform_object.static_destination.throw_object.env_cfg import fixed_cuboid
from .....utils.registration import register_scene_variants
from ....uniform_object.static_destination.throw_object.progress import ObjectSpec
from ....uniform_object.static_destination.throw_object_robocasa.throw_object_robocasa_env_cfg import throw_object_robocasa_env_cfg
from .scenes import throw_hammer_task_variants

HAMMER_DIR_ENV_VAR = "EXTRINSIC_DEXTERITY_HAMMER_DIR"
DEFAULT_HAMMER_DIR = "/tmp/robotwin-assets/usd/020_hammer"
HAMMER_YAW = math.radians(45.0)
HAMMER_ROT = (math.cos(HAMMER_YAW / 2), 0.0, 0.0, math.sin(HAMMER_YAW / 2))


def throw_hammer_env_cfg(variant):
    """Resolve the prepared asset only when constructing this task's configuration."""
    directory = Path(os.environ.get(HAMMER_DIR_ENV_VAR, DEFAULT_HAMMER_DIR)).expanduser().resolve()
    usd_path = directory / "object.usda"
    metadata_path = directory / "metadata.json"
    if not usd_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Prepared RoboTwin hammer missing in {directory}. Supply object.usda and "
            f"metadata.json, and set {HAMMER_DIR_ENV_VAR} to their directory.")

    metadata = json.loads(metadata_path.read_text())
    if metadata.get("asset_id") != "020_hammer/base0":
        raise ValueError(f"Expected RoboTwin 020_hammer/base0 metadata in {metadata_path}")
    # The cuboid is a conservative perception/lift envelope. Collision uses the
    # nine source convex mesh parts, and landing uses the existing body-centre rule.
    spec = ObjectSpec(shape="cuboid", size=tuple(metadata["size_m"]), mass=metadata["mass_kg"])

    def hammer_cfg(spec, position):
        spawn = sim.UsdFileCfg(
            usd_path=str(usd_path),
            mass_props=sim.MassPropertiesCfg(mass=spec.mass),
            rigid_props=sim.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0, linear_damping=0.0005, angular_damping=0.0005,
                sleep_threshold=0.0, stabilization_threshold=0.0),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
            activate_contact_sensors=True)
        return RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object", spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=HAMMER_ROT))

    cfg = throw_object_robocasa_env_cfg(variant, object_spec=spec, object_factory=hammer_cfg)
    # The curved metal head cannot balance reliably by itself. An open pickup
    # cradle supports it physically, while leaving the upper handle accessible.
    # All four rails remain collision obstacles and count as forbidden contact
    # once the object should be lifted free.
    thickness, height, gap = .008, .045, .002
    width, depth = spec.size[0] + 2*gap, spec.size[1] + 2*gap
    x, y = variant.placement("manipulated_object").pos[:2]
    c, s = math.cos(HAMMER_YAW), math.sin(HAMMER_YAW)
    rails = (
        ("hammer_cradle_left", "HammerCradleLeft", -(width+thickness)/2, 0., (thickness, depth+2*thickness, height)),
        ("hammer_cradle_right", "HammerCradleRight", (width+thickness)/2, 0., (thickness, depth+2*thickness, height)),
        ("hammer_cradle_front", "HammerCradleFront", 0., -(depth+thickness)/2, (width, thickness, height)),
        ("hammer_cradle_back", "HammerCradleBack", 0., (depth+thickness)/2, (width, thickness, height)),
    )
    for name, prim, dx, dy, size in rails:
        rail = fixed_cuboid(prim, (x+c*dx-s*dy, y+s*dx+c*dy, variant.surface_z+height/2),
                           size, (.18, .20, .22))
        rail.init_state.rot = HAMMER_ROT
        setattr(cfg.scene, name, rail)
    cfg.pickup_support_prims = tuple(rail[0] for rail in rails)
    cfg.collision_prims = (*cfg.collision_prims, *cfg.pickup_support_prims)
    cfg.scene.object_contact.forbidden_asset_names = (
        *cfg.scene.object_contact.forbidden_asset_names, *(rail[1] for rail in rails))
    # Detect the upper handle, keeping head/cradle points in collision background.
    cfg.grasp_local_z_min = .01
    if "collision_hull_vertices_m" not in metadata:
        raise ValueError("Hammer asset needs support geometry; rerun prepare_robotwin_hammer.py --headless")
    cfg.object_support_vertices = tuple(tuple(v) for v in metadata["collision_hull_vertices_m"])
    apply_domain_randomization(cfg)
    # The hammer must reset inside its fixed cradle. Keep camera, light, robot,
    # and mass randomization; pose and CoM jitter would defeat this pickup setup.
    for name in ("dr_object_manipulated_object", "dr_com_manipulated_object"):
        if hasattr(cfg.events, name):
            setattr(cfg.events, name, None)
    return cfg


TASK_IDS = register_scene_variants(
    suite="Inertial", task="ThrowHammerRobocasa", cfg_factory=throw_hammer_env_cfg,
    variants=throw_hammer_task_variants(), randomize=False)
