"""Free-content and passive-hinge throws at 240 Hz (tennis: 960 Hz) in the RoboCasa workcell."""
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation
import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg, RigidObjectCfg

from .....assets.dynamic_objects import ARTICULATED_OBJECT_NAMES, ObjectGeometry, asset_path, spawn_dynamic_object
from .....utils.registration import register_scene_variants
from ....uniform_object.static_destination.throw_object.progress import ObjectSpec
from ....uniform_object.static_destination.throw_object_robocasa.scenes import throw_object_robocasa_task_variants, require_surface_support
from ....uniform_object.static_destination.throw_object_robocasa.throw_object_robocasa_env_cfg import throw_object_robocasa_env_cfg
from .task import CompoundThrowContext


def spawn_container(prim_path, cfg, translation=None, orientation=None):
    root = spawn_dynamic_object(prim_path.rsplit("/", 1)[0], cfg, translation, orientation)
    return root.GetChild(prim_path.rsplit("/", 1)[-1])


def throw_compound_env_cfg(variant, name):
    geometry = ObjectGeometry.load(name)
    articulated = name in ARTICULATED_OBJECT_NAMES
    points = np.concatenate([Rotation.from_quat([*q[1:], q[0]]).apply(v) + p
        for v, p, q in zip(geometry.vertices, geometry.positions, geometry.rotations)])
    size = 2 * np.abs(points).max(0)
    if name == "scissors":
        # Both links rotate about their common origin; cover the full hinge sweep.
        size[:2] = 2 * np.linalg.norm(points[:, :2], axis=1).max()
    spec = ObjectSpec(shape="cuboid", size=tuple(size), mass=sum(geometry.masses))
    spawn = sim.UsdFileCfg(func=spawn_dynamic_object,
        usd_path=str(asset_path(name)),
        rigid_props=sim.RigidBodyPropertiesCfg(solver_position_iteration_count=32,
            solver_velocity_iteration_count=4, max_depenetration_velocity=1.0,
            sleep_threshold=0.0, stabilization_threshold=0.0),
        collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.0))

    def object_factory(spec, position):
        if articulated:
            return ArticulationCfg(prim_path="{ENV_REGEX_NS}/Object", spawn=spawn,
                init_state=ArticulationCfg.InitialStateCfg(pos=position, rot=geometry.placement_rotation,
                    joint_pos={".*": 0.0}, joint_vel={".*": 0.0}), actuators={})
        # Spawn the assembly once, then expose its shell and contents independently.
        return RigidObjectCfg(prim_path="{ENV_REGEX_NS}" + geometry.paths[0],
            spawn=None, init_state=RigidObjectCfg.InitialStateCfg(pos=position))

    cfg = throw_object_robocasa_env_cfg(variant, object_spec=spec, object_factory=object_factory)
    position = (*cfg.scene.manipulated_object.init_state.pos[:2],
                cfg.criteria.table_height + geometry.placement_height)
    placed = Rotation.from_quat([*geometry.placement_rotation[1:], geometry.placement_rotation[0]]).apply(points) + position
    surface = cfg.scene.work_surface
    require_surface_support(surface.init_state.pos, surface.spawn.size,
        tuple(placed.min(0)), tuple(placed.max(0)), name, rotation=surface.init_state.rot)
    cfg.object_geometry = geometry
    cfg.compound_object_name = name
    cfg.payload_articulation = articulated
    # Contents remain inside the checked cavity; sphere bounding-box corners
    # must not create fictitious table penetration when the tube tilts.
    cfg.object_support_vertices = tuple(map(tuple, points if articulated else geometry.vertices[0]))
    if name in ("cube", "tennis"):
        cfg.pickup_support_prims = ("work_surface",)
        cfg.pickup_vertical_clearance = .04
    cfg.containment_center_only = False
    cfg.sim.dt = 1 / (960 if name == "tennis" else 240)
    cfg.decimation = 1
    cfg.sim.render.enable_translucency = True
    # PGS keeps the free contents stable against these thin container colliders
    # on the GPU. Tennis needs smaller steps for impacts; keep the 1 mm limit.
    cfg.sim.physx.solver_type = 0 if name in ("tablets", "tennis") else 1
    cfg.scene.manipulated_object.init_state.pos = position
    cfg.scene.manipulated_object.init_state.rot = geometry.placement_rotation
    body_names = ["manipulated_object"]
    if not articulated:
        spawn.func = spawn_container
        rotation = Rotation.from_quat([*geometry.placement_rotation[1:], geometry.placement_rotation[0]])
        for index, (path, local, quaternion) in enumerate(zip(geometry.paths, geometry.positions, geometry.rotations)):
            q = (rotation * Rotation.from_quat([*quaternion[1:], quaternion[0]])).as_quat()
            body = RigidObjectCfg(prim_path="{ENV_REGEX_NS}" + path, spawn=spawn if index == 0 else None,
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(rotation.apply(local) + position),
                                                        rot=(q[3], *q[:3])))
            key = "manipulated_object" if index == 0 else f"content_{index}"
            setattr(cfg.scene, key, body)
            if index:
                body_names.append(key)
    elif name == "scissors":
        cfg.actions.gripper.close_command_expr = {"finger_joint": float(np.deg2rad(50))}
    cfg.payload_body_names = tuple(body_names)
    sensor = cfg.scene.object_contact
    for index, path in enumerate(geometry.paths):
        contact = sensor.copy()
        contact.prim_path = "{ENV_REGEX_NS}" + path
        contact.env_prim_path = "/World/envs/env_.*"
        contact.max_contact_data_count_per_prim = 8192
        setattr(cfg.scene, "object_contact" if index == 0 else f"content_contact_{index}", contact)
    cfg.rewards.task_context.func = CompoundThrowContext
    return cfg


def cube_env_cfg(variant):
    return throw_compound_env_cfg(variant, "cube")


def tablets_env_cfg(variant):
    return throw_compound_env_cfg(variant, "tablets")


def tennis_env_cfg(variant):
    return throw_compound_env_cfg(variant, "tennis")


def scissors_env_cfg(variant):
    return throw_compound_env_cfg(variant, "scissors")


def lighter_env_cfg(variant):
    return throw_compound_env_cfg(variant, "lighter")


def stapler_env_cfg(variant):
    return throw_compound_env_cfg(variant, "stapler")


TASK_IDS = []
for task_name, factory in (("CubeBottle", cube_env_cfg), ("PillBottle", tablets_env_cfg),
                           ("TennisCan", tennis_env_cfg), ("Scissors", scissors_env_cfg),
                           ("Lighter", lighter_env_cfg), ("Stapler", stapler_env_cfg)):
    variants = [replace(v, metadata={**v.metadata, "object": task_name})
                for v in throw_object_robocasa_task_variants()]
    TASK_IDS += register_scene_variants(suite="Inertial", task=f"Throw{task_name}Robocasa",
        cfg_factory=factory, variants=variants, randomize=False)
