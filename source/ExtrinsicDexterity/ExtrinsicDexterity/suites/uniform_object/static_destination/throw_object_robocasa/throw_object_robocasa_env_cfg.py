# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Throw an object into a destination standing on a RoboCasa kitchen counter.

Shares the action schema and task criteria with ``uniform_object/static_destination/throw_object``. The RoboCasa stage supplies the workcell, with every height referenced to the counter top.
"""
import math
from dataclasses import MISSING, replace
from pathlib import Path

import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg, mdp
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .....assets.objects import object_usd_path, objects_dir, read_object_geometry
from .....assets.robots import UR5E_ARM_JOINT_NAMES
from .....assets.sensors import scene_camera, wrist_camera
from .....envs.base_env_cfg import StagedSceneCfg
from .....utils.registration import register_scene_variants
from ....cameras import WristCameraMount
from ..throw_object import task
from ..throw_object.contact_sensor import ThrowObjectContactSensorCfg
from ..throw_object.destination import configure_destination
from ..throw_object.env_cfg import DestinationBox, fixed_cuboid
from ..throw_object.progress import ObjectSpec, ThrowCriteria
from ..throw_object.robot import spawn_uwlab_robotiq
from .scenes import (
    OBJECT_ROTATIONS,
    ThrowObjectSceneVariant,
    place_on_counter,
    require_surface_support,
    resolve_counter,
    throw_object_model_variants,
    throw_object_robocasa_task_variants,
)

WRIST_MOUNT = WristCameraMount()

MODEL_ARM_JOINT_POSITIONS = (
    0.013582861982285976,
    -1.5398612022399902,
    1.6303761005401611,
    -1.494101881980896,
    -1.573215126991272,
    -0.0062536136247217655,
)

BOTTLE_ASSET_ID = "robocasa/bottle/bottle-8"
# Measured from the original USD's visual and collision bounds, in its local frame.
# The cylindrical envelope is used for perception, lift and containment checks;
# PhysX uses the asset's authored convex collision meshes.
BOTTLE_SIZE = (0.051121101, 0.051121101, 0.176)
BOTTLE_YAW = math.radians(45.0)
# Stand on the flat base: local +Z remains vertical, with a nominal 45 degree yaw.
# Sideways placement rolls under the task's randomized centre of mass.
BOTTLE_ROT = (math.cos(BOTTLE_YAW / 2), 0.0, 0.0, math.sin(BOTTLE_YAW / 2))


COLLISION_PRIMS = ("work_surface",)
"""Prims the planner treats as obstacles. The counter itself is inside the scene
USD rather than a named asset, so an invisible proxy stands in for its top."""


@configclass
class RobocasaThrowSceneCfg(StagedSceneCfg):
    """RoboCasa stage plus the task's own object and destination.

    ``stage`` and ``robot`` come from StagedSceneCfg and are filled per variant.
    """

    # An invisible slab on the counter top. The scene's authored collision is a
    # composite mesh, and the planner needs one primitive box to reason about.
    work_surface: RigidObjectCfg = MISSING
    destination: RigidObjectCfg = MISSING
    box_left: RigidObjectCfg | None = None
    box_right: RigidObjectCfg | None = None
    box_front: RigidObjectCfg | None = None
    box_back: RigidObjectCfg | None = None
    manipulated_object: RigidObjectCfg = MISSING
    camera: CameraCfg = MISSING
    left_camera: CameraCfg = MISSING
    right_camera: CameraCfg = MISSING
    wrist_cam: CameraCfg = MISSING
    object_contact = ThrowObjectContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        update_period=0.0,
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        finger_body_names=("left_inner_finger", "right_inner_finger"),
        # The counter proxy stands in for the primitive workcell's table; the
        # RoboCasa stage supplies its own floor, so there is no GroundPlane prim.
        forbidden_asset_names=("WorkSurface",),
        ground_prim_path=None,
    )


@configclass
class Actions:
    arm = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=UR5E_ARM_JOINT_NAMES, preserve_order=True, use_default_offset=False, scale=1.0
    )
    gripper = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["finger_joint"],
        open_command_expr={"finger_joint": 0.0},
        close_command_expr={"finger_joint": 0.785398},
    )


@configclass
class Observations:
    @configclass
    class Policy(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(func=mdp.joint_pos)
        joint_vel = ObservationTermCfg(func=mdp.joint_vel)
        last_action = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = False
            self.enable_corruption = False

    policy = Policy()


@configclass
class Events:
    reset_scene = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})


@configclass
class Rewards:
    task_context = RewardTermCfg(func=task.ThrowContext, weight=1.0)


@configclass
class Terminations:
    success = TerminationTermCfg(func=task.success)
    failed = TerminationTermCfg(func=task.failed)
    timeout = TerminationTermCfg(func=mdp.time_out, time_out=True)


@configclass
class RobocasaThrowEnvCfg(ManagerBasedRLEnvCfg):
    """Scene-independent half of the task; ``throw_object_robocasa_env_cfg`` fills the rest."""

    scene = RobocasaThrowSceneCfg(num_envs=1, env_spacing=8.0)
    object_spec: ObjectSpec = ObjectSpec(shape="cylinder", size=BOTTLE_SIZE, mass=0.35)
    object_support_vertices: tuple[tuple[float, float, float], ...] = ()
    criteria: ThrowCriteria = ThrowCriteria()
    # Preserve the task's body-centre containment rule for a released bottle.
    containment_center_only: bool = True
    grasp_tcp_offset: tuple[float, float, float] | None = None
    destination_box: DestinationBox = DestinationBox()
    destination_type: str = "shoe_box"
    collision_prims: tuple[str, ...] = COLLISION_PRIMS
    camera_views: dict = {"front": "camera", "left": "left_camera", "right": "right_camera", "wrist": "wrist_cam"}
    wrist_camera_body_name: str = WRIST_MOUNT.body_name
    camera_mounts: dict = {
        "wrist_cam": {"body_name": WRIST_MOUNT.body_name, "pos": WRIST_MOUNT.pos, "rot": WRIST_MOUNT.rot}
    }
    actions = Actions()
    observations = Observations()
    events = Events()
    rewards = Rewards()
    terminations = Terminations()
    viewer = ViewerCfg(eye=(2.0, -1.6, 1.8), lookat=(2.4, -3.17, 1.05), origin_type="env")

    def __post_init__(self):
        self.decimation = 1
        self.sim.dt = 1 / 240
        self.sim.render_interval = 8
        self.sim.physx.enable_ccd = True
        self.episode_length_s = self.criteria.timeout_s
        self.sim.physics_material = sim.RigidBodyMaterialCfg(
            static_friction=0.8, dynamic_friction=0.6, restitution=0.0, restitution_combine_mode="min"
        )


def _object_cfg(spec: ObjectSpec, position, rotation) -> RigidObjectCfg:
    """Spawn the textured RoboCasa bottle with its authored mass/inertia and colliders."""
    # Support the original downloaded asset layout as well as the current catalog.
    local = Path(objects_dir()) / "bottle" / "object.usda"
    usd_path = str(local) if local.is_file() else object_usd_path(BOTTLE_ASSET_ID)
    return _usd_object_cfg(usd_path, position, rotation, mass=spec.mass)


def _usd_object_cfg(usd_path, position, rotation, *, mass=None) -> RigidObjectCfg:
    """Spawn a throwing object with its authored colliders and optional mass override."""
    spawn = sim.UsdFileCfg(
        usd_path=usd_path,
        mass_props=sim.MassPropertiesCfg(mass=mass) if mass is not None else None,
        rigid_props=sim.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
            max_depenetration_velocity=1.0,
            linear_damping=0.0005,
            angular_damping=0.0005,
            sleep_threshold=0.0,
            stabilization_threshold=0.0,
        ),
        collision_props=sim.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
        activate_contact_sensors=True,
    )
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=rotation),
    )


def throw_object_robocasa_env_cfg(
    variant: ThrowObjectSceneVariant,
    *,
    object_spec: ObjectSpec | None = None,
    object_factory=_object_cfg,
    destination_type: str = "shoe_box",
) -> RobocasaThrowEnvCfg:
    """Build one RoboCasa throwing environment from a scene variant."""
    variant = resolve_counter(variant)
    cfg = RobocasaThrowEnvCfg(destination_type=destination_type)
    if object_spec is not None:
        cfg.object_spec = object_spec
    cfg.scene.stage = variant.stage_cfg()
    # The variant owns the robot root and heading, exactly as LiftBook does.
    cfg.scene.robot = variant.ur5e_cfg(contact_sensors=True)
    cfg.scene.robot.spawn.func = spawn_uwlab_robotiq

    surface = variant.surface_z
    box = variant.placement("destination").pos
    outer = configure_destination(cfg, cfg.destination_type, box)
    require_surface_support(
        variant.surface_center,
        variant.surface_size,
        tuple(a + b for a, b in zip(box, outer.lower)),
        tuple(a + b for a, b in zip(box, outer.upper)),
        "Destination",
        rotation=variant.surface_rot,
    )
    require_surface_support(
        variant.surface_center,
        variant.surface_size,
        (variant.robot_pos[0] - 0.076, variant.robot_pos[1] - 0.076),
        (variant.robot_pos[0] + 0.076, variant.robot_pos[1] + 0.076),
        "Robot base",
        rotation=variant.surface_rot,
    )
    # Invisible, so it reinforces the counter's collision without appearing in RGB.
    cfg.scene.work_surface = fixed_cuboid("WorkSurface", variant.surface_center, variant.surface_size)
    cfg.scene.work_surface.spawn.visible = False
    cfg.scene.work_surface.init_state.rot = variant.surface_rot

    placement = variant.placement("manipulated_object")
    if variant.object_asset_id is None:
        spec = cfg.object_spec
        require_surface_support(
            variant.surface_center,
            variant.surface_size,
            tuple(placement.pos[i] - spec.size[i] / 2 for i in (0, 1)),
            tuple(placement.pos[i] + spec.size[i] / 2 for i in (0, 1)),
            "Bottle",
            rotation=variant.surface_rot,
        )
        position = (*placement.pos[:2], surface + spec.size[2] / 2 + 0.001)
        cfg.scene.manipulated_object = (
            _object_cfg(spec, position, placement.rot)
            if object_factory is _object_cfg
            else object_factory(spec, position)
        )
    else:
        if object_spec is not None or object_factory is not _object_cfg:
            raise ValueError("A model variant defines its own object geometry and spawn configuration")
        rotation = OBJECT_ROTATIONS[variant.object_asset_id]
        usd_path = object_usd_path(variant.object_asset_id, collection="objects_new")
        geometry = read_object_geometry(usd_path)
        position = place_on_counter(
            geometry,
            rotation,
            placement.pos[:2],
            surface,
            variant.surface_center,
            variant.surface_size,
            variant.surface_rot,
        )
        cfg.object_spec = ObjectSpec(shape="cuboid", size=geometry.size, mass=geometry.mass)
        cfg.object_support_vertices = geometry.support_vertices
        cfg.scene.manipulated_object = _usd_object_cfg(usd_path, position, rotation)
        cfg.scene.object_contact.max_contact_data_count_per_prim = 1024
        cfg.scene.robot.init_state.joint_pos.update(zip(UR5E_ARM_JOINT_NAMES, MODEL_ARM_JOINT_POSITIONS, strict=True))
        cfg.seed = 712

    for name, prim in (("camera", "Camera"), ("left_camera", "LeftCamera"), ("right_camera", "RightCamera")):
        pose = variant.camera(name)
        setattr(
            cfg.scene,
            name,
            scene_camera(
                "{ENV_REGEX_NS}/" + prim,
                pose.eye,
                pose.target,
                focal_length=20.955 * (480 / 640) / (2 * math.tan(math.radians(variant.camera_fov_y) / 2)),
                resolution=(640, 480),
                data_types=["rgb", "distance_to_image_plane"],
                update_period=1 / 30,
            ),
        )
    # Standalone render prim: the collector follows the calibrated D415 mount
    # using current PhysX link transforms, avoiding stale articulated USD poses.
    cfg.scene.wrist_cam = wrist_camera(
        "{ENV_REGEX_NS}/wrist_cam",
        pos=WRIST_MOUNT.pos,
        rot=WRIST_MOUNT.rot,
        focal_length=WRIST_MOUNT.focal_length,
        resolution=(640, 480),
        data_types=["rgb", "distance_to_image_plane"],
        update_period=1 / 30,
    )
    cfg.scene.wrist_cam.mount_body_name = WRIST_MOUNT.body_name

    # Every height and bound now references the counter instead of the origin.
    # Falling off the counter must register: the RoboCasa floor is ~0.9 m below the
    # work surface, so the default 1.05 m drop would never trigger.
    cfg.criteria = replace(cfg.criteria, table_height=surface, bounds_drop=0.30)
    variant.apply_viewer(cfg.viewer)
    return cfg


TASK_IDS = register_scene_variants(
    suite="Inertial",
    task="ThrowObjectRobocasa",
    cfg_factory=throw_object_robocasa_env_cfg,
    variants=throw_object_robocasa_task_variants(),
    # randomize=False,
)
TASK_IDS += register_scene_variants(
    suite="Inertial",
    task="ThrowObjectRobocasa",
    cfg_factory=throw_object_robocasa_env_cfg,
    variants=throw_object_model_variants(),
    randomize=False,
)
