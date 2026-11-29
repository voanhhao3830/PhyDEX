# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Push a RoboCasa orange fully inside a blue counter-top frame."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass
from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

from ....assets.objects import object_usd_path, usd_object
from ....assets.robots import (
    UR5E_ARM_JOINT_NAMES,
    UR5E_EE_BODY_NAME,
    UR5E_FINGER_PRIM_PATTERN,
    UR5E_TCP_OFFSET,
)
from ....assets.sensors import contact_sensor, scene_camera
from ....envs import mdp
from ....envs.base_env_cfg import (
    ProprioObservationsCfg,
    ResetEventCfg,
    SceneEnvCfg,
    StagedSceneCfg,
    TimeOutTerminationsCfg,
)
from ....envs.scene_variant import ObjectPlacement, SceneVariant
from ....utils.registration import register_scene_variants
from ....utils.settings import setting
from .scenes import (
    BLUE_FRAME_COLOR,
    BLUE_FRAME_INNER_HALF_EXTENTS_M,
    BLUE_FRAME_NAMES,
    BLUE_FRAME_SEGMENT_SIZES_M,
    FRUIT,
    FRUIT_GOAL_CENTER_XY,
    WRIST_MOUNT,
    push_fruit_task_variants,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

ORANGE_ASSET_ID = "robocasa/orange/orange-1"

ORANGE_BBOX_CENTER_M = (-0.00009509913, 0.00021429513, 0.000000000315)
"""RoboCasa bounding-region center after applying the category scale, in meters."""

ORANGE_BBOX_HALF_EXTENTS_M = (0.03092762799, 0.03123702225, 0.031977272565)
"""RoboCasa bounding-region half extents after applying the category scale, in meters."""

ORANGE_ORIGIN_TO_BOTTOM_M = ORANGE_BBOX_HALF_EXTENTS_M[2] - ORANGE_BBOX_CENTER_M[2]
"""Vertical distance from the USD root to the orange's lowest point, in meters."""

ORANGE_FOOTPRINT_RADIUS_M = 0.032
"""Conservative horizontal radius used to require the whole orange inside the goal frame."""

ORANGE_DAMPING = 0.0005
"""Linear and angular free-joint damping authored by RoboCasa."""

ORANGE_MASS_KG = 0.15
"""Orange mass used by the reference push-fruit scene, in kilograms."""

GRIPPER_FRUIT_FRICTION = 0.4
"""Sliding friction used by the stabilized MuJoCo hand--fruit contact pair."""

PUSH_GRIPPER_BODY_NAMES = (
    "robotiq_base_link",
    "left_outer_knuckle",
    "right_outer_knuckle",
    "left_inner_knuckle",
    "right_inner_knuckle",
    "left_outer_finger",
    "right_outer_finger",
    "left_inner_finger",
    "right_inner_finger",
)
"""Robotiq bodies that can touch the orange during an open- or closed-hand push."""

PUSH_GRIPPER_MATERIAL_NAME = "PushFruitGripperPhysicsMaterial"

SCENE_VARIANTS = push_fruit_task_variants(orange_origin_to_bottom_m=ORANGE_ORIGIN_TO_BOTTOM_M)

SIDE_CAMERAS = ("side_cam_left", "side_cam_right")
WRIST_CAMERA = "wrist_cam"

SCENE_CAMERA_FOCAL_LENGTH_MM = 16.4463806342
"""Focal length producing the reference 65-degree field of view at 20.955 mm aperture."""

GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 0.7
GRIPPER_MIN_EFFORT = 2
GRIPPER_MAX_EFFORT = 20


@configclass
class PushFruitIntoBlueFrameSceneCfg(StagedSceneCfg):
    """RoboCasa stage, one orange, four visual frame segments, and task sensors."""

    fruit: RigidObjectCfg = MISSING
    blue_frame_front: AssetBaseCfg = MISSING
    blue_frame_back: AssetBaseCfg = MISSING
    blue_frame_x_min: AssetBaseCfg = MISSING
    blue_frame_x_max: AssetBaseCfg = MISSING

    side_cam_left: CameraCfg = MISSING
    side_cam_right: CameraCfg = MISSING
    wrist_cam: CameraCfg = WRIST_MOUNT.camera_cfg()
    finger_contact: ContactSensorCfg = contact_sensor(
        prim_path="{ENV_REGEX_NS}/Robot/" + UR5E_FINGER_PRIM_PATTERN,
    )


@configclass
class PushFruitIntoBlueFrameActionsCfg:
    """Relative end-effector pose plus Robotiq open/close and force actions."""

    arm = mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=UR5E_ARM_JOINT_NAMES,
        body_name=UR5E_EE_BODY_NAME,
        body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=UR5E_TCP_OFFSET),
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=True,
            ik_method=setting("controller.ik_method"),
        ),
        scale=1.0,
    )

    gripper = mdp.GripperForceActionCfg(
        asset_name="robot",
        joint_names=["finger_joint"],
        open_command_expr={"finger_joint": GRIPPER_OPEN},
        close_command_expr={"finger_joint": GRIPPER_CLOSED},
        min_effort=GRIPPER_MIN_EFFORT,
        max_effort=GRIPPER_MAX_EFFORT,
    )


@configclass
class PushFruitIntoBlueFrameObservationsCfg(ProprioObservationsCfg):
    """Robot and fruit state, wrist wrench, and three RGB camera views."""

    @configclass
    class PolicyCfg(ProprioObservationsCfg.PolicyCfg):
        object_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg(FRUIT)})
        object_quat = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg(FRUIT)})
        wrist_ft = ObsTerm(
            func=mdp.wrist_wrench,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[UR5E_EE_BODY_NAME])},
        )

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class ImagesCfg(ObsGroup):
        side_left = ObsTerm(
            func=mdp.image,
            params={
                "sensor_cfg": SceneEntityCfg(SIDE_CAMERAS[0]),
                "data_type": "rgb",
                "normalize": False,
            },
        )
        side_right = ObsTerm(
            func=mdp.image,
            params={
                "sensor_cfg": SceneEntityCfg(SIDE_CAMERAS[1]),
                "data_type": "rgb",
                "normalize": False,
            },
        )
        wrist = ObsTerm(
            func=mdp.image,
            params={
                "sensor_cfg": SceneEntityCfg(WRIST_CAMERA),
                "data_type": "rgb",
                "normalize": False,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    images: ImagesCfg = ImagesCfg()


@configclass
class PushFruitIntoBlueFrameEventCfg(ResetEventCfg):
    """Reset the scene, then apply the reference x/y/yaw fruit jitter."""

    randomize_fruit = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg(FRUIT),
        },
    )


def circular_object_inside_rectangle(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    rectangle_center_xy: tuple[float, float],
    rectangle_half_extents: tuple[float, float],
    object_radius: float,
) -> torch.Tensor:
    """Return whether a circular footprint lies fully inside an axis-aligned rectangle.

    Positions are expressed in each environment's local frame and all dimensions are in meters. Contact height and object orientation do not affect the 2D containment test.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    position_xy = asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    center = torch.tensor(rectangle_center_xy, device=env.device)
    half_extents = torch.tensor(rectangle_half_extents, device=env.device)
    return torch.all(torch.abs(position_xy - center) + object_radius < half_extents, dim=-1)


@configclass
class PushFruitIntoBlueFrameTerminationsCfg(TimeOutTerminationsCfg):
    """Succeed only when the complete circular orange footprint is inside the frame."""

    success = DoneTerm(
        func=circular_object_inside_rectangle,
        params={
            "asset_cfg": SceneEntityCfg(FRUIT),
            "rectangle_center_xy": FRUIT_GOAL_CENTER_XY,
            "rectangle_half_extents": BLUE_FRAME_INNER_HALF_EXTENTS_M,
            "object_radius": ORANGE_FOOTPRINT_RADIUS_M,
        },
    )


@configclass
class PushFruitIntoBlueFrameEnvCfg(SceneEnvCfg):
    """Environment configuration for the push-fruit-into-blue-frame task."""
    wrist_camera_body_name: str = WRIST_MOUNT.body_name

    scene: PushFruitIntoBlueFrameSceneCfg = PushFruitIntoBlueFrameSceneCfg(num_envs=1, env_spacing=10.0)
    actions: PushFruitIntoBlueFrameActionsCfg = PushFruitIntoBlueFrameActionsCfg()
    observations: PushFruitIntoBlueFrameObservationsCfg = PushFruitIntoBlueFrameObservationsCfg()
    events: PushFruitIntoBlueFrameEventCfg = PushFruitIntoBlueFrameEventCfg()
    terminations: PushFruitIntoBlueFrameTerminationsCfg = PushFruitIntoBlueFrameTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = 4
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation


def push_fruit_into_blue_frame_env_cfg(
    variant: SceneVariant,
) -> PushFruitIntoBlueFrameEnvCfg:
    """Build the push-fruit configuration for one scene variant."""
    cfg = PushFruitIntoBlueFrameEnvCfg()
    cfg.scene.stage = variant.stage_cfg()
    cfg.scene.robot = variant.ur5e_cfg(contact_sensors=True)
    cfg.scene.robot.spawn.func = spawn_ur5e_with_push_gripper_material

    for name in SIDE_CAMERAS:
        pose = variant.camera(name)
        setattr(
            cfg.scene,
            name,
            scene_camera(
                prim_path="{ENV_REGEX_NS}/" + name,
                eye=pose.eye,
                target=pose.target,
                focal_length=SCENE_CAMERA_FOCAL_LENGTH_MM,
            ),
        )

    fruit_placement = variant.placement(FRUIT)
    cfg.scene.fruit = usd_object(
        prim_path="{ENV_REGEX_NS}/Fruit",
        usd_path=object_usd_path(ORANGE_ASSET_ID),
        mass=ORANGE_MASS_KG,
        **fruit_placement.spawn_pose(),
    )
    cfg.scene.fruit.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False)
    cfg.scene.fruit.spawn.collision_props = None
    cfg.scene.fruit.spawn.rigid_props.linear_damping = ORANGE_DAMPING
    cfg.scene.fruit.spawn.rigid_props.angular_damping = ORANGE_DAMPING
    cfg.events.randomize_fruit.params["pose_range"] = fruit_placement.pose_range

    for name in BLUE_FRAME_NAMES:
        setattr(
            cfg.scene,
            name,
            blue_frame_segment_cfg(
                prim_path="{ENV_REGEX_NS}/" + "".join(part.title() for part in name.split("_")),
                placement=variant.placement(name),
                size=BLUE_FRAME_SEGMENT_SIZES_M[name],
            ),
        )

    variant.apply_viewer(cfg.viewer)
    return cfg


def blue_frame_segment_cfg(
    prim_path: str,
    placement: ObjectPlacement,
    size: tuple[float, float, float],
) -> AssetBaseCfg:
    """Create one fixed visual-only blue frame segment with dimensions in meters."""
    return AssetBaseCfg(
        prim_path=prim_path,
        init_state=AssetBaseCfg.InitialStateCfg(**placement.spawn_pose()),
        spawn=sim_utils.CuboidCfg(
            size=size,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=BLUE_FRAME_COLOR,
                roughness=0.6,
            ),
        ),
    )


def apply_push_gripper_material(stage: Usd.Stage, robot_prim_path: str) -> UsdShade.Material:
    """Bind a low-friction material over every Robotiq contact surface in this task.

    The source asset binds ``100/max`` friction directly to both inner finger pads. Binding this
    task material on each hand body with ``strongerThanDescendants`` prevents that pad-specific
    material from winning. The ``min`` combine mode then makes an orange contact resolve to 0.4
    even though the orange retains its source 0.95 material.
    """
    material_path = f"{robot_prim_path}/{PUSH_GRIPPER_MATERIAL_NAME}"
    material = UsdShade.Material.Define(stage, material_path)
    material_prim = material.GetPrim()

    physics_material = UsdPhysics.MaterialAPI(material_prim)
    if not physics_material:
        physics_material = UsdPhysics.MaterialAPI.Apply(material_prim)
    physics_material.CreateStaticFrictionAttr().Set(GRIPPER_FRUIT_FRICTION)
    physics_material.CreateDynamicFrictionAttr().Set(GRIPPER_FRUIT_FRICTION)
    physics_material.CreateRestitutionAttr().Set(0.0)

    physx_material = PhysxSchema.PhysxMaterialAPI(material_prim)
    if not physx_material:
        physx_material = PhysxSchema.PhysxMaterialAPI.Apply(material_prim)
    physx_material.CreateFrictionCombineModeAttr().Set("min")
    physx_material.CreateRestitutionCombineModeAttr().Set("min")

    missing_body_paths = []
    for body_name in PUSH_GRIPPER_BODY_NAMES:
        body_path = f"{robot_prim_path}/{body_name}"
        body_prim = stage.GetPrimAtPath(body_path)
        if not body_prim.IsValid():
            missing_body_paths.append(body_path)
            continue
        binding = UsdShade.MaterialBindingAPI(body_prim)
        if not binding:
            binding = UsdShade.MaterialBindingAPI.Apply(body_prim)
        binding.Bind(
            material,
            bindingStrength=UsdShade.Tokens.strongerThanDescendants,
            materialPurpose="physics",
        )

    if missing_body_paths:
        raise RuntimeError(
            "Cannot apply the push-fruit gripper material because robot bodies are missing: "
            + ", ".join(missing_body_paths)
        )
    return material


@sim_utils.clone
def spawn_ur5e_with_push_gripper_material(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the project UR5e and install the push-fruit Robotiq material before simulation."""
    prim = sim_utils.spawn_from_usd(
        prim_path,
        cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )
    apply_push_gripper_material(sim_utils.get_current_stage(), prim_path)
    return prim


TASK_IDS = register_scene_variants(
    suite="Inertia",
    task="PushFruitIntoBlueFrame",
    cfg_factory=push_fruit_into_blue_frame_env_cfg,
    variants=SCENE_VARIANTS,
)
