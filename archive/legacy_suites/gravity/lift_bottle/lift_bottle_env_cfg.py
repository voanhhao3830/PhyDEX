# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Lift the horizontally resting RoboCasa bottled-water asset from a work surface."""

import math
from dataclasses import MISSING

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass

from ....assets.objects import object_usd_path, static_box, usd_object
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
from ....utils.registration import register_scene_variants
from ....utils.settings import setting
from .scenes import (
    BOTTLE,
    WRIST_MOUNT,
    LiftBottleSceneVariant,
    lift_bottle_task_variants,
)

BOTTLE_ASSET_ID = "robocasa/bottle/bottle-8"

BOTTLE_SOURCE_RESTING_ORIGIN_HEIGHT = 0.02503
"""Root height above the work surface in the source task's horizontal pose."""

BOTTLE_SOURCE_ROLL = -0.5 * math.pi
"""Source resting roll in radians."""

BOTTLE_SOURCE_PITCH = math.pi / 6
"""Source resting pitch in radians."""

BOTTLE_DAMPING = 0.0005
"""Linear and angular damping converted from the source free joint."""

SCENE_VARIANTS = lift_bottle_task_variants(
    resting_origin_height=BOTTLE_SOURCE_RESTING_ORIGIN_HEIGHT,
    roll=BOTTLE_SOURCE_ROLL,
    pitch=BOTTLE_SOURCE_PITCH,
)

COUNTER_SURFACE_HEIGHT = 0.92
"""Normalized height of every work surface used by these variants, in meters."""

SIDE_CAMERAS = ("side_cam_left", "side_cam_right")
WRIST_CAMERA = "wrist_cam"

GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 0.7
GRIPPER_MIN_EFFORT = 0.0
GRIPPER_MAX_EFFORT = 0.03


@configclass
class LiftBottleSceneCfg(StagedSceneCfg):
    """Downloaded scene plus one bottle, with no artificial glass wall."""

    table_support: AssetBaseCfg | None = None
    bottle: RigidObjectCfg = MISSING

    side_cam_left: CameraCfg = MISSING
    side_cam_right: CameraCfg = MISSING
    wrist_cam: CameraCfg = WRIST_MOUNT.camera_cfg()
    finger_contact: ContactSensorCfg = contact_sensor(
        prim_path="{ENV_REGEX_NS}/Robot/" + UR5E_FINGER_PRIM_PATTERN,
    )


@configclass
class LiftBottleActionsCfg:
    """Relative end-effector pose plus gripper open/close and squeeze force."""

    arm = mdp.HoldLastJointPositionDifferentialIKActionCfg(
        asset_name="robot",
        joint_names=UR5E_ARM_JOINT_NAMES,
        body_name=UR5E_EE_BODY_NAME,
        body_offset=mdp.HoldLastJointPositionDifferentialIKActionCfg.OffsetCfg(pos=UR5E_TCP_OFFSET),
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
class LiftBottleObservationsCfg(ProprioObservationsCfg):
    """Robot state, bottle pose, wrist wrench and three RGB views."""

    @configclass
    class PolicyCfg(ProprioObservationsCfg.PolicyCfg):
        object_pos = ObsTerm(
            func=mdp.root_pos_w,
            params={"asset_cfg": SceneEntityCfg(BOTTLE)},
        )
        object_quat = ObsTerm(
            func=mdp.root_quat_w,
            params={"asset_cfg": SceneEntityCfg(BOTTLE)},
        )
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
class LiftBottleEventCfg(ResetEventCfg):
    """Reset the scene, then jitter the bottle within the selected work surface."""

    randomize_bottle = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg(BOTTLE),
        },
    )


BOTTLE_LIFT_CLEARANCE = 0.30
"""Required bottle-root rise from its horizontal source pose, in meters."""

BOTTLE_LIFT_HEIGHT = COUNTER_SURFACE_HEIGHT + BOTTLE_SOURCE_RESTING_ORIGIN_HEIGHT + BOTTLE_LIFT_CLEARANCE
"""World-frame bottle-root height that satisfies the task."""


@configclass
class LiftBottleTerminationsCfg(TimeOutTerminationsCfg):
    """Succeed once the bottle root rises 30 centimeters from its source pose."""

    success = DoneTerm(
        func=mdp.object_lifted,
        params={
            "asset_cfg": SceneEntityCfg(BOTTLE),
            "min_height": BOTTLE_LIFT_HEIGHT,
        },
    )


@configclass
class LiftBottleEnvCfg(SceneEnvCfg):
    """Environment configuration for the lift-bottle task."""
    wrist_camera_body_name: str = WRIST_MOUNT.body_name

    scene: LiftBottleSceneCfg = LiftBottleSceneCfg(num_envs=1, env_spacing=10.0)
    actions: LiftBottleActionsCfg = LiftBottleActionsCfg()
    observations: LiftBottleObservationsCfg = LiftBottleObservationsCfg()
    events: LiftBottleEventCfg = LiftBottleEventCfg()
    terminations: LiftBottleTerminationsCfg = LiftBottleTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = 4
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation


def lift_bottle_env_cfg(variant: LiftBottleSceneVariant) -> LiftBottleEnvCfg:
    """Build the lift-bottle configuration for one scene."""
    cfg = LiftBottleEnvCfg()
    cfg.scene.stage = variant.stage_cfg()
    cfg.scene.robot = variant.ur5e_cfg(contact_sensors=True)

    if variant.support_surface is not None:
        cfg.scene.table_support = static_box(
            prim_path="{ENV_REGEX_NS}/TableSupport",
            pos=variant.support_surface.pos,
            size=variant.support_surface.size,
            visible=False,
        )

    for name in SIDE_CAMERAS:
        pose = variant.camera(name)
        setattr(
            cfg.scene,
            name,
            scene_camera(
                prim_path="{ENV_REGEX_NS}/" + name,
                eye=pose.eye,
                target=pose.target,
            ),
        )

    placement = variant.placement(BOTTLE)
    cfg.scene.bottle = usd_object(
        prim_path="{ENV_REGEX_NS}/Bottle",
        usd_path=object_usd_path(BOTTLE_ASSET_ID),
        **placement.spawn_pose(),
    )
    cfg.scene.bottle.spawn.rigid_props.linear_damping = BOTTLE_DAMPING
    cfg.scene.bottle.spawn.rigid_props.angular_damping = BOTTLE_DAMPING
    cfg.events.randomize_bottle.params["pose_range"] = placement.pose_range

    variant.apply_viewer(cfg.viewer)
    return cfg


TASK_IDS = register_scene_variants(
    suite="Gravity",
    task="LiftBottle",
    cfg_factory=lift_bottle_env_cfg,
    variants=SCENE_VARIANTS,
)
