# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Throw an initially grasped RoboTwin ball into an open, fixed box."""

from __future__ import annotations

import math
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import Articulation, AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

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
from ....envs.scene_variant import SceneVariant
from ....utils.registration import register_scene_variants
from ....utils.settings import setting
from .scenes import (
    BOX_FLOOR_HEIGHT,
    BOX_INNER_HALF_EXTENTS,
    BOX_PARTS,
    BOX_RIM_HEIGHT,
    SCENE_VARIANTS,
    WRIST_MOUNT,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

BALL_ASSET_ID = "robotwin/ball/table-tennis-1"
BALL_RADIUS = 0.025
# Pad contact region in the wrist_3_link frame, after closing around the 50 mm ball.
GRASP_OFFSET = (0.0, 0.002, 0.158)
INITIAL_FINGER_ANGLE = 0.35


def reset_ball_in_gripper(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    robot_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
) -> None:
    """Place a free rigid ball at the reset hand pose and engage the closing drive.

    Runs after reset_scene_to_default. Reading body_link_pose_w performs fresh forward kinematics after the joint-state write, so a reset never uses the previous episode's wrist pose. No attachment or velocity injection is used: finger contact must hold and accelerate the ball.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    ids = slice(None) if env_ids is None else env_ids
    wrist = robot.data.body_link_pose_w[ids, robot_cfg.body_ids[0]]
    offset = wrist.new_tensor(GRASP_OFFSET).expand(wrist.shape[0], -1)
    state = ball.data.default_root_state[ids].clone()
    state[:, :3] = wrist[:, :3] + quat_apply(wrist[:, 3:7], offset)
    state[:, 3:7] = wrist[:, 3:7]
    state[:, 7:] = 0.0
    ball.write_root_state_to_sim(state, env_ids=env_ids)
    target = wrist.new_full((wrist.shape[0], 1), 0.7)
    robot.set_joint_position_target(target, joint_ids=robot_cfg.joint_ids, env_ids=env_ids)


def ball_settled_in_box(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
    box_pos: tuple[float, float, float],
    box_yaw: float,
) -> torch.Tensor:
    """Require the whole ball below the rim, moving slowly, and clear of the hand.

    Box coordinates are relative to each environment origin, dimensions in meters, and the speed threshold is 0.1 m/s. Merely passing over the opening or holding the ball inside it is not success.
    """
    ball: RigidObject = env.scene[ball_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    relative = ball.data.root_pos_w - env.scene.env_origins - ball.data.root_pos_w.new_tensor(box_pos)
    c, s = math.cos(box_yaw), math.sin(box_yaw)
    x = c * relative[:, 0] + s * relative[:, 1]
    y = -s * relative[:, 0] + c * relative[:, 1]
    inside = (x.abs() < BOX_INNER_HALF_EXTENTS[0] - BALL_RADIUS) & (y.abs() < BOX_INNER_HALF_EXTENTS[1] - BALL_RADIUS)
    # One millimeter allows contact-solver penetration at the floor; the top must remain below the rim.
    inside &= (relative[:, 2] >= BOX_FLOOR_HEIGHT + BALL_RADIUS - 0.001) & (
        relative[:, 2] < BOX_RIM_HEIGHT - BALL_RADIUS
    )
    # The collector extracts this term before manager initialization, so body_ids may be unresolved.
    wrist_id = robot.body_names.index(UR5E_EE_BODY_NAME)
    wrist = robot.data.body_link_pose_w[:, wrist_id]
    grasp = wrist[:, :3] + quat_apply(wrist[:, 3:7], wrist.new_tensor(GRASP_OFFSET).expand(wrist.shape[0], -1))
    released = torch.linalg.vector_norm(ball.data.root_pos_w - grasp, dim=-1) > 2 * BALL_RADIUS + 0.02
    settled = torch.linalg.vector_norm(ball.data.root_lin_vel_w, dim=-1) < 0.1
    return inside & released & settled


@configclass
class ThrowBallIntoBoxSceneCfg(StagedSceneCfg):
    ball: RigidObjectCfg = MISSING
    box_bottom: AssetBaseCfg = MISSING
    box_left: AssetBaseCfg = MISSING
    box_right: AssetBaseCfg = MISSING
    box_front: AssetBaseCfg = MISSING
    box_back: AssetBaseCfg = MISSING
    side_cam_left: CameraCfg = MISSING
    side_cam_right: CameraCfg = MISSING
    wrist_cam: CameraCfg = WRIST_MOUNT.camera_cfg()
    finger_contact: ContactSensorCfg = contact_sensor(prim_path="{ENV_REGEX_NS}/Robot/" + UR5E_FINGER_PRIM_PATTERN)


@configclass
class ThrowBallIntoBoxActionsCfg:
    """The collector's standard eight values: TCP delta, open/close, grip effort."""

    arm = mdp.HoldLastJointPositionDifferentialIKActionCfg(
        asset_name="robot",
        joint_names=UR5E_ARM_JOINT_NAMES,
        body_name=UR5E_EE_BODY_NAME,
        body_offset=mdp.HoldLastJointPositionDifferentialIKActionCfg.OffsetCfg(pos=UR5E_TCP_OFFSET),
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=True, ik_method=setting("controller.ik_method")
        ),
        scale=1.0,
    )
    gripper = mdp.GripperForceActionCfg(
        asset_name="robot",
        joint_names=["finger_joint"],
        open_command_expr={"finger_joint": 0.0},
        close_command_expr={"finger_joint": 0.7},
        min_effort=2.0,
        max_effort=20.0,
    )


@configclass
class ThrowBallIntoBoxObservationsCfg(ProprioObservationsCfg):
    @configclass
    class PolicyCfg(ProprioObservationsCfg.PolicyCfg):
        object_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("ball")})
        object_quat = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("ball")})
        wrist_ft = ObsTerm(
            func=mdp.wrist_wrench, params={"asset_cfg": SceneEntityCfg("robot", body_names=[UR5E_EE_BODY_NAME])}
        )

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class ImagesCfg(ObsGroup):
        side_left = ObsTerm(
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg("side_cam_left"), "data_type": "rgb", "normalize": False},
        )
        side_right = ObsTerm(
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg("side_cam_right"), "data_type": "rgb", "normalize": False},
        )
        wrist = ObsTerm(
            func=mdp.image, params={"sensor_cfg": SceneEntityCfg("wrist_cam"), "data_type": "rgb", "normalize": False}
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    images: ImagesCfg = ImagesCfg()


@configclass
class ThrowBallIntoBoxEventsCfg(ResetEventCfg):
    grasp_ball = EventTerm(
        func=reset_ball_in_gripper,
        mode="reset",
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names=[UR5E_EE_BODY_NAME], joint_names=["finger_joint"]),
            "ball_cfg": SceneEntityCfg("ball"),
        },
    )


@configclass
class ThrowBallIntoBoxTerminationsCfg(TimeOutTerminationsCfg):
    success: DoneTerm = MISSING


@configclass
class ThrowBallIntoBoxEnvCfg(SceneEnvCfg):
    wrist_camera_body_name: str = WRIST_MOUNT.body_name
    scene: ThrowBallIntoBoxSceneCfg = ThrowBallIntoBoxSceneCfg(num_envs=1, env_spacing=10.0)
    actions: ThrowBallIntoBoxActionsCfg = ThrowBallIntoBoxActionsCfg()
    observations: ThrowBallIntoBoxObservationsCfg = ThrowBallIntoBoxObservationsCfg()
    events: ThrowBallIntoBoxEventsCfg = ThrowBallIntoBoxEventsCfg()
    terminations: ThrowBallIntoBoxTerminationsCfg = ThrowBallIntoBoxTerminationsCfg()
    # Opt in to synchronizing the collector's gripper latch on every reset.
    initial_gripper_closed: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = 4
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        self.sim.physx.enable_ccd = True


def throw_ball_into_box_env_cfg(variant: SceneVariant) -> ThrowBallIntoBoxEnvCfg:
    cfg = ThrowBallIntoBoxEnvCfg()
    cfg.scene.stage = variant.stage_cfg()
    cfg.scene.robot = variant.ur5e_cfg(contact_sensors=True)
    for name in cfg.scene.robot.init_state.joint_pos:
        if name not in UR5E_ARM_JOINT_NAMES:
            # PhysX reverses the right inner-knuckle DOF relative to the driven finger joint.
            cfg.scene.robot.init_state.joint_pos[name] = (
                -INITIAL_FINGER_ANGLE
                if "finger_knuckle" in name or name == "right_inner_knuckle_joint"
                else INITIAL_FINGER_ANGLE
            )
    for name in ("side_cam_left", "side_cam_right"):
        camera = variant.camera(name)
        setattr(cfg.scene, name, scene_camera(prim_path="{ENV_REGEX_NS}/" + name, eye=camera.eye, target=camera.target))

    cfg.scene.ball = usd_object(
        prim_path="{ENV_REGEX_NS}/Ball",
        usd_path=object_usd_path(BALL_ASSET_ID),
        pos=(2.30, -3.0, 1.30),
    )
    cfg.scene.ball.spawn.collision_props = sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0)
    cfg.scene.ball.spawn.rigid_props.disable_gravity = False
    cfg.scene.ball.spawn.rigid_props.linear_damping = 0.0
    cfg.scene.ball.spawn.rigid_props.angular_damping = 0.0

    box = variant.placement("box")
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    for name, (offset, size) in BOX_PARTS.items():
        x, y, z = offset
        pos = (box.pos[0] + c * x - s * y, box.pos[1] + s * x + c * y, box.pos[2] + z)
        setattr(
            cfg.scene,
            "box_" + name,
            static_box(prim_path="{ENV_REGEX_NS}/Box_" + name, pos=pos, size=size, rot=box.rot),
        )
    cfg.terminations.success = DoneTerm(
        func=ball_settled_in_box,
        params={
            "ball_cfg": SceneEntityCfg("ball"),
            "robot_cfg": SceneEntityCfg("robot", body_names=[UR5E_EE_BODY_NAME]),
            "box_pos": box.pos,
            "box_yaw": box.yaw,
        },
    )
    variant.apply_viewer(cfg.viewer)
    return cfg


TASK_IDS = register_scene_variants(
    suite="Inertia",
    task="ThrowBallIntoBox",
    cfg_factory=throw_ball_into_box_env_cfg,
    variants=SCENE_VARIANTS,
    # Global object/joint jitter would separate the ball and fingers after the grasp reset.
    randomize=False,
)
