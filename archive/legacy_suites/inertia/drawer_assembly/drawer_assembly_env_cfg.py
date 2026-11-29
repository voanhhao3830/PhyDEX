# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# Copyright (c) 2024-2026, The UW Lab Project Developers (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# SPDX-License-Identifier: BSD-3-Clause

"""Place UWLab's movable drawer into the bottom compartment of its fixed cabinet."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    euler_xyz_from_quat,
    subtract_frame_transforms,
    wrap_to_pi,
)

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
from ....envs.scene_variant import SceneVariant
from ....utils.registration import register_scene_variants
from ....utils.settings import setting
from .scenes import SCENE_VARIANTS, WRIST_MOUNT

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


DRAWER_ASSET_ID = "uwlab/drawer/drawer-bottom"
CABINET_ASSET_ID = "uwlab/drawer/drawer-box"
# From DrawerBox/metadata.yaml: drawer root relative to cabinet root, in meters.
ASSEMBLED_OFFSET = (0.0, 0.017437, -0.037283)
POSITION_THRESHOLD = 0.005
ORIENTATION_THRESHOLD = 0.025


def assembly_aligned(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_cfg: SceneEntityCfg,
    assembled_offset: tuple[float, float, float],
    position_threshold: float,
    orientation_threshold: float,
) -> torch.Tensor:
    """UWLab assembly success: root distance and relative roll/pitch alignment.

    ``assembled_offset`` is the desired movable-part root position in the receiving part's frame, in meters. The drawer and cabinet have identity assembly-frame rotations and zero movable-part assembly offsets. Following UWLab's TaskCommand, the orientation error is abs(wrapped roll) + abs(wrapped pitch) in radians; yaw is not tested. The receiving part's current pose is used, including reset randomization and vectorized environment offsets.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    relative_pos, relative_quat = subtract_frame_transforms(
        target.data.root_pos_w,
        target.data.root_quat_w,
        asset.data.root_pos_w,
        asset.data.root_quat_w,
    )
    offset = relative_pos.new_tensor(assembled_offset)
    position_error = torch.linalg.vector_norm(relative_pos - offset, dim=-1)
    roll, pitch, _ = euler_xyz_from_quat(relative_quat)
    orientation_error = wrap_to_pi(roll).abs() + wrap_to_pi(pitch).abs()
    return (position_error < position_threshold) & (orientation_error < orientation_threshold)


@configclass
class DrawerAssemblySceneCfg(StagedSceneCfg):
    """A movable part and a fixed receiving part on the downloaded work surface."""

    insertive_object: RigidObjectCfg = MISSING
    receptive_object: RigidObjectCfg = MISSING
    side_cam_left: CameraCfg = MISSING
    side_cam_right: CameraCfg = MISSING
    wrist_cam: CameraCfg = WRIST_MOUNT.camera_cfg()
    finger_contact: ContactSensorCfg = contact_sensor(
        prim_path="{ENV_REGEX_NS}/Robot/" + UR5E_FINGER_PRIM_PATTERN,
    )


@configclass
class DrawerAssemblyActionsCfg:
    """Eight device values: relative TCP pose, gripper open/close, then grip effort."""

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
        open_command_expr={"finger_joint": 0.0},
        close_command_expr={"finger_joint": 0.7},
        min_effort=2.0,
        max_effort=20.0,
    )


@configclass
class DrawerAssemblyObservationsCfg(ProprioObservationsCfg):
    """Robot state, both object poses, wrist wrench and the collector's three RGB views."""

    @configclass
    class PolicyCfg(ProprioObservationsCfg.PolicyCfg):
        object_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("insertive_object")})
        object_quat = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("insertive_object")})
        target_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("receptive_object")})
        target_quat = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("receptive_object")})
        wrist_ft = ObsTerm(
            func=mdp.wrist_wrench,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[UR5E_EE_BODY_NAME])},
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
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg("wrist_cam"), "data_type": "rgb", "normalize": False},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    images: ImagesCfg = ImagesCfg()


@configclass
class DrawerAssemblyEventsCfg(ResetEventCfg):
    """Restore the robot and both parts before applying each part's placement jitter."""

    randomize_insertive_object = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("insertive_object")},
    )
    randomize_receptive_object = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("receptive_object")},
    )


@configclass
class DrawerAssemblyTerminationsCfg(TimeOutTerminationsCfg):
    """The task factory supplies the assembly goal as the collector's named success term."""

    success: DoneTerm = MISSING


@configclass
class DrawerAssemblyEnvCfg(SceneEnvCfg):
    """Reward-free demonstration environment with the existing 30 Hz IK interface."""
    wrist_camera_body_name: str = WRIST_MOUNT.body_name

    scene: DrawerAssemblySceneCfg = DrawerAssemblySceneCfg(num_envs=1, env_spacing=10.0)
    actions: DrawerAssemblyActionsCfg = DrawerAssemblyActionsCfg()
    observations: DrawerAssemblyObservationsCfg = DrawerAssemblyObservationsCfg()
    events: DrawerAssemblyEventsCfg = DrawerAssemblyEventsCfg()
    terminations: DrawerAssemblyTerminationsCfg = DrawerAssemblyTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = 4
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation


def drawer_assembly_env_cfg(variant: SceneVariant) -> DrawerAssemblyEnvCfg:
    """Build the two-part scene with authored SDF colliders and a goal in the receiving part's frame."""
    cfg = DrawerAssemblyEnvCfg()
    cfg.scene.stage = variant.stage_cfg()
    cfg.scene.robot = variant.ur5e_cfg(contact_sensors=True)
    for name in ("side_cam_left", "side_cam_right"):
        pose = variant.camera(name)
        setattr(cfg.scene, name, scene_camera(prim_path="{ENV_REGEX_NS}/" + name, eye=pose.eye, target=pose.target))

    for name, asset_id, prim_name in (
        ("insertive_object", DRAWER_ASSET_ID, "InsertiveObject"),
        ("receptive_object", CABINET_ASSET_ID, "ReceptiveObject"),
    ):
        placement = variant.placement(name)
        asset = usd_object(
            prim_path="{ENV_REGEX_NS}/" + prim_name, usd_path=object_usd_path(asset_id), **placement.spawn_pose()
        )
        # Keep the authored SDF meshes, including the drawer rails.
        asset.spawn.collision_props = None
        asset.spawn.rigid_props.disable_gravity = False
        asset.spawn.rigid_props.kinematic_enabled = name == "receptive_object"
        setattr(cfg.scene, name, asset)
        getattr(cfg.events, "randomize_" + name).params["pose_range"] = dict(placement.pose_range)

    cfg.terminations.success = DoneTerm(
        func=assembly_aligned,
        params={
            "asset_cfg": SceneEntityCfg("insertive_object"),
            "target_cfg": SceneEntityCfg("receptive_object"),
            "assembled_offset": ASSEMBLED_OFFSET,
            "position_threshold": POSITION_THRESHOLD,
            "orientation_threshold": ORIENTATION_THRESHOLD,
        },
    )
    variant.apply_viewer(cfg.viewer)
    return cfg


TASK_IDS = register_scene_variants(
    suite="Inertia",
    task="DrawerAssembly",
    cfg_factory=drawer_assembly_env_cfg,
    variants=SCENE_VARIANTS,
)
