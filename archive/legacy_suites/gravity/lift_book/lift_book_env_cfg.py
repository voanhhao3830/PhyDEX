# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lift-book task: pick a flat, wide book off the RoboCasa kitchen counter.

The task adds the book and, in designated scene variants, a low glass barrier near the existing
counter edge. The downloaded room supplies the work surface and all surrounding furniture.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_contrib.sensors.tacsl_sensor import VisuoTactileSensorCfg
from pxr import Gf, UsdGeom

from ....assets.objects import object_usd_path, static_box, static_glass_box, usd_object
from ....assets.robots import (
    UR5E_ARM_JOINT_NAMES,
    UR5E_EE_BODY_NAME,
    UR5E_FINGER_PRIM_PATTERN,
    UR5E_TCP_OFFSET,
)
from ....assets.sensors import (
    contact_sensor,
    gelsight_r15_camera_prim,
    gelsight_r15_sensor,
    scene_camera,
)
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
from .scenes import WRIST_MOUNT, LiftBookSceneVariant, lift_book_task_variants

##
# Objects the task needs, in every scene it is played in.
##

BOOK = "book"
"""Scene entity name of the book being lifted - the one manipulable object in this task."""

BOOK_ASSET_ID = "robotwin/book/book-1"
"""Textured book in the shared object dataset; preserve its authored mass and physics."""

GLASS_WALL = "glass_wall"
"""Optional low glass barrier running along the outer edge of the kitchen counter."""

COUNTER_SURFACE_HEIGHT = 0.92
"""Authored top surface of the existing RoboCasa front counter, in meters above the floor."""


SIDE_CAMERAS = ("side_cam_left", "side_cam_right")
"""Scene entity names of the two fixed workspace cameras. Their poses come from the scene variant."""

WRIST_CAMERA = "wrist_cam"
"""Scene entity name of the camera riding on the arm."""

FINGER_CONTACT = "finger_contact"
"""Scene entity name of the contact sensor covering both gripper pads."""

TACTILE_SENSORS = {"left": "tactile_left", "right": "tactile_right"}
"""Scene entity names of the two GelSight R1.5 TacSL sensors."""

GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 0.7
GRIPPER_MIN_EFFORT = 2
GRIPPER_MAX_EFFORT = 20


def apply_visual_offset(
    prim: UsdGeom.Xformable,
    offset: tuple[float, float, float],
) -> None:
    """Set a named local translation without disturbing authored transform operations."""
    offset_op = next(
        (op for op in prim.GetOrderedXformOps() if op.GetOpName() == "xformOp:translate:visualOffset"),
        None,
    )
    if offset_op is None:
        offset_op = prim.AddTranslateOp(opSuffix="visualOffset")
    offset_op.Set(Gf.Vec3d(*offset))


@sim_utils.clone
def _spawn_usd_with_visual_offset(
    prim_path: str,
    cfg: VisualOffsetUsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn a USD asset and offset one visual-only child relative to its collider."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    visual_prim_path = f"{prim_path}/{cfg.visual_prim_path.lstrip('/')}"
    visual_prim = sim_utils.get_current_stage().GetPrimAtPath(visual_prim_path)
    if not visual_prim.IsValid():
        raise RuntimeError(f"Visual prim does not exist: '{visual_prim_path}'.")
    if not visual_prim.IsA(UsdGeom.Xformable):
        raise TypeError(f"Visual prim is not transformable: '{visual_prim_path}'.")
    apply_visual_offset(UsdGeom.Xformable(visual_prim), cfg.visual_offset)
    return prim


@configclass
class VisualOffsetUsdFileCfg(sim_utils.UsdFileCfg):
    """USD file whose visual geometry needs a local alignment correction."""

    func: Callable = _spawn_usd_with_visual_offset

    visual_prim_path: str = "Visuals"
    """Path of the visual child, relative to the spawned asset root."""

    visual_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Local translation applied to the visual child, in meters."""


##
# Scene definition.
##


@configclass
class LiftBookSceneCfg(StagedSceneCfg):
    """The base scene plus the book and optional glass barrier this task adds to it."""

    # optional invisible collider reinforcing a scene-authored work surface
    table_support: AssetBaseCfg | None = None
    # the one manipulable object: the book
    book: RigidObjectCfg = MISSING
    # an optional low barrier near the counter edge, present only in variants that place it
    glass_wall: AssetBaseCfg | None = None

    # sensors: two fixed views of the workspace, one on the wrist, and force on the gripper pads
    side_cam_left: CameraCfg = MISSING
    side_cam_right: CameraCfg = MISSING
    wrist_cam: CameraCfg = WRIST_MOUNT.camera_cfg()
    finger_contact: ContactSensorCfg = contact_sensor(
        prim_path="{ENV_REGEX_NS}/Robot/" + UR5E_FINGER_PRIM_PATTERN,
    )
    tactile_left_camera_prim: AssetBaseCfg = gelsight_r15_camera_prim(prim_path="{ENV_REGEX_NS}/tactile_left_cam")
    tactile_right_camera_prim: AssetBaseCfg = gelsight_r15_camera_prim(prim_path="{ENV_REGEX_NS}/tactile_right_cam")
    # TacSL uses the sensor prim's parent as the elastomer body, so attach it to the existing finger link.
    tactile_left: VisuoTactileSensorCfg = gelsight_r15_sensor(
        prim_path="{ENV_REGEX_NS}/Robot/left_inner_finger/tactile_sensor",
        camera_prim_path="{ENV_REGEX_NS}/tactile_left_cam",
    )
    tactile_right: VisuoTactileSensorCfg = gelsight_r15_sensor(
        prim_path="{ENV_REGEX_NS}/Robot/right_inner_finger/tactile_sensor",
        camera_prim_path="{ENV_REGEX_NS}/tactile_right_cam",
    )


##
# MDP settings.
##


@configclass
class LiftBookActionsCfg:
    """Action specifications for the MDP.

    Eight numbers: a six-axis end-effector pose delta, then the gripper's open/close and squeeze
    force commands. Relative pose control matches the command produced by the data-collection
    devices.

    Inverse kinematics rather than operational-space control: IK solves for joint positions and
    hands them to the arm's own position servo, which tracks a commanded pose stiffly and
    predictably. That costs the compliance OSC gives - the arm will not yield when it presses on
    something - but it needs no gain tuning and does not fight the actuators the asset ships with.

    Note:
        IK is a *position* controller, so the arm actuators must keep their stiffness. Zeroed
        actuator gains leave the joint targets with nothing to act on and the arm simply sags.
    """

    arm = mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=UR5E_ARM_JOINT_NAMES,
        body_name=UR5E_EE_BODY_NAME,
        body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=UR5E_TCP_OFFSET),
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            # relative, so the 6-number delta the device produces is consumed as-is
            use_relative_mode=True,
            # damped least squares: stays well behaved near singularities, where a plain
            # pseudo-inverse throws the arm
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
class LiftBookObservationsCfg(ProprioObservationsCfg):
    """Observations for the MDP: proprioception, plus the pose of the book being lifted."""

    @configclass
    class PolicyCfg(ProprioObservationsCfg.PolicyCfg):
        """Observations for the policy group."""

        object_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg(BOOK)})
        object_quat = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg(BOOK)})
        wrist_ft = ObsTerm(
            func=mdp.wrist_wrench,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[UR5E_EE_BODY_NAME])},
        )

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class ImagesCfg(ObsGroup):
        """Camera images, kept in their own group.

        Images cannot be concatenated with the proprioceptive vector, so ``concatenate_terms`` is
        off and each camera stays a separate entry in the observation dictionary.
        """

        side_left = ObsTerm(
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg(SIDE_CAMERAS[0]), "data_type": "rgb", "normalize": False},
        )
        side_right = ObsTerm(
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg(SIDE_CAMERAS[1]), "data_type": "rgb", "normalize": False},
        )
        wrist = ObsTerm(
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg(WRIST_CAMERA), "data_type": "rgb", "normalize": False},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    images: ImagesCfg = ImagesCfg()

    @configclass
    class TactileCfg(ObsGroup):
        """GelSight observations, kept separate so images and vectors stay named terms."""

        left = ObsTerm(
            func=mdp.tactile_rgb_image,
            params={"sensor_cfg": SceneEntityCfg(TACTILE_SENSORS["left"])},
        )
        right = ObsTerm(
            func=mdp.tactile_rgb_image,
            params={"sensor_cfg": SceneEntityCfg(TACTILE_SENSORS["right"])},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    tactile: TactileCfg = TactileCfg()


@configclass
class LiftBookEventCfg(ResetEventCfg):
    """Events for the MDP.

    Terms run in declaration order, so the inherited ``reset_scene`` puts everything back first and
    the book is jittered afterwards. ``pose_range`` is per-scene and gets filled in by
    :func:`lift_book_env_cfg`.
    """

    randomize_book = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg(BOOK),
        },
    )


BOOK_LIFT_HEIGHT = 1.0331
"""Book-root height that lifts it 6 cm and clears the optional barrier at the counter edge."""


@configclass
class LiftBookTerminationsCfg(TimeOutTerminationsCfg):
    """Termination terms for the MDP.

    The task succeeds when the book's root is above :obj:`BOOK_LIFT_HEIGHT`, i.e. its bottom face
    has cleared the optional glass barrier rather than merely being shoved across the counter.
    Height is measured from the environment origin (the floor), which is what
    :func:`~ExtrinsicDexterity.envs.mdp.object_lifted` reports.

    The term must be named ``success``. The collector reads it by that name, removes it so it never
    ends an episode by itself, and evaluates it each step to label the demonstration.
    """

    success = DoneTerm(
        func=mdp.object_lifted,
        params={
            "asset_cfg": SceneEntityCfg(BOOK),
            "min_height": BOOK_LIFT_HEIGHT,
        },
    )


##
# Environment configuration.
##


@configclass
class LiftBookEnvCfg(SceneEnvCfg):
    """Environment configuration for the lift-book task.

    ``scene.stage``, ``scene.robot`` and ``scene.book`` are left unset here and filled in per
    scene by :func:`lift_book_env_cfg`.
    """
    wrist_camera_body_name: str = WRIST_MOUNT.body_name

    scene: LiftBookSceneCfg = LiftBookSceneCfg(num_envs=1, env_spacing=10.0)
    actions: LiftBookActionsCfg = LiftBookActionsCfg()
    observations: LiftBookObservationsCfg = LiftBookObservationsCfg()
    events: LiftBookEventCfg = LiftBookEventCfg()
    terminations: LiftBookTerminationsCfg = LiftBookTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # room-sized scenes are heavy to render, so step the physics finer than the render
        self.decimation = 4
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation


def lift_book_env_cfg(variant: LiftBookSceneVariant) -> LiftBookEnvCfg:
    """Build the lift-book configuration for one scene."""
    cfg = LiftBookEnvCfg()
    cfg.scene.stage = variant.stage_cfg()
    cfg.scene.robot = variant.ur5e_cfg(contact_sensors=True, gelsight=True)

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
            scene_camera(prim_path="{ENV_REGEX_NS}/" + name, eye=pose.eye, target=pose.target),
        )

    placement = variant.placement(BOOK)
    cfg.scene.book = usd_object(
        prim_path="{ENV_REGEX_NS}/Book",
        usd_path=object_usd_path(BOOK_ASSET_ID),
        **placement.spawn_pose(),
    )
    if variant.book_visual_offset is not None:
        book_spawn = cfg.scene.book.spawn
        cfg.scene.book.spawn = VisualOffsetUsdFileCfg(
            usd_path=book_spawn.usd_path,
            rigid_props=book_spawn.rigid_props,
            collision_props=book_spawn.collision_props,
            visual_offset=variant.book_visual_offset,
        )
    cfg.events.randomize_book.params["pose_range"] = placement.pose_range

    glass_wall_placement = variant.objects.get(GLASS_WALL)
    if glass_wall_placement is not None:
        cfg.scene.glass_wall = static_glass_box(
            prim_path="{ENV_REGEX_NS}/GlassWall",
            size=variant.glass_wall_size,
            **glass_wall_placement.spawn_pose(),
        )

    variant.apply_viewer(cfg.viewer)
    return cfg


TASK_IDS = register_scene_variants(
    suite="Gravity",
    task="LiftBook",
    cfg_factory=lift_book_env_cfg,
    variants=lift_book_task_variants(),
)
