# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Pull a MoDeSuite PBD sheet to expose and lift a book at the counter edge.

The task includes an adapter for legacy PhysX PBD cloth, which uses a separate particle-cloth tensor view from Isaac Lab FEM soft bodies. It exposes the state interface expected by ``InteractiveScene.deformable_objects``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, Any

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import (
    AssetBase,
    AssetBaseCfg,
    DeformableObjectCfg,
    RigidObject,
    RigidObjectCfg,
)
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass
from isaacsim.core.simulation_manager import SimulationManager
from pxr import PhysxSchema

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
    BOOK,
    MODESUITE_SHEET,
    MODESUITE_SHEET_HANDLE,
    ROBOCASA_FRONT_COUNTER_NEAR_EDGE_Y,
    WRIST_MOUNT,
    lift_book_with_cloth_task_variants,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

BOOK_ASSET_ID = "robotwin/book/book-1"
"""Textured book in the shared object dataset; preserve its authored mass and physics."""

MODESUITE_SHEET_ASSET_ID = "modesuite/sheet/sheet-half-scale-physics-v2"
"""Prepared sheet USD with its scale, particle physics and handle attachment already authored."""

BOOK_COLLIDER_HALF_EXTENTS_M = (0.0819397, 0.108662, 0.0278147)
"""Half extents of the book's authored box collider as (x, y, z), in meters."""

BOOK_COLLIDER_CENTER_Z_M = -0.0252441
"""Collider-center height relative to the book root, in meters."""

BOOK_ORIGIN_TO_BOTTOM_M = BOOK_COLLIDER_HALF_EXTENTS_M[2] - BOOK_COLLIDER_CENTER_Z_M
"""Vertical distance from the book root to its bottom face, in meters."""

MODESUITE_SHEET_SCALE = 0.5
"""Uniform geometric scale already baked into the downloaded sheet."""

BOOK_GRASP_OVERHANG_M = 0.05
"""Required book length beyond the counter edge, leaving room for the gripper pads."""

BOOK_LIFT_CLEARANCE_M = 0.06
"""Required book-root lift above its initial resting height, in meters."""

SCENE_VARIANTS = lift_book_with_cloth_task_variants(
    book_origin_to_bottom_m=BOOK_ORIGIN_TO_BOTTOM_M,
    sheet_scale=MODESUITE_SHEET_SCALE,
)

BOOK_EXPOSED_CENTER_Y = ROBOCASA_FRONT_COUNTER_NEAR_EDGE_Y + BOOK_GRASP_OVERHANG_M - BOOK_COLLIDER_HALF_EXTENTS_M[1]
MODESUITE_SHEET_PULL_DISTANCE_M = BOOK_EXPOSED_CENTER_Y - SCENE_VARIANTS[0].placement(BOOK).pos[1]
"""Sheet travel that exposes the required book overhang."""

MODESUITE_SHEET_HANDLE_TARGET_Y = (
    SCENE_VARIANTS[0].placement(MODESUITE_SHEET_HANDLE).pos[1] + MODESUITE_SHEET_PULL_DISTANCE_M
)
BOOK_LIFT_HEIGHT = SCENE_VARIANTS[0].placement(BOOK).pos[2] + BOOK_LIFT_CLEARANCE_M

MODESUITE_SHEET_PRIM = "{ENV_REGEX_NS}/MoDeSuiteSheet"
MODESUITE_CLOTH_PRIM = MODESUITE_SHEET_PRIM + "/Cloth"
MODESUITE_HANDLE_PRIM = MODESUITE_SHEET_PRIM + "/Handle/handle"
SHEET_HANDLE = "sheet_handle"
"""Scene entity name used to track the attached handle."""

SIDE_CAMERAS = ("side_cam_left", "side_cam_right")
WRIST_CAMERA = "wrist_cam"

GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 0.7
GRIPPER_MIN_EFFORT = 2
GRIPPER_MAX_EFFORT = 40
ROBOT_MAX_DEPENETRATION_VELOCITY_M_S = 1.0
ROBOT_SOLVER_POSITION_ITERATIONS = 36
ROBOT_SOLVER_VELOCITY_ITERATIONS = 4
GRIPPER_INITIAL_TOOL_AXIS_ROTATION_RAD = 0.5 * math.pi
"""Initial wrist-3 angle, rotating the finger orientation 90 degrees about the tool axis."""


logger = logging.getLogger(__name__)


class ParticleClothData:
    """Particle positions and velocities exposed with Isaac Lab deformable-state names."""

    def __init__(self, root_physx_view: Any, device: str):
        self.device = device
        self._root_physx_view = root_physx_view
        self.default_nodal_state_w: torch.Tensor | None = None

    def update(self, dt: float) -> None:
        """Keep the same update contract as other Isaac Lab asset data containers."""

    @property
    def nodal_pos_w(self) -> torch.Tensor:
        """Particle positions in the simulation world frame, shaped ``(N, particles, 3)``."""
        return self._root_physx_view.get_positions().view(self._root_physx_view.count, -1, 3)

    @property
    def nodal_vel_w(self) -> torch.Tensor:
        """Particle velocities in the simulation world frame, shaped ``(N, particles, 3)``."""
        return self._root_physx_view.get_velocities().view(self._root_physx_view.count, -1, 3)

    @property
    def nodal_state_w(self) -> torch.Tensor:
        """Particle state ``[position, velocity]`` in the simulation world frame."""
        return torch.cat((self.nodal_pos_w, self.nodal_vel_w), dim=-1)

    @property
    def root_pos_w(self) -> torch.Tensor:
        """Mean particle position, useful as a compact cloth position."""
        return self.nodal_pos_w.mean(dim=1)

    @property
    def root_vel_w(self) -> torch.Tensor:
        """Mean particle velocity, useful as a compact cloth velocity."""
        return self.nodal_vel_w.mean(dim=1)


class ParticleCloth(AssetBase):
    """Manage a USD-authored PBD cloth through ``create_particle_cloth_view``.

    The configured prim must already carry ``PhysxParticleClothAPI``. A containing USD can therefore be
    spawned as an ``AssetBaseCfg`` immediately before this asset, preserving its particle system, PBD
    material, and rigid attachments without rewriting the source USD.
    """

    cfg: ParticleClothCfg

    def __init__(self, cfg: ParticleClothCfg):
        self._root_physx_view = None
        self._data = None
        super().__init__(cfg)

    @property
    def data(self) -> ParticleClothData:
        return self._data

    @property
    def num_instances(self) -> int:
        return self.root_physx_view.count

    @property
    def num_bodies(self) -> int:
        return 1

    @property
    def root_physx_view(self) -> Any:
        """Low-level PhysX particle-cloth tensor view."""
        return self._root_physx_view

    @property
    def max_particles_per_cloth(self) -> int:
        return self.root_physx_view.max_particles_per_cloth

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Reset internal buffers; this adapter reads state directly from PhysX."""

    def write_data_to_sim(self) -> None:
        """Write buffered commands; particle state writes are immediate in this adapter."""

    def update(self, dt: float) -> None:
        self._data.update(dt)

    def write_nodal_state_to_sim(self, nodal_state: torch.Tensor, env_ids: Sequence[int] | None = None) -> None:
        """Write particle positions and velocities for selected environment instances."""
        self.write_nodal_pos_to_sim(nodal_state[..., :3], env_ids=env_ids)
        self.write_nodal_velocity_to_sim(nodal_state[..., 3:], env_ids=env_ids)

    def write_nodal_pos_to_sim(self, nodal_pos: torch.Tensor, env_ids: Sequence[int] | None = None) -> None:
        """Write particle world positions for selected environment instances."""
        buffer_ids, physx_ids = self._resolve_env_ids(env_ids)
        positions = self.data.nodal_pos_w.clone()
        self._validate_state_shape("nodal_pos", nodal_pos, positions[buffer_ids])
        positions[buffer_ids] = nodal_pos.to(device=self.device, dtype=positions.dtype)
        self.root_physx_view.set_positions(positions, physx_ids)

    def write_nodal_velocity_to_sim(self, nodal_velocity: torch.Tensor, env_ids: Sequence[int] | None = None) -> None:
        """Write particle world velocities for selected environment instances."""
        buffer_ids, physx_ids = self._resolve_env_ids(env_ids)
        velocities = self.data.nodal_vel_w.clone()
        self._validate_state_shape("nodal_velocity", nodal_velocity, velocities[buffer_ids])
        velocities[buffer_ids] = nodal_velocity.to(device=self.device, dtype=velocities.dtype)
        self.root_physx_view.set_velocities(velocities, physx_ids)

    def _initialize_impl(self) -> None:
        matching_prims = sim_utils.find_matching_prims(self.cfg.prim_path)
        invalid_prims = [
            prim.GetPath().pathString for prim in matching_prims if not prim.HasAPI(PhysxSchema.PhysxParticleClothAPI)
        ]
        if invalid_prims:
            raise RuntimeError(
                f"ParticleCloth requires PhysxParticleClothAPI on every matched prim. Missing on: {invalid_prims}."
            )

        self._physics_sim_view = SimulationManager.get_physics_sim_view()
        prim_path_expr = self.cfg.prim_path.replace(".*", "*")
        self._root_physx_view = self._physics_sim_view.create_particle_cloth_view(prim_path_expr)
        if self._root_physx_view._backend is None or self._root_physx_view.count == 0:
            raise RuntimeError(
                f"Failed to create a PhysX particle-cloth view for '{self.cfg.prim_path}'. "
                "Particle cloth requires the CUDA physics pipeline in Isaac Sim 5.1."
            )
        if self._root_physx_view.count != len(matching_prims):
            raise RuntimeError(
                f"Particle-cloth view matched {self._root_physx_view.count} instances, but the USD stage "
                f"contains {len(matching_prims)} matching prims for '{self.cfg.prim_path}'."
            )

        self._ALL_INDICES = torch.arange(self.num_instances, dtype=torch.long, device=self.device)
        self._data = ParticleClothData(self.root_physx_view, self.device)
        default_positions = self.data.nodal_pos_w.clone()
        default_velocities = torch.zeros_like(default_positions)
        self._data.default_nodal_state_w = torch.cat((default_positions, default_velocities), dim=-1)
        logger.info(
            "Particle cloth initialized at %s (%d instances, %d particles each).",
            self.cfg.prim_path,
            self.num_instances,
            self.max_particles_per_cloth,
        )

    def _resolve_env_ids(self, env_ids: Sequence[int] | None) -> tuple[slice | torch.Tensor, torch.Tensor]:
        if env_ids is None:
            return slice(None), self._ALL_INDICES
        if isinstance(env_ids, slice):
            indices = self._ALL_INDICES[env_ids]
        elif isinstance(env_ids, torch.Tensor):
            indices = env_ids.to(device=self.device, dtype=torch.long)
        else:
            indices = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        return indices, indices

    @staticmethod
    def _validate_state_shape(name: str, value: torch.Tensor, expected: torch.Tensor) -> None:
        if value.shape != expected.shape:
            raise ValueError(f"Expected {name} shape {tuple(expected.shape)}, received {tuple(value.shape)}.")

    def _invalidate_initialize_callback(self, event) -> None:
        super()._invalidate_initialize_callback(event)
        self._root_physx_view = None
        self._data = None


@configclass
class ParticleClothCfg(DeformableObjectCfg):
    """Configuration routed through Isaac Lab's deformable-object scene lifecycle."""

    class_type: type = ParticleCloth


@configclass
class LiftBookWithClothSceneCfg(StagedSceneCfg):
    """RoboCasa scene plus the managed cloth, its attached handle, and the book."""

    # Declaration order matters: spawn the complete USD before creating views for its child prims.
    modesuite_sheet_usd: AssetBaseCfg = MISSING
    sheet: ParticleClothCfg = MISSING
    sheet_handle: RigidObjectCfg = MISSING
    book: RigidObjectCfg = MISSING

    side_cam_left: CameraCfg = MISSING
    side_cam_right: CameraCfg = MISSING
    wrist_cam: CameraCfg = WRIST_MOUNT.camera_cfg()
    finger_contact: ContactSensorCfg = contact_sensor(
        prim_path="{ENV_REGEX_NS}/Robot/" + UR5E_FINGER_PRIM_PATTERN,
    )


@configclass
class LiftBookWithClothActionsCfg:
    """Relative end-effector pose and Robotiq open/close and force actions."""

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
class LiftBookWithClothObservationsCfg(ProprioObservationsCfg):
    """Robot and book state, wrist wrench, and three views of the cloth workspace."""

    @configclass
    class PolicyCfg(ProprioObservationsCfg.PolicyCfg):
        object_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg(BOOK)})
        object_quat = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg(BOOK)})
        wrist_ft = ObsTerm(
            func=mdp.wrist_wrench,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[UR5E_EE_BODY_NAME])},
        )

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class ImagesCfg(ObsGroup):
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


def sheet_pulled_to_expose_book(
    env: ManagerBasedRLEnv,
    sheet_handle_cfg: SceneEntityCfg,
    book_cfg: SceneEntityCfg,
    min_sheet_handle_y: float,
    min_book_center_y: float,
) -> torch.Tensor:
    """True when the sheet and book have both reached their robot-side y targets.

    Positions are measured in each environment's local frame. Requiring the book target as well as
    the attached handle target prevents cloth stretch or book slip from counting as a completed pull.
    """
    sheet_handle: RigidObject = env.scene[sheet_handle_cfg.name]
    book: RigidObject = env.scene[book_cfg.name]
    sheet_handle_y = sheet_handle.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    book_center_y = book.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    return (sheet_handle_y >= min_sheet_handle_y) & (book_center_y >= min_book_center_y)


@configclass
class LiftBookWithClothTerminationsCfg(TimeOutTerminationsCfg):
    """Require the sheet pull, 5 cm book overhang, and 6 cm book lift together."""

    success = DoneTerm(
        func=mdp.all_of,
        params={
            "terms": [
                {
                    "func": sheet_pulled_to_expose_book,
                    "params": {
                        "sheet_handle_cfg": SceneEntityCfg(SHEET_HANDLE),
                        "book_cfg": SceneEntityCfg(BOOK),
                        "min_sheet_handle_y": MODESUITE_SHEET_HANDLE_TARGET_Y,
                        "min_book_center_y": BOOK_EXPOSED_CENTER_Y,
                    },
                },
                {
                    "func": mdp.object_lifted,
                    "params": {
                        "asset_cfg": SceneEntityCfg(BOOK),
                        "min_height": BOOK_LIFT_HEIGHT,
                    },
                },
            ]
        },
    )


@configclass
class LiftBookWithClothEnvCfg(SceneEnvCfg):
    """Environment for pulling the particle cloth and lifting its book."""
    wrist_camera_body_name: str = WRIST_MOUNT.body_name

    scene: LiftBookWithClothSceneCfg = LiftBookWithClothSceneCfg(num_envs=1, env_spacing=10.0, replicate_physics=False)
    actions: LiftBookWithClothActionsCfg = LiftBookWithClothActionsCfg()
    observations: LiftBookWithClothObservationsCfg = LiftBookWithClothObservationsCfg()
    events: ResetEventCfg = ResetEventCfg()
    terminations: LiftBookWithClothTerminationsCfg = LiftBookWithClothTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = 8
        self.sim.dt = 1 / 240
        self.sim.render_interval = self.decimation


def lift_book_with_cloth_env_cfg(variant: SceneVariant) -> LiftBookWithClothEnvCfg:
    """Build the lift-book-with-cloth environment for one scene variant."""
    cfg = LiftBookWithClothEnvCfg()
    cfg.scene.stage = variant.stage_cfg()
    robot_cfg = variant.ur5e_cfg(contact_sensors=True)
    robot_cfg.spawn.rigid_props.max_depenetration_velocity = ROBOT_MAX_DEPENETRATION_VELOCITY_M_S
    robot_cfg.spawn.articulation_props.solver_position_iteration_count = ROBOT_SOLVER_POSITION_ITERATIONS
    robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = ROBOT_SOLVER_VELOCITY_ITERATIONS
    cfg.scene.robot = robot_cfg
    cfg.scene.robot.init_state.joint_pos = {
        **cfg.scene.robot.init_state.joint_pos,
        "wrist_3_joint": GRIPPER_INITIAL_TOOL_AXIS_ROTATION_RAD,
    }

    for name in SIDE_CAMERAS:
        pose = variant.camera(name)
        setattr(
            cfg.scene,
            name,
            scene_camera(prim_path="{ENV_REGEX_NS}/" + name, eye=pose.eye, target=pose.target),
        )

    placement = variant.placement(MODESUITE_SHEET)
    cfg.scene.modesuite_sheet_usd = AssetBaseCfg(
        prim_path=MODESUITE_SHEET_PRIM,
        init_state=AssetBaseCfg.InitialStateCfg(**placement.spawn_pose()),
        spawn=sim_utils.UsdFileCfg(usd_path=object_usd_path(MODESUITE_SHEET_ASSET_ID)),
    )
    cfg.scene.sheet = ParticleClothCfg(
        prim_path=MODESUITE_CLOTH_PRIM,
        spawn=None,
    )
    cfg.scene.sheet_handle = modesuite_sheet_handle_cfg(variant.placement(MODESUITE_SHEET_HANDLE))
    book_placement = variant.placement(BOOK)
    cfg.scene.book = usd_object(
        prim_path="{ENV_REGEX_NS}/Book",
        usd_path=object_usd_path(BOOK_ASSET_ID),
        **book_placement.spawn_pose(),
    )

    variant.apply_viewer(cfg.viewer)
    return cfg


def modesuite_sheet_handle_cfg(placement: ObjectPlacement) -> RigidObjectCfg:
    """Track the authored handle while preserving its reset pose in the environment frame."""
    return RigidObjectCfg(
        prim_path=MODESUITE_HANDLE_PRIM,
        init_state=RigidObjectCfg.InitialStateCfg(**placement.spawn_pose()),
        spawn=None,
    )


TASK_IDS = register_scene_variants(
    suite="Friction",
    task="LiftBookWithCloth",
    cfg_factory=lift_book_with_cloth_env_cfg,
    variants=SCENE_VARIANTS,
)
