# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Description of one scene a task is played in.

A task is registered once per scene variant. The variant holds everything that changes from scene
to scene - which scene base to load, where the robot stands, where the camera looks - so that the
task's environment configuration itself stays scene-agnostic.

Tasks that need more per-scene design data (object placements, target regions, ...) subclass
:class:`SceneVariant` and add fields to it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from isaaclab.assets import ArticulationCfg, AssetBaseCfg

from ..assets.robots import ur5e_cfg
from ..assets.scenes import scene_stage_cfg


@dataclass(frozen=True)
class ObjectPlacement:
    """Where one task object sits in one scene, and how far it may be jittered on reset."""

    pos: tuple[float, float, float]
    """Resting position of the object, in the environment frame."""

    yaw: float = 0.0
    """Heading of the object, in radians about the world z-axis."""

    roll: float = 0.0
    pitch: float = 0.0
    """Tilt of the object, in radians about the world x- and y-axes.

    Zero for anything resting flat, which is most things. Non-zero stands an object on an edge or
    a face other than the one its asset was authored on - and note that doing so redirects the
    reset jitter with it, because :func:`~isaaclab.envs.mdp.reset_root_state_uniform` composes its
    ``pose_range`` rotation *after* this one, in the object's own frame rather than the world's.
    """

    pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Reset randomization, as ``{axis: (min, max)}`` *offsets* from :attr:`pos` and :attr:`yaw`.

    Keys are ``x``, ``y``, ``z``, ``roll``, ``pitch``, ``yaw``; missing axes are not randomized.
    Consumed by :func:`~isaaclab.envs.mdp.reset_root_state_uniform`, so keep the ranges inside the
    surface the object rests on.
    """

    @property
    def rot(self) -> tuple[float, float, float, float]:
        """Resting orientation as a ``(w, x, y, z)`` quaternion.

        Built with the same helper the reset event uses, so a placement and the jitter applied on
        top of it are expressed in one convention rather than two that happen to agree at zero.
        """
        import torch
        from isaaclab.utils.math import quat_from_euler_xyz

        quat = quat_from_euler_xyz(
            torch.tensor([self.roll]), torch.tensor([self.pitch]), torch.tensor([self.yaw])
        )[0]
        return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))

    def spawn_pose(self) -> dict:
        """Pose keyword arguments for the object builders in :mod:`ExtrinsicDexterity.assets.objects`."""
        return {"pos": self.pos, "rot": self.rot}


@dataclass(frozen=True)
class CameraPose:
    """Where a fixed scene camera sits and what it looks at, in the environment frame."""

    eye: tuple[float, float, float]
    """Position of the camera."""

    target: tuple[float, float, float]
    """The point it is aimed at - usually the middle of the robot's workspace."""


@dataclass(frozen=True)
class SceneVariant:
    """One scene a task can be played in."""

    slug: str
    """Short, url-safe fragment appended to the task id, e.g. ``"kitchen-1-8"``."""

    collection: str
    """Name of the scene collection, e.g. ``"robocasa"``."""

    scene_id: str
    """Id of the scene inside the collection (its directory name)."""

    stage_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Position of the scene base, in the environment frame."""

    stage_rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    """Orientation of the scene base as a ``(w, x, y, z)`` quaternion."""

    stage_scale: tuple[float, float, float] | None = None
    """Optional scale, for collections that are not authored in meters."""

    robot_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Base position of the robot, in the environment frame."""

    robot_yaw: float = 0.0
    """Base heading of the robot, in radians about the world z-axis."""

    viewer_eye: tuple[float, float, float] | None = None
    """Optional camera position to open the viewport at."""

    viewer_lookat: tuple[float, float, float] | None = None
    """Optional camera target to open the viewport at. Defaults to the robot base."""

    objects: dict[str, ObjectPlacement] = field(default_factory=dict)
    """Where each of the task's objects sits in this scene, keyed by the scene entity name."""

    cameras: dict[str, CameraPose] = field(default_factory=dict)
    """Where each of the task's fixed cameras sits, keyed by the scene entity name.

    Wrist cameras are not listed here: they are parented to a robot link, so their pose is a
    property of the robot rather than of the scene.
    """

    metadata: dict = field(default_factory=dict)
    """Free-form notes about the scene (room type, source, review status, ...)."""

    def camera(self, name: str) -> CameraPose:
        """Look up where one of the task's fixed cameras goes in this scene.

        Raises:
            KeyError: If the scene variant does not place that camera.
        """
        try:
            return self.cameras[name]
        except KeyError:
            raise KeyError(
                f"Scene variant '{self.slug}' does not place the camera '{name}'."
                f" It places: {sorted(self.cameras) or 'none'}."
            ) from None

    def placement(self, name: str) -> ObjectPlacement:
        """Look up where one of the task's objects goes in this scene.

        Raises:
            KeyError: If the scene variant does not place that object. Every scene a task is
                registered in has to place every object the task defines.
        """
        try:
            return self.objects[name]
        except KeyError:
            raise KeyError(
                f"Scene variant '{self.slug}' does not place the object '{name}'."
                f" It places: {sorted(self.objects) or 'nothing'}."
            ) from None

    def stage_cfg(self, prim_path: str = "{ENV_REGEX_NS}/Scene") -> AssetBaseCfg:
        """Asset configuration spawning this variant's scene base."""
        return scene_stage_cfg(
            collection=self.collection,
            scene_id=self.scene_id,
            prim_path=prim_path,
            pos=self.stage_pos,
            rot=self.stage_rot,
            scale=self.stage_scale,
        )

    def ur5e_cfg(
        self,
        prim_path: str = "{ENV_REGEX_NS}/Robot",
        contact_sensors: bool = False,
        gelsight: bool = False,
        pos: tuple[float, float, float] | None = None,
        yaw: float | None = None,
    ) -> ArticulationCfg:
        """Articulation configuration placing a UR5e at this variant's robot pose.

        ``pos`` and ``yaw`` override the variant's own robot pose; leave them as ``None`` to use it.

        There is no ``with_gripper`` switch: the asset is one calibrated USD with the hand already
        on it, so an armless or bare-flange variant would be a different file.
        """
        return ur5e_cfg(
            prim_path=prim_path,
            pos=pos if pos is not None else self.robot_pos,
            yaw=yaw if yaw is not None else self.robot_yaw,
            contact_sensors=contact_sensors,
            gelsight=gelsight,
        )

    def apply_viewer(self, viewer_cfg) -> None:
        """Point the viewport at the robot, unless the variant overrides the camera pose."""
        x, y, z = self.robot_pos
        viewer_cfg.eye = self.viewer_eye if self.viewer_eye is not None else (x + 2.5, y + 2.5, z + 2.0)
        viewer_cfg.lookat = self.viewer_lookat if self.viewer_lookat is not None else (x, y, z + 0.5)
