# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sensors a task can attach to a scene or to the robot.

Cameras come in two flavours here:

* **scene cameras** - fixed in the environment, aimed at a point with :func:`scene_camera`. These
  are the "two on the side" views: they see the operator's whole workspace and stay put.
* **wrist cameras** - parented to a robot link with :func:`wrist_camera`, so they travel with the
  end-effector and see whatever the gripper is about to touch.

Contact sensing is a single form: :func:`contact_sensor` reports net force on a body, which is
cheap and enough to know *that* something is being touched.
"""

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg, TiledCameraCfg
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix
from isaaclab_assets.sensors import GELSIGHT_R15_CFG
from isaaclab_contrib.sensors.tacsl_sensor import VisuoTactileSensorCfg

from ..utils.settings import setting

##
# Defaults.
##

DEFAULT_RESOLUTION = tuple(setting("cameras.resolution"))
"""Width and height of every camera. Square, and small enough to record at interactive rates."""

DEFAULT_DATA_TYPES = list(setting("cameras.data_types"))
"""Channels every camera renders. Each extra type is another render pass per camera per frame."""

DEFAULT_UPDATE_PERIOD = float(setting("cameras.update_period"))
"""Sensor update period in seconds, independent of the physics rate."""


def look_at_quat(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up_axis: str = "Z",
) -> tuple[float, float, float, float]:
    """Orientation that points a camera at ``eye`` towards ``target``.

    Returns a ``(w, x, y, z)`` quaternion in the **OpenGL** camera convention (-Z forward, +Y up),
    which is what :attr:`CameraCfg.OffsetCfg.convention` calls ``"opengl"``. This is the same
    computation :meth:`~isaaclab.sensors.Camera.set_world_poses_from_view` performs at runtime,
    done once at configuration time instead.
    """
    rot = create_rotation_matrix_from_view(
        torch.tensor([eye], dtype=torch.float32),
        torch.tensor([target], dtype=torch.float32),
        up_axis=up_axis,
        device="cpu",
    )
    quat = quat_from_matrix(rot)[0]
    return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def _pinhole_spawn(
    focal_length: float, clipping_range: tuple[float, float]
) -> sim_utils.PinholeCameraCfg:
    """Pinhole optics shared by every camera in the project."""
    return sim_utils.PinholeCameraCfg(
        focal_length=focal_length,
        focus_distance=400.0,
        horizontal_aperture=20.955,
        clipping_range=clipping_range,
    )


def scene_camera(
    prim_path: str,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    focal_length: float = setting("cameras.scene.focal_length"),
    data_types: list[str] | None = None,
    update_period: float = DEFAULT_UPDATE_PERIOD,
) -> CameraCfg:
    """A camera fixed in the environment, looking at a point.

    Args:
        prim_path: Prim path the camera is spawned at, in the environment namespace.
        eye: Where the camera sits, in the environment frame.
        target: The point it looks at, in the environment frame.
        resolution: ``(width, height)`` in pixels.
        focal_length: Focal length in mm. 24 is a wide-ish view suited to a whole workspace.
        data_types: Channels to render. Defaults to :obj:`DEFAULT_DATA_TYPES`.
        update_period: Seconds between sensor updates.
    """
    width, height = resolution
    return CameraCfg(
        prim_path=prim_path,
        update_period=update_period,
        width=width,
        height=height,
        data_types=list(data_types if data_types is not None else DEFAULT_DATA_TYPES),
        spawn=_pinhole_spawn(
            focal_length, clipping_range=tuple(setting("cameras.scene.clipping_range"))
        ),
        offset=CameraCfg.OffsetCfg(
            pos=eye, rot=look_at_quat(eye, target), convention="opengl"
        ),
    )


def wrist_camera(
    prim_path: str,
    pos: tuple[float, float, float] = tuple(setting("cameras.wrist.offset_pos")),
    rot: tuple[float, float, float, float] = tuple(setting("cameras.wrist.offset_rot")),
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    focal_length: float = setting("cameras.wrist.focal_length"),
    data_types: list[str] | None = None,
    update_period: float = DEFAULT_UPDATE_PERIOD,
) -> CameraCfg:
    """A camera parented to a robot link, travelling with the end-effector.

    ``prim_path`` must point *below* the link the camera rides on, e.g.
    ``"{ENV_REGEX_NS}/Robot/wrist_3_link/wrist_cam"``, and ``pos``/``rot`` are the offset from that
    link's frame.

    The offset is in the **OpenGL** convention - optical axis along ``-Z``, up ``+Y`` - the same
    one :func:`scene_camera` uses, so both camera kinds are aimed the same way and
    :func:`look_at_quat` can compute the rotation for either. Aiming this by hand is a good way to
    end up pointing at nothing: the working value was computed by building the look-at basis and
    converting it, then checking that the resulting forward vector really did hit the grasp point.

    Args:
        prim_path: Prim path below the parent link.
        pos: Offset from the parent link's frame.
        rot: Offset orientation as a ``(w, x, y, z)`` quaternion, in the ROS camera convention.
        resolution: ``(width, height)`` in pixels.
        focal_length: Focal length in mm. 18 is wide, to keep the workspace in frame up close.
        data_types: Channels to render. Defaults to :obj:`DEFAULT_DATA_TYPES`.
        update_period: Seconds between sensor updates.
    """
    width, height = resolution
    return CameraCfg(
        prim_path=prim_path,
        update_period=update_period,
        width=width,
        height=height,
        data_types=list(data_types if data_types is not None else DEFAULT_DATA_TYPES),
        spawn=_pinhole_spawn(
            focal_length, clipping_range=tuple(setting("cameras.wrist.clipping_range"))
        ),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="opengl"),
    )


def contact_sensor(
    prim_path: str,
    update_period: float = 0.0,
    history_length: int = 0,
    force_threshold: float = 1.0,
) -> ContactSensorCfg:
    """Net contact force on one or more robot bodies.

    Note:
        The bodies must have been spawned with ``activate_contact_sensors=True`` - see
        :func:`ExtrinsicDexterity.assets.robots.ur5e_cfg`. Without it the sensor reports nothing
        and the reason is not obvious from the logs.

    Args:
        prim_path: Prim path expression selecting the bodies to instrument.
        update_period: Seconds between updates. 0 means every physics step.
        history_length: Number of past readings to keep. 0 keeps only the latest.
        force_threshold: Force in N above which a contact counts as such.
    """
    return ContactSensorCfg(
        prim_path=prim_path,
        update_period=update_period,
        history_length=history_length,
        force_threshold=force_threshold,
    )


def gelsight_r15_sensor(
    prim_path: str,
    camera_prim_path: str,
    contact_object_prim_path_expr: str | None = None,
    update_period: float = 0.0,
    tactile_array_size: tuple[int, int] = (16, 16),
    tactile_margin: float = 0.003,
    enable_force_field: bool = False,
    normal_contact_stiffness: float = 1.0,
    friction_coefficient: float = 2,
    tangential_stiffness: float = 0.1,
) -> VisuoTactileSensorCfg:
    """GelSight R1.5 TacSL sensor mounted on an existing GelSight finger USD.

    ``prim_path`` points at the elastomer body; ``camera_prim_path`` points at the standalone
    camera used for its depth render. RGB tactile images do not need an SDF collider. The force
    field does, and ``contact_object_prim_path_expr`` names the object whose SDF mesh should be
    queried.
    """
    return VisuoTactileSensorCfg(
        prim_path=prim_path,
        # update_period=update_period,
        debug_vis=False,
        history_length=0,
        enable_camera_tactile=True,
        enable_force_field=enable_force_field,
        normal_contact_stiffness=normal_contact_stiffness,
        friction_coefficient=friction_coefficient,
        tangential_stiffness=tangential_stiffness,
        camera_cfg=TiledCameraCfg(
            height=GELSIGHT_R15_CFG.image_height,
            width=GELSIGHT_R15_CFG.image_width,
            prim_path=camera_prim_path,
            # update_period=update_period,
            data_types=["distance_to_image_plane"],
            spawn=None,
        ),
        render_cfg=GELSIGHT_R15_CFG,
        tactile_array_size=tactile_array_size,
        tactile_margin=tactile_margin,
        contact_object_prim_path_expr=contact_object_prim_path_expr,
    )


def gelsight_r15_camera_prim(prim_path: str) -> AssetBaseCfg:
    """Standalone camera prim with the native GelSight R1.5 intrinsics.

    Keeping this prim outside the robot articulation prevents Fabric from composing the camera
    through a stale finger-link USD transform. The camera controller must drive its world pose explicitly.
    """
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.0342857837677,
            horizontal_aperture=2.397700071334839,
            vertical_aperture=3.196929931640625,
            clipping_range=(0.0001, 100000.0),
        ),
    )
