# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Wrist-camera placement shared by suite scenes, with per-task overrides."""

from dataclasses import dataclass

from isaaclab.sensors import CameraCfg

from ..assets.sensors import wrist_camera


@dataclass(frozen=True)
class WristCameraMount:
    """Physical D415 mount: meters relative to body_name, OpenGL (w, x, y, z), focal length in mm."""

    # UWLab calibration for the UR5e Robotiq D415 asset.
    # https://github.com/UW-Lab/UWLab/blob/main/source/uwlab_tasks/uwlab_tasks/manager_based/manipulation/omnireset/config/ur5e_robotiq_2f85/data_collection_rgb_cfg.py
    body_name: str = "robotiq_base_link"
    pos: tuple[float, float, float] = (0.0182505, -0.00408447, -0.0689107)
    rot: tuple[float, float, float, float] = (0.34254336, -0.61819255, -0.6160212, 0.347879)
    focal_length: float = 24.55

    def camera_cfg(self) -> CameraCfg:
        """Keep the render prim standalone; the camera controller must follow body_name each physics step for Fabric."""
        return wrist_camera(
            prim_path="{ENV_REGEX_NS}/wrist_cam",
            pos=self.pos,
            rot=self.rot,
            focal_length=self.focal_length,
        )
