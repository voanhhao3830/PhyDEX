# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms for force feedback."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def wrist_wrench(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Six-axis force/torque at the wrist, in the body frame.

    This is the reaction wrench flowing through the joint that carries the end-effector, which is
    what a real F/T sensor bolted between arm and gripper measures. It sees any load transmitted
    through the wrist, including a held object being pressed into something, whereas the finger
    contact sensors only see what touches the pads.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.body_incoming_joint_wrench_b[:, asset_cfg.body_ids].view(env.num_envs, -1)


def tactile_rgb_image(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """GelSight RGB tactile image as ``uint8`` HWC frames."""
    sensor = env.scene.sensors[sensor_cfg.name]
    if getattr(sensor.cfg, "enable_camera_tactile", False) and getattr(sensor, "_nominal_tactile", None) is None:
        sensor.get_initial_render()
    image = sensor.data.tactile_rgb_image
    if image is None:
        raise RuntimeError(f"Tactile sensor '{sensor_cfg.name}' does not provide tactile_rgb_image.")
    return image


def tactile_force_field(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Flattened TacSL force field: normal force per point, then two shear axes per point."""
    data = env.scene.sensors[sensor_cfg.name].data
    if data.tactile_normal_force is None or data.tactile_shear_force is None:
        raise RuntimeError(f"Tactile sensor '{sensor_cfg.name}' does not provide force-field data.")
    normal = data.tactile_normal_force.reshape(env.num_envs, -1)
    shear = data.tactile_shear_force.reshape(env.num_envs, -1)
    return torch.cat([normal, shear], dim=-1)
