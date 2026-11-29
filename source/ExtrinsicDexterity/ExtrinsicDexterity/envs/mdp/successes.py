# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Success terms for manipulation tasks.

A task states its goal by adding one of these to its terminations container under the name
``success``. That name is load-bearing: the recording scripts look it up, remove it from the
container so it never ends an episode on its own, and evaluate it each step to decide whether the
demonstration met the goal.

Every term returns a boolean tensor of shape ``(num_envs,)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_lifted(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_height: float) -> torch.Tensor:
    """True while the object sits at least ``min_height`` above its environment origin."""
    asset: RigidObject = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return height > min_height


def object_in_region(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    center: tuple[float, float, float],
    half_extent: tuple[float, float, float],
) -> torch.Tensor:
    """True while the object is inside an axis-aligned box, both given in the environment frame."""
    asset: RigidObject = env.scene[asset_cfg.name]
    position = asset.data.root_pos_w - env.scene.env_origins
    offset = torch.abs(position - torch.tensor(center, device=env.device))
    return torch.all(offset < torch.tensor(half_extent, device=env.device), dim=-1)


def object_near_target(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_cfg: SceneEntityCfg,
    threshold: float,
) -> torch.Tensor:
    """True while two objects are within ``threshold`` metres of each other."""
    asset: RigidObject = env.scene[asset_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    return torch.norm(asset.data.root_pos_w - target.data.root_pos_w, dim=-1) < threshold


def end_effector_near_object(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_cfg: SceneEntityCfg,
    threshold: float,
    tcp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """True while the robot's tool centre point is within ``threshold`` metres of an object.

    ``asset_cfg`` selects the robot and, through ``body_names``, the single body the end-effector
    frame hangs off; ``tcp_offset`` is that body's flange-to-fingertip offset, expressed in the
    body frame, so the distance is measured from the fingertips rather than from the wrist. Pass
    the same offset the action term uses, or the goal sits a gripper-length away from where the
    operator is aiming.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]

    body_ids = asset_cfg.body_ids
    if not isinstance(body_ids, list) or len(body_ids) != 1:
        raise ValueError(
            f"end_effector_near_object expects asset_cfg to name exactly one body, got: {asset_cfg.body_names}"
        )
    body_id = body_ids[0]

    offset = torch.tensor(tcp_offset, device=env.device).repeat(env.num_envs, 1)
    tcp_pos_w = robot.data.body_pos_w[:, body_id] + quat_apply(robot.data.body_quat_w[:, body_id], offset)
    return torch.norm(tcp_pos_w - target.data.root_pos_w, dim=-1) < threshold


def gripper_holding(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, min_force: float) -> torch.Tensor:
    """True while every instrumented finger pad reports at least ``min_force`` newtons.

    Both pads, not either: one-sided contact is the gripper pushing an object, not holding it.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = torch.norm(sensor.data.net_forces_w, dim=-1)
    return torch.all(forces > min_force, dim=-1)


def all_of(env: ManagerBasedRLEnv, terms: list[dict]) -> torch.Tensor:
    """True where every sub-term is true. Each entry is ``{"func": callable, "params": dict}``."""
    result = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for term in terms:
        result &= term["func"](env, **term.get("params", {}))
    return result


def any_of(env: ManagerBasedRLEnv, terms: list[dict]) -> torch.Tensor:
    """True where at least one sub-term is true."""
    result = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for term in terms:
        result |= term["func"](env, **term.get("params", {}))
    return result
