# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action terms specific to this project."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mdp.actions.task_space_actions import (
    DifferentialInverseKinematicsAction,
)
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils import string as string_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class _JointPositionHold:
    """Keep the joint position measured when a motion command becomes zero."""

    def __init__(self, num_envs: int, num_joints: int, device: str) -> None:
        self._target = torch.zeros(num_envs, num_joints, device=device)
        self._holding = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def resolve(
        self,
        joint_pos: torch.Tensor,
        commanded_joint_pos: torch.Tensor,
        moving: torch.Tensor,
    ) -> torch.Tensor:
        starting_hold = ~moving & ~self._holding
        self._target[starting_hold] = joint_pos[starting_hold]
        self._holding[:] = ~moving
        return torch.where(moving.unsqueeze(-1), commanded_joint_pos, self._target)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._holding.zero_()
        else:
            self._holding[env_ids] = False


class HoldLastJointPositionDifferentialIKAction(DifferentialInverseKinematicsAction):
    """Relative differential IK that fixes the joint target while its command is zero.

    Isaac Lab's relative action redefines a zero delta from the measured end-effector pose on
    every control step. A constant external load can therefore move the arm a little, after which
    that displaced pose becomes the next target and the arm keeps drifting. This action preserves
    the built-in behavior while any Cartesian component is nonzero. On the first zero command it
    captures the measured joint position and keeps commanding it until motion resumes.

    Capturing the measured position, rather than the previous IK target, is intentional: when an
    operator releases a motion key after contacting the table, the controller does not keep
    pushing toward a target that the collision prevented it from reaching.
    """

    def __init__(self, cfg: HoldLastJointPositionDifferentialIKActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._moving = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._joint_position_hold = _JointPositionHold(
            self.num_envs,
            self._num_joints,
            self.device,
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._moving[:] = torch.any(self._processed_actions != 0.0, dim=1)

    def apply_actions(self) -> None:
        super().apply_actions()
        joint_pos = self._asset.data.joint_pos[:, self._joint_ids]
        commanded_joint_pos = self._asset.data.joint_pos_target[:, self._joint_ids]
        held_joint_pos = self._joint_position_hold.resolve(
            joint_pos,
            commanded_joint_pos,
            self._moving,
        )
        self._asset.set_joint_position_target(held_joint_pos, self._joint_ids)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        super().reset(env_ids)
        self._joint_position_hold.reset(env_ids)


@configclass
class HoldLastJointPositionDifferentialIKActionCfg(DifferentialInverseKinematicsActionCfg):
    """Configuration for :class:`HoldLastJointPositionDifferentialIKAction`."""

    class_type: type[ActionTerm] = HoldLastJointPositionDifferentialIKAction


class GripperForceAction(ActionTerm):
    """A gripper commanded by *where to go* and *how hard to squeeze*, as two separate numbers.

    Isaac Lab's :class:`~isaaclab.envs.mdp.actions.BinaryJointPositionAction` sends a position
    target alone, so the grip is as strong as the drive's configured effort limit allows - always.
    A demonstration recorded through it cannot express a grasp that was deliberately gentle, and a
    policy learned from it has no way to fail by squeezing too weakly.

    This term takes two values:

    ``action[:, 0]``
        Open or close, by sign, following the same convention as the binary term - positive opens,
        negative closes. It selects between :attr:`GripperForceActionCfg.open_command_expr` and
        :attr:`~GripperForceActionCfg.close_command_expr`.
    ``action[:, 1]``
        Grip force in ``[0, 1]``, mapped onto ``[min_effort, max_effort]`` and written to the
        driven joint's effort limit.

    Modelling the force as an *effort limit* rather than a stiffness or a shallower close is what
    the real hardware does: a Robotiq 2F-85 takes a position request and a force request, and the
    force request caps motor current. The consequence is the interesting one - the fingers still
    travel to the closed position, but the torque available to resist an object pushing them back
    open is capped. Squeeze a heavy object too weakly and it slides out as you lift, which is the
    scenario this exists to make possible.

    Note:
        The cap applies to closing only; opening always gets ``max_effort``. Grip force describes
        how hard the hand holds, not how hard it lets go, and a hand asked for zero force would
        otherwise be unable to open again - stuck shut with no way back.
    """

    cfg: GripperForceActionCfg
    _asset: Articulation

    def __init__(self, cfg: GripperForceActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        self._joint_ids, self._joint_names = self._asset.find_joints(self.cfg.joint_names)
        self._num_joints = len(self._joint_ids)

        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, self._num_joints, device=self.device)

        self._open_command = self._resolve_command(self.cfg.open_command_expr, "open")
        self._close_command = self._resolve_command(self.cfg.close_command_expr, "close")

        # coerced to float once, here, rather than trusted to be one. A config that says
        # `GRIPPER_MAX_EFFORT = 20` is entirely reasonable to write, and an integer there would
        # otherwise make `torch.full` build an int64 buffer: the write to the simulation raises on
        # the dtype mismatch, and before that every interpolated effort is silently truncated to a
        # whole newton metre.
        self._min_effort = float(self.cfg.min_effort)
        self._max_effort = float(self.cfg.max_effort)
        if not 0.0 <= self._min_effort <= self._max_effort:
            raise ValueError(
                f"Effort range must satisfy 0 <= min <= max, got"
                f" min={self._min_effort}, max={self._max_effort}."
            )

        self._effort = torch.full(
            (self.num_envs, self._num_joints),
            self._max_effort,
            dtype=torch.float32,
            device=self.device,
        )
        self._written_effort: torch.Tensor | None = None
        """Last value pushed to the simulation, so an unchanged force is not rewritten.

        ``write_joint_effort_limit_to_sim`` copies the whole articulation's limits to the CPU on
        every call, which is not something to do each step for a number that rarely moves.
        """

    def _resolve_command(self, expr: dict[str, float], which: str) -> torch.Tensor:
        command = torch.zeros(self._num_joints, device=self.device)
        index_list, name_list, value_list = string_utils.resolve_matching_names_values(expr, self._joint_names)
        if len(index_list) != self._num_joints:
            raise ValueError(
                f"The {which} command does not cover every joint of this action term."
                f" Missing: {sorted(set(self._joint_names) - set(name_list))}"
            )
        command[index_list] = torch.tensor(value_list, device=self.device)
        return command

    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    """
    Operations.
    """

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions

        closing = actions[:, 0] < 0
        self._processed_actions[:] = torch.where(
            closing.unsqueeze(-1), self._close_command, self._open_command
        )

        # a force outside [0, 1] is a device fault, not an instruction: clamp rather than let it
        # become a negative effort limit, which PhysX would read as "no torque at all"
        scale = actions[:, 1].clamp(0.0, 1.0).unsqueeze(-1)
        squeeze = self._min_effort + scale * (self._max_effort - self._min_effort)
        self._effort[:] = torch.where(closing.unsqueeze(-1), squeeze, self._max_effort)

    def apply_actions(self) -> None:
        if self._written_effort is None or not torch.equal(self._effort, self._written_effort):
            self._asset.write_joint_effort_limit_to_sim(self._effort, joint_ids=self._joint_ids)
            self._written_effort = self._effort.clone()
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        # force the next apply to write, since a reset may have restored the asset's own limits
        self._written_effort = None


@configclass
class GripperForceActionCfg(ActionTermCfg):
    """Configuration for :class:`GripperForceAction`."""

    class_type: type[ActionTerm] = GripperForceAction

    joint_names: list[str] = None
    """Joints this term drives. Normally just the hand's one driven knuckle."""

    open_command_expr: dict[str, float] = None
    """Joint position for the open hand, as ``{joint name expression: value}``."""

    close_command_expr: dict[str, float] = None
    """Joint position for the closed hand, as ``{joint name expression: value}``."""

    min_effort: float = 0.0
    """Effort limit at a force command of 0. Zero means the hand cannot grip at all."""

    max_effort: float = None
    """Effort limit at a force command of 1, and the limit used whenever opening."""
