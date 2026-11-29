# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configurations every task in every suite builds on.

The base fixes the parts that are the same everywhere - a static scene base with one robot in it,
a proprioceptive observation group, a reset-to-default event and a time-out termination - and
leaves the parts a task must define (``actions``, and any task-specific observation, event or
termination terms) as ``MISSING``.

Note on the base class:
    :class:`~isaaclab.envs.ManagerBasedRLEnvCfg` is used purely as the gym-compatible container.
    :class:`~isaaclab.envs.ManagerBasedEnv` is a plain class - it is not a ``gym.Env`` and it has
    no action/observation spaces - so it cannot be registered with ``gym.register`` and does not
    work with Isaac Lab's Gym-based scripts. No reward terms are defined
    here: :class:`EmptyRewardsCfg` is an empty container.
"""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import mdp

##
# Scene definition.
##


@configclass
class StagedSceneCfg(InteractiveSceneCfg):
    """A downloaded scene base with a single robot placed in it.

    Both ``stage`` and ``robot`` are filled in per scene variant - see
    :func:`ExtrinsicDexterity.assets.scenes.scene_stage_cfg` and
    :func:`ExtrinsicDexterity.assets.robots.ur5e_cfg`.
    """

    # static scene geometry (the downloaded scene base)
    stage: AssetBaseCfg = MISSING
    # robot
    robot: ArticulationCfg = MISSING

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


##
# MDP settings.
##


@configclass
class ProprioObservationsCfg:
    """Proprioceptive observations, used for control and recording."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for the policy group."""

        # observation terms (order preserved)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ResetEventCfg:
    """Events for the MDP: put everything back where the scene author placed it."""

    reset_scene = EventTerm(
        func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
    )
    """Reset every asset, *including* the joint drive targets.

    ``reset_scene_to_default`` leaves the targets alone by default, on the reasoning that an action
    term owns them. That reasoning holds for a policy that commands every step from the first one;
    it does not hold here. The joints are teleported back to their default *state* while the drives
    keep whatever they were last told to hold, so the arm is placed at its home pose and
    immediately commanded away from it - it drives back towards wherever the operator left it
    before the reset, with nobody touching anything.

    At startup the same gap shows up against the targets the asset itself authored, which are zero
    while the UR5e's home pose is not: shoulder lift, elbow and wrists at +-pi/2. Any Kit update
    that pumps the physics timeline before the first ``env.step`` - building the HUD window is
    enough - lets the arm act on that difference.
    """


@configclass
class EmptyRewardsCfg:
    """No reward terms.

    These environments are driven by an operator, not by a policy. The container exists only
    because :class:`~isaaclab.envs.ManagerBasedRLEnvCfg` requires the field.
    """


@configclass
class TimeOutTerminationsCfg:
    """Default time-limit termination; collection runners may override it."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


##
# Environment configuration.
##


@configclass
class SceneEnvCfg(ManagerBasedRLEnvCfg):
    """Base environment: one downloaded scene base, one robot, no task logic."""

    # Scene settings
    scene: StagedSceneCfg = MISSING
    # Basic settings
    observations: ProprioObservationsCfg = ProprioObservationsCfg()
    actions: object = MISSING
    events: ResetEventCfg = ResetEventCfg()
    # MDP settings
    rewards: EmptyRewardsCfg = EmptyRewardsCfg()
    terminations: TimeOutTerminationsCfg = TimeOutTerminationsCfg()

    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.episode_length_s = 60.0
        # viewer settings
        self.viewer.eye = (3.0, 3.0, 2.5)
        self.viewer.lookat = (0.0, 0.0, 0.5)
        # simulation settings
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
