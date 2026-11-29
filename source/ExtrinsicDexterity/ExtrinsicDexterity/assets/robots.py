# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot configurations used across the suites.

Every task takes its robot from here rather than importing an asset module directly, so that
project-wide tuning (actuator gains, spawn pose, solver settings) lives in one place.

The robot is a UR5e with a Robotiq 2F-85, from the UW-Lab asset collection rather than from
``isaaclab_assets``. It is a single calibrated USD - arm, gripper and a D415 camera mount in one
file - so unlike Isaac Lab's UR10e there is no gripper *variant* to switch on, and no armless
version of it.
"""

from __future__ import annotations

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from ..utils.settings import setting

##
# Asset.
##

UW_ASSET_ROOT = "https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main"
"""Root of the UW-Lab asset collection, fetched over HTTPS on first use."""

UR5E_USD = (
    f"{UW_ASSET_ROOT}/Robots/UniversalRobots/Ur5e2f85RobotiqGripperCalibrated/"
    "ur5e_robotiq_gripper_d415_mount_safety_calibrated.usd"
)
"""The calibrated UR5e + 2F-85 + D415-mount asset (16.6 MB)."""

UR5E_GELSIGHT_USD = Path(__file__).resolve().parents[2] / "assets_generated" / "ur5e_gelsight_r15.usda"
"""Generated UR5e + 2F-85 asset with one GelSight R1.5 assembly on each inner finger."""


##
# Naming.
##

UR5E_ARM_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
"""The six arm joints, listed rather than matched by expression.

Spelled out because ``wrist_.*`` is no longer safe on this asset: the gripper contributes
``right_inner_finger_knuckle_joint`` and friends, and a careless expression that reaches them
would hand the IK term joints it cannot solve for.
"""

UR5E_EE_BODY_NAME = "wrist_3_link"
"""Body the end-effector frame is attached to. The last arm link, before the gripper coupler."""

UR5E_TCP_OFFSET = tuple(setting("robot.tcp_offset"))
"""Flange-to-grasp-point offset, so the operator commands the pads rather than the wrist.

Measured off this asset rather than estimated. In ``wrist_3_link``'s own frame the tool axis is
+Z, and the two ``*_inner_finger`` pad bodies span z from 0.1080 to 0.1665 m, so their mid-face
sits at about 0.137. The configured value rounds that to 0.14.

Note:
    This replaces the 0.12 carried over from the UR10e, which that file's own docstring flagged as
    an estimate. Any demonstration recorded before the change stores poses at the old point.
"""

UR5E_FINGER_BODY_NAMES = ["left_inner_finger", "right_inner_finger"]
"""The two Robotiq pads that actually touch the object. Where contact sensing belongs."""

UR5E_FINGER_PRIM_PATTERN = ".*_inner_finger"
"""Path of the pad bodies *relative to the robot prim*.

Every body in this asset - arm links and gripper links alike - is a direct child of the robot
root, so the pads are one level down and nothing more. Isaac Lab's UR10e nests them under
``ee_link/Robotiq_2F_85/``, and carrying that path over would silently match nothing: the failure
surfaces as a complaint about ``activate_contact_sensors`` rather than about the path.

The expression is matched per path element and must match in full, so it selects
``left_inner_finger`` and ``right_inner_finger`` and not the longer
``*_inner_finger_knuckle_joint`` names.
"""


##
# Tuning.
##

ARM_STIFFNESS = {
    "shoulder_pan_joint": 132.0,
    "shoulder_lift_joint": 132.0,
    "elbow_joint": 60.0,
    "wrist_1_joint": 21.6,
    "wrist_2_joint": 21.6,
    "wrist_3_joint": 21.6,
}
ARM_DAMPING = {
    "shoulder_pan_joint": 23.0,
    "shoulder_lift_joint": 23.0,
    "elbow_joint": 11.0,
    "wrist_1_joint": 9.3,
    "wrist_2_joint": 9.3,
    "wrist_3_joint": 9.3,
}
ARM_EFFORT_LIMITS = {
    "shoulder_pan_joint": 30.0,
    "shoulder_lift_joint": 30.0,
    "elbow_joint": 20.0,
    "wrist_1_joint": 8.0,
    "wrist_2_joint": 8.0,
    "wrist_3_joint": 8.0,
}
ARM_VELOCITY_LIMITS = {
    "shoulder_pan_joint": 1.5708,
    "shoulder_lift_joint": 1.5708,
    "elbow_joint": 1.5708,
    "wrist_1_joint": 3.1415,
    "wrist_2_joint": 3.1415,
    "wrist_3_joint": 3.1415,
}
"""Arm actuator tuning, as the UW-Lab asset ships it - tuned against a real UR5e's own controller.

Soft by simulation standards, and that is fine here because the robot carries no weight: with
gravity off the joints only have to accelerate their own inertia, not hold a load. Measured on
this configuration, closing and reopening the hand five times leaves 0.0011 rad of uncommanded
arm drift.

These were briefly raised a hundredfold, when the hand had weight, because relative-mode IK
integrates a constant load instead of opposing it. That is no longer the case - see the spawn
config's note on ``disable_gravity`` - so they are back to the asset's values rather than
carrying a stiffness whose reason has gone.

Differential IK is a position controller and tracks better the stiffer the joints are, so if the
arm feels laggy during control this is the dial, not the controller.
"""

UR5E_DEFAULT_JOINT_POS = {
    "shoulder_pan_joint": 0.0,
    "shoulder_lift_joint": -1.5708,
    "elbow_joint": 1.5708,
    "wrist_1_joint": -1.5708,
    "wrist_2_joint": -1.5708,
    "wrist_3_joint": 0.0,
    "finger_joint": 0.0,
    "right_outer_knuckle_joint": 0.0,
    "left_inner_knuckle_joint": 0.0,
    "right_inner_knuckle_joint": 0.0,
    "left_inner_finger_knuckle_joint": 0.0,
    "right_inner_finger_knuckle_joint": 0.0,
}
"""Home pose: arm folded up, hand open.

Every key must name a joint PhysX actually exposes. ``left_inner_finger_joint`` and
``right_inner_finger_joint`` exist in the USD but are *not* degrees of freedom: they close the
2F-85's four-bar, so the solver turns them into constraints and the articulation reports 12 DOFs,
not 14. A ``.*_inner_finger_joint`` entry here matches nothing and aborts environment creation
outright - ``resolve_matching_names_values`` treats an unmatched expression as an error.
"""

GRIPPER_SOLVER_POSITION_ITERATIONS = 36
"""Position-solver iterations for the articulation.

Each 2F-85 finger is a four-bar linkage closed through ``*_inner_finger_knuckle_joint``, and the
two sides are tied together through ``right_outer_knuckle_joint``. Closed loops need far more
position iterations to converge than an open chain of the same size, and when they do not
converge the linkage breaks symmetry, leaves its joint limits and kicks the wrist hard enough to
send the arm spinning.

36 comes with the asset and has been checked on it: closing and reopening the empty hand five
times at the task's 0.7 command leaves ``right_outer_knuckle_joint`` tracking exactly and 0.0011
rad of uncommanded arm drift, with the wrist never exceeding 0.013 rad/s.

Note:
    Isaac Lab's own UR10e + 2F-85 needed 64 for the same test and was catastrophic below it - the
    knuckle overshot its limit by 82% and the arm spun off at 5 rad/s. That was a different USD
    with a looser linkage and a tighter ``right_outer_knuckle_joint`` limit (47 degrees against
    75 here). The number does not transfer between the two, in either direction.
"""

GRIPPER_VELOCITY_LIMIT = 10.0
"""Robotiq 2F-85 joint velocity limit used by Isaac Lab's standard gripper configs."""


##
# Configuration.
##

UR5E_ROBOTIQ_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=UR5E_USD,
        activate_contact_sensors=False,
        # No gravity on the robot, as this asset ships and as Isaac Lab does for every manipulator
        # it drives with IK - Franka high-PD and all three UR10e gripper variants.
        #
        # It was briefly on for the hand only, to give the wrist wrench the weight term a real F/T
        # sensor reads. That works, and the wrench did read the hand at 9.4 N, but relative-mode
        # IK cannot hold a pose against a constant load: it re-anchors its setpoint to the
        # measured pose every step, so gravity is integrated rather than opposed and the arm
        # sinks. Stiffness only slows it - the best measured was 0.43 deg/s, against zero here.
        # Removing the drift was worth more than the weight term.
        #
        # The consequence to remember: `wrist_ft` and the LeRobot `observation.wrench` are real
        # 6-axis contact wrenches, but they carry no gravity bias. Real hardware readings do, and
        # would need compensating before the two are comparable.
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=GRIPPER_SOLVER_POSITION_ITERATIONS,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos=UR5E_DEFAULT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=UR5E_ARM_JOINT_NAMES,
            stiffness=ARM_STIFFNESS,
            damping=ARM_DAMPING,
            effort_limit_sim=ARM_EFFORT_LIMITS,
            velocity_limit_sim=ARM_VELOCITY_LIMITS,
        ),
        # Main driven knuckle. The other side is a mimic joint in the USD.
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["finger_joint"],
            stiffness=17.0,
            damping=5.0,
            effort_limit_sim=60.0,
            velocity_limit_sim=GRIPPER_VELOCITY_LIMIT,
            friction=0.0,
            armature=0.0,
        ),
        # The joints that close the four-bar and mirror the two sides. Zero gains: they are
        # driven by the linkage and its mimic constraints, and a drive on top would fight them.
        #
        # There is deliberately no actuator on ``.*_inner_finger_joint``. Isaac Lab's own 2F-85
        # gives those a low-gain drive, but in *this* asset they are loop closures rather than
        # DOFs - PhysX reports 12 joints, and those two are not among them. An actuator naming
        # them matches nothing.
        "gripper_passive": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_inner_finger_knuckle_joint",
                ".*_inner_knuckle_joint",
                "right_outer_knuckle_joint",
            ],
            stiffness=0.0,
            damping=0.0,
            effort_limit_sim=1.0,
            velocity_limit_sim=GRIPPER_VELOCITY_LIMIT,
            friction=0.0,
            armature=0.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""UR5e with a Robotiq 2F-85, as calibrated by UW-Lab."""


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    """Return the ``(w, x, y, z)`` quaternion of a rotation about the world z-axis."""
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def ur5e_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw: float = 0.0,
    contact_sensors: bool = False,
    gelsight: bool = False,
) -> ArticulationCfg:
    """Build a UR5e articulation configuration placed at a given pose.

    Args:
        prim_path: Prim path the robot is spawned at.
        pos: Base position of the robot, in the environment frame.
        yaw: Base heading of the robot, in radians about the world z-axis.
        contact_sensors: Whether the robot's bodies report contacts. Must be True for any
            :class:`~isaaclab.sensors.ContactSensorCfg` on this robot to read anything at all.
        gelsight: Whether to spawn the generated robot USD whose fingers carry GelSight R1.5 sensors.
    """
    cfg = UR5E_ROBOTIQ_CFG.copy()
    if gelsight:
        if not UR5E_GELSIGHT_USD.is_file():
            raise FileNotFoundError(
                f"GelSight robot asset not found: {UR5E_GELSIGHT_USD}. "
                "Build it with source/test/build_gelsight_robot.py before enabling tactile sensors."
            )
        cfg.spawn.usd_path = str(UR5E_GELSIGHT_USD)
    cfg.prim_path = prim_path
    cfg.init_state.pos = pos
    cfg.init_state.rot = yaw_quat(yaw)
    cfg.spawn.activate_contact_sensors = contact_sensors
    return cfg
