# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reusable asset configurations: robots, manipulable objects and downloadable scene bases."""

from .objects import (
    DEFAULT_OBJECTS_DIR,
    OBJECTS_DIR_ENV_VAR,
    box_object,
    cylinder_object,
    object_stage_path,
    objects_dir,
    rigid_object,
    static_box,
    static_prop,
    usd_object,
)
from .robots import (
    UR5E_ARM_JOINT_NAMES,
    UR5E_EE_BODY_NAME,
    UR5E_FINGER_BODY_NAMES,
    UR5E_FINGER_PRIM_PATTERN,
    UR5E_GELSIGHT_USD,
    UR5E_ROBOTIQ_CFG,
    UR5E_TCP_OFFSET,
    ur5e_cfg,
    yaw_quat,
)
from .sensors import (
    contact_sensor,
    gelsight_r15_camera_prim,
    gelsight_r15_sensor,
    look_at_quat,
    scene_camera,
    wrist_camera,
)
from .scenes import (
    ASSETS_HF_REPO,
    DEFAULT_SCENES_DIR,
    SCENE_COLLECTIONS,
    SCENES_DIR_ENV_VAR,
    SceneCollection,
    get_collection,
    scene_stage_cfg,
    scene_stage_path,
    scenes_dir,
)
