# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""UWLab's drawer and cabinet on the existing RoboCasa 8-8 counter."""

import math

from ....envs.scene_variant import CameraPose, ObjectPlacement, SceneVariant
from ...cameras import WristCameraMount

WRIST_MOUNT = WristCameraMount()

COUNTER_SURFACE_HEIGHT = 0.92
# USD root-to-bottom distances in meters; the drawer starts outside the cabinet.
DRAWER_ROOT_HEIGHT = 0.016231
CABINET_ROOT_HEIGHT = 0.058871
WORKSPACE_CENTER = (2.37, -3.14, 0.98)

ROBOCASA_8_8 = SceneVariant(
    slug="Robocasa-8-8",
    collection="robocasa",
    scene_id="robocasa-robocasakitchen-8-8",
    robot_pos=(2.1065413, -2.399912, 0.70),
    robot_yaw=-0.5 * math.pi,
    viewer_eye=(1.60, -2.61, 1.74),
    viewer_lookat=WORKSPACE_CENTER,
    objects={
        "insertive_object": ObjectPlacement(pos=(2.37, -3.04, COUNTER_SURFACE_HEIGHT + DRAWER_ROOT_HEIGHT)),
        "receptive_object": ObjectPlacement(pos=(2.37, -3.24, COUNTER_SURFACE_HEIGHT + CABINET_ROOT_HEIGHT)),
    },
    cameras={
        "side_cam_left": CameraPose(eye=(2.874932, -2.608966, 1.74), target=WORKSPACE_CENTER),
        "side_cam_right": CameraPose(eye=(1.60, -2.61, 1.74), target=WORKSPACE_CENTER),
    },
)

SCENE_VARIANTS = [ROBOCASA_8_8]
