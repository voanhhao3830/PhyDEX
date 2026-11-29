# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed throwing layout on the RoboCasa 8-8 counter."""

import math

from ....envs.scene_variant import CameraPose, ObjectPlacement, SceneVariant
from ...cameras import WristCameraMount

WRIST_MOUNT = WristCameraMount()

COUNTER_HEIGHT = 0.921
BOX_INNER_HALF_EXTENTS = (0.0815, 0.122)
BOX_FLOOR_HEIGHT = 0.008
BOX_RIM_HEIGHT = 0.101
# Five cuboids from the reference shoe-box collider, converted from Y-up to Z-up.
BOX_PARTS = {
    "bottom": ((0.0, 0.0, 0.004), (0.175, 0.256, 0.008)),
    "left": ((-0.0845, 0.0, 0.0505), (0.006, 0.256, 0.101)),
    "right": ((0.0845, 0.0, 0.0505), (0.006, 0.256, 0.101)),
    "front": ((0.0, -0.125, 0.0505), (0.163, 0.006, 0.101)),
    "back": ((0.0, 0.125, 0.0505), (0.163, 0.006, 0.101)),
}
WORKSPACE_CENTER = (2.30, -3.12, 1.12)

ROBOCASA_8_8 = SceneVariant(
    slug="Robocasa-8-8",
    collection="robocasa",
    scene_id="robocasa-robocasakitchen-8-8",
    robot_pos=(2.1065413, -2.399912, 0.70),
    robot_yaw=-0.5 * math.pi,
    viewer_eye=(1.60, -2.61, 1.74),
    viewer_lookat=WORKSPACE_CENTER,
    objects={
        "box": ObjectPlacement(pos=(2.30, -3.35, COUNTER_HEIGHT), yaw=0.5 * math.pi),
    },
    cameras={
        "side_cam_left": CameraPose(eye=(2.874932, -2.608966, 1.74), target=WORKSPACE_CENTER),
        "side_cam_right": CameraPose(eye=(1.60, -2.61, 1.74), target=WORKSPACE_CENTER),
    },
)
SCENE_VARIANTS = [ROBOCASA_8_8]
