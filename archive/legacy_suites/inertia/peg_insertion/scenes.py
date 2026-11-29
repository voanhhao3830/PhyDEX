# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""UWLab's square peg and receiving block on the RoboCasa 8-8 counter."""

import math

from ....envs.scene_variant import CameraPose, ObjectPlacement, SceneVariant
from ...cameras import WristCameraMount

WRIST_MOUNT = WristCameraMount()

COUNTER_SURFACE_HEIGHT = 0.92
PEG_ROOT_HEIGHT = 0.03
# Measured from peg_hole.usd's transformed collision mesh. Its metadata bottom_offset (-0.015163) is 2.54 mm above the actual bottom and would bury the block in the counter.
PEG_HOLE_ROOT_HEIGHT = 0.017703332
WORKSPACE_CENTER = (2.37, -3.12, 0.96)

ROBOCASA_8_8 = SceneVariant(
    slug="Robocasa-8-8",
    collection="robocasa",
    scene_id="robocasa-robocasakitchen-8-8",
    robot_pos=(2.1065413, -2.399912, 0.70),
    robot_yaw=-0.5 * math.pi,
    viewer_eye=(1.60, -2.61, 1.74),
    viewer_lookat=WORKSPACE_CENTER,
    objects={
        "insertive_object": ObjectPlacement(pos=(2.27, -3.06, COUNTER_SURFACE_HEIGHT + PEG_ROOT_HEIGHT)),
        "receptive_object": ObjectPlacement(pos=(2.47, -3.08, COUNTER_SURFACE_HEIGHT + PEG_HOLE_ROOT_HEIGHT)),
    },
    cameras={
        "side_cam_left": CameraPose(eye=(2.874932, -2.608966, 1.74), target=WORKSPACE_CENTER),
        "side_cam_right": CameraPose(eye=(1.60, -2.61, 1.74), target=WORKSPACE_CENTER),
    },
)

SCENE_VARIANTS = [ROBOCASA_8_8]
