# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""RoboCasa 8-8 placement matching the reference blue-frame scene."""

import math

from ....envs.scene_variant import CameraPose, ObjectPlacement, SceneVariant
from ...cameras import WristCameraMount

WRIST_MOUNT = WristCameraMount()

FRUIT = "fruit"
"""Scene entity name of the orange being pushed."""

BLUE_FRAME_FRONT = "blue_frame_front"
BLUE_FRAME_BACK = "blue_frame_back"
BLUE_FRAME_X_MIN = "blue_frame_x_min"
BLUE_FRAME_X_MAX = "blue_frame_x_max"
BLUE_FRAME_NAMES = (
    BLUE_FRAME_FRONT,
    BLUE_FRAME_BACK,
    BLUE_FRAME_X_MIN,
    BLUE_FRAME_X_MAX,
)

COUNTER_CONTACT_HEIGHT_M = 0.921
"""Contact height of the RoboCasa 8-8 front counter, in meters."""

FRUIT_POSE_RANGE = {
    "x": (-0.04, 0.04),
    "y": (-0.02, 0.02),
    "yaw": (-math.pi, math.pi),
}

BLUE_FRAME_COLOR = (0.0, 0.7, 1.0)
BLUE_FRAME_CENTER = (2.62, -3.09, COUNTER_CONTACT_HEIGHT_M)
BLUE_FRAME_INNER_HALF_EXTENTS_M = (0.07, 0.06)
BLUE_FRAME_SEGMENT_SIZES_M = {
    BLUE_FRAME_FRONT: (0.18, 0.02, 0.002),
    BLUE_FRAME_BACK: (0.18, 0.02, 0.002),
    BLUE_FRAME_X_MIN: (0.02, 0.12, 0.002),
    BLUE_FRAME_X_MAX: (0.02, 0.12, 0.002),
}

FRUIT_GOAL_CENTER_XY = BLUE_FRAME_CENTER[:2]

# Unit-distance targets preserve the orientations authored by the reference MuJoCo camera xyaxes.
SIDE_LEFT_TARGET = (2.4221361229, -3.2580602335, 1.1287286204)
SIDE_RIGHT_TARGET = (2.2215683321, -3.1393356103, 1.1625429711)


def push_fruit_task_variants(*, orange_origin_to_bottom_m: float) -> list[SceneVariant]:
    """Build the layout for an orange with the given root-to-bottom distance in meters."""
    fruit_root_pos = (2.4, -3.09, COUNTER_CONTACT_HEIGHT_M + orange_origin_to_bottom_m)
    return [
        SceneVariant(
            slug="Robocasa-8-8",
            collection="robocasa",
            scene_id="robocasa-robocasakitchen-8-8",
            robot_pos=(2.1065413, -2.399912, 0.70),
            robot_yaw=-0.5 * math.pi,
            viewer_eye=(1.6, -2.61, 1.74),
            viewer_lookat=SIDE_RIGHT_TARGET,
            objects={
                FRUIT: ObjectPlacement(pos=fruit_root_pos, pose_range=FRUIT_POSE_RANGE),
                BLUE_FRAME_FRONT: ObjectPlacement(pos=(2.62, -3.02, COUNTER_CONTACT_HEIGHT_M)),
                BLUE_FRAME_BACK: ObjectPlacement(pos=(2.62, -3.16, COUNTER_CONTACT_HEIGHT_M)),
                BLUE_FRAME_X_MIN: ObjectPlacement(pos=(2.54, -3.09, COUNTER_CONTACT_HEIGHT_M)),
                BLUE_FRAME_X_MAX: ObjectPlacement(pos=(2.70, -3.09, COUNTER_CONTACT_HEIGHT_M)),
            },
            cameras={
                "side_cam_left": CameraPose(eye=(2.874932, -2.6089661, 1.74), target=SIDE_LEFT_TARGET),
                "side_cam_right": CameraPose(eye=(1.6, -2.61, 1.74), target=SIDE_RIGHT_TARGET),
            },
            metadata={
                "room": "kitchen",
                "layout": "8",
                "style": "8",
                "workspace": "existing front counter; contact surface z=0.921",
                "object": "RoboCasa aigen_objs/orange/orange_1",
                "goal": "push the complete orange footprint inside the visual-only blue frame",
                "reference": "push_fruit_into_blue_frame_8_8.yaml",
            },
        )
    ]
