# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""RoboCasa 8-8 counter placement for the MoDeSuite particle-cloth sheet."""

import math

from ....envs.scene_variant import CameraPose, ObjectPlacement, SceneVariant
from ...cameras import WristCameraMount

WRIST_MOUNT = WristCameraMount()

BOOK = "book"
"""Scene entity name of the book resting on the sheet."""

MODESUITE_SHEET = "modesuite_sheet"
"""Scene placement name for the complete sheet, handle, and particle-system USD."""

MODESUITE_SHEET_HANDLE = "modesuite_sheet_handle"
"""Scene placement name for the sheet's attached rigid handle."""

ROBOCASA_FRONT_COUNTER_HEIGHT = 0.92
"""Authored height of the RoboCasa front-counter surface, in meters."""

ROBOCASA_FRONT_COUNTER_NEAR_EDGE_Y = -2.849912
"""Robot-side edge of the front counter in the environment frame, in meters."""

MODESUITE_SHEET_INITIAL_OVERHANG_M = 0.025
"""Initial cloth overhang beyond the robot-side counter edge, in meters."""

MODESUITE_SHEET_YAW = 0.5 * math.pi


def lift_book_with_cloth_task_variants(*, book_origin_to_bottom_m: float, sheet_scale: float) -> list[SceneVariant]:
    """Place the sheet, attached handle and book using the task's asset dimensions."""
    sheet_half_extent_m = 0.5 * sheet_scale
    modesuite_sheet_root_pos = (
        2.3749295,
        ROBOCASA_FRONT_COUNTER_NEAR_EDGE_Y + MODESUITE_SHEET_INITIAL_OVERHANG_M - sheet_half_extent_m,
        ROBOCASA_FRONT_COUNTER_HEIGHT + 0.0085,
    )
    book_root_pos = (
        modesuite_sheet_root_pos[0],
        modesuite_sheet_root_pos[1],
        modesuite_sheet_root_pos[2] + book_origin_to_bottom_m,
    )
    # The source handle lies at local y=-0.61562 m; the sheet rotation puts it on the positive-x edge.
    modesuite_sheet_handle_root_pos = (
        modesuite_sheet_root_pos[0] + sheet_scale * 0.61562,
        modesuite_sheet_root_pos[1],
        modesuite_sheet_root_pos[2],
    )
    modesuite_sheet_target = (
        modesuite_sheet_root_pos[0],
        modesuite_sheet_root_pos[1],
        ROBOCASA_FRONT_COUNTER_HEIGHT + 0.06,
    )
    return [
        SceneVariant(
            slug="Robocasa-8-8",
            collection="robocasa",
            scene_id="robocasa-robocasakitchen-8-8",
            robot_pos=(2.1065413, -2.399912, 0.70),
            robot_yaw=-0.5 * math.pi,
            viewer_eye=(1.60, -2.61, 1.74),
            viewer_lookat=modesuite_sheet_target,
            objects={
                BOOK: ObjectPlacement(pos=book_root_pos),
                MODESUITE_SHEET: ObjectPlacement(pos=modesuite_sheet_root_pos, yaw=MODESUITE_SHEET_YAW),
                MODESUITE_SHEET_HANDLE: ObjectPlacement(pos=modesuite_sheet_handle_root_pos, yaw=MODESUITE_SHEET_YAW),
            },
            cameras={
                "side_cam_left": CameraPose(
                    eye=(2.874932, -2.608966, 1.74),
                    target=modesuite_sheet_target,
                ),
                "side_cam_right": CameraPose(
                    eye=(1.60, -2.61, 1.74),
                    target=modesuite_sheet_target,
                ),
            },
            metadata={
                "room": "kitchen",
                "layout": "8",
                "style": "8",
                "workspace": "existing front counter; near edge y=-2.849912, top z=0.92",
                "object": "textured book on a half-scale MoDeSuite PBD sheet with attached rigid handle",
                "sheet_initial_overhang": "0.025 m beyond the robot-side counter edge",
                "task": "pull the sheet until 5 cm of the book overhangs the near edge, then lift the book 6 cm",
            },
        )
    ]
