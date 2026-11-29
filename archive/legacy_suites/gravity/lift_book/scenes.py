# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RoboCasa, InteriorAgent and iTHOR variants for the lift-book task.

The poses reproduce ``lift_book_no_light_camera_randomization_8_8.yaml`` spatially: the existing
front counter is the work surface, the book lies near its center, and the glass barrier follows
its far edge. RoboCasa 8-6, 8-7 and 8-8 share this base layout and differ only in visual style.
Registered task variants override the 8-8 robot heading to 180 degrees without changing the base
variant. LiftBottle uses the 8-6 heading for every RoboCasa layout-8 style. The InteriorAgent variants move that arrangement onto existing furniture in
``kujiale_0009``, ``kujiale_0020`` and ``kujiale_0031``. The task uses the project's calibrated UR5e
with Robotiq 2F-85 rather than the Panda/Omron model used by the MuJoCo reference. The iTHOR variants
rigidly rotate and translate the same robot, book, barrier and camera arrangement onto usable tables
in FloorPlan 1, 4 and 5.
"""

import math
from dataclasses import dataclass, replace

from ....envs.scene_variant import CameraPose, ObjectPlacement, SceneVariant
from ...cameras import WristCameraMount

WRIST_MOUNT = WristCameraMount()

DEFAULT_GLASS_WALL_SIZE = (1.90, 0.02, 0.06)
"""Reference glass-wall dimensions as width, thickness and height in meters."""


@dataclass(frozen=True)
class SupportSurface:
    """An invisible collision box reinforcing an unreliable scene-authored work surface."""

    pos: tuple[float, float, float]
    """Box center in the environment frame, in meters."""

    size: tuple[float, float, float]
    """Full box dimensions in meters."""


@dataclass(frozen=True)
class LiftBookSceneVariant(SceneVariant):
    """A lift-book scene with a barrier sized for its available work surface."""

    glass_wall_size: tuple[float, float, float] = DEFAULT_GLASS_WALL_SIZE
    support_surface: SupportSurface | None = None
    book_visual_offset: tuple[float, float, float] | None = None


# Reference x-y poses from the RoboCasa layout-8 arrangement. An iTHOR placement transforms every
# point about the barrier center, preserving all pairwise offsets between the robot, book, barrier
# and fixed cameras.
_REFERENCE_WALL_XY = (2.75, -3.39)
_REFERENCE_ROBOT_XY = (2.1065413, -2.399912)
_REFERENCE_BOOK_XY = (2.3749295, -3.1714643)
_REFERENCE_SIDE_CAM_LEFT_XY = (2.874932, -2.608966)
_REFERENCE_SIDE_CAM_RIGHT_XY = (1.60, -2.61)


def _transform_reference_xy(
    point: tuple[float, float],
    wall_xy: tuple[float, float],
    yaw_delta: float,
) -> tuple[float, float]:
    """Rigidly transform a reference x-y point around the glass-wall center."""
    offset_x = point[0] - _REFERENCE_WALL_XY[0]
    offset_y = point[1] - _REFERENCE_WALL_XY[1]
    cos_yaw = math.cos(yaw_delta)
    sin_yaw = math.sin(yaw_delta)
    return (
        wall_xy[0] + cos_yaw * offset_x - sin_yaw * offset_y,
        wall_xy[1] + sin_yaw * offset_x + cos_yaw * offset_y,
    )


def _ithor_floorplan_variant(
    scene_number: int,
    *,
    stage_z: float,
    wall_xy: tuple[float, float],
    yaw_delta: float,
    wall_width: float,
    support_surface: SupportSurface,
    book_pose_range: dict[str, tuple[float, float]],
    workspace: str,
    book_visual_offset: tuple[float, float, float] | None = None,
) -> LiftBookSceneVariant:
    """Place the reference task arrangement on one normalized iTHOR work surface."""
    robot_xy = _transform_reference_xy(_REFERENCE_ROBOT_XY, wall_xy, yaw_delta)
    book_xy = _transform_reference_xy(_REFERENCE_BOOK_XY, wall_xy, yaw_delta)
    side_cam_left_xy = _transform_reference_xy(_REFERENCE_SIDE_CAM_LEFT_XY, wall_xy, yaw_delta)
    side_cam_right_xy = _transform_reference_xy(_REFERENCE_SIDE_CAM_RIGHT_XY, wall_xy, yaw_delta)
    book_pos = (*book_xy, 0.9731)

    return LiftBookSceneVariant(
        slug=f"IThor-FloorPlan{scene_number}",
        collection="ithor",
        scene_id=f"FloorPlan{scene_number}_physics",
        stage_pos=(0.0, 0.0, stage_z),
        robot_pos=(*robot_xy, 0.70),
        robot_yaw=0.5 * math.pi + yaw_delta,
        viewer_eye=(*side_cam_right_xy, 1.74),
        viewer_lookat=book_pos,
        objects={
            "book": ObjectPlacement(
                pos=book_pos,
                yaw=yaw_delta,
                pose_range=book_pose_range,
            ),
            "glass_wall": ObjectPlacement(
                pos=(*wall_xy, 0.95),
                yaw=yaw_delta,
            ),
        },
        cameras={
            "side_cam_left": CameraPose(
                eye=(*side_cam_left_xy, 1.74),
                target=book_pos,
            ),
            "side_cam_right": CameraPose(
                eye=(*side_cam_right_xy, 1.74),
                target=book_pos,
            ),
        },
        metadata={
            "room": "kitchen",
            "workspace": workspace,
            "reference": "RoboCasa layout-8 arrangement transformed rigidly in x-y",
            "glass_wall": f"fixed {wall_width:.2f} x 0.02 x 0.06 m barrier near the far table edge",
        },
        book_visual_offset=book_visual_offset,
        glass_wall_size=(wall_width, 0.02, 0.06),
        support_surface=support_surface,
    )


def _robocasa_layout_8_variant(style_index: int) -> LiftBookSceneVariant:
    """Create one visual style of RoboCasa layout 8 with shared task poses."""
    return LiftBookSceneVariant(
        slug=f"Robocasa-8-{style_index}",
        collection="robocasa",
        scene_id=f"robocasa-robocasakitchen-8-{style_index}",
        # Keep the fixed robot root 0.45 m into the aisle from the counter's near edge at
        # y=-2.849912. Its 0.70 m mounting height and task-specific +90-degree heading remain
        # unchanged across styles.
        robot_pos=(2.1065413, -2.399912, 0.70),
        robot_yaw=-0.5 * math.pi,
        # Match the haov side-right camera as the initial free view.
        viewer_eye=(1.60, -2.61, 1.74),
        viewer_lookat=(2.3749295, -3.1714643, 0.9731),
        objects={
            # Match the haov layout's x/y pose and reset ranges. The converted USD box collider
            # extends 0.0531 m below its root, so z = 0.9731 rests on the counter at z = 0.92.
            "book": ObjectPlacement(
                pos=(2.3749295, -3.1714643, 0.9731),
                yaw=0.0,
                pose_range={
                    "x": (-0.05, 0.0),
                    "y": (-0.05, 0.05),
                    "yaw": (-math.radians(20.0), math.radians(20.0)),
                },
            ),
            # Exact center and size of book_edge_glass_wall in the haov MJCF. It follows the far
            # counter edge and is not between the robot and the book.
            "glass_wall": ObjectPlacement(pos=(2.75, -3.39, 0.95), yaw=0.0),
        },
        # Fixed viewpoints measured from the haov MJCF, aimed at the book on the front counter.
        cameras={
            "side_cam_left": CameraPose(
                eye=(2.874932, -2.608966, 1.74),
                target=(2.3749295, -3.1714643, 0.9731),
            ),
            "side_cam_right": CameraPose(
                eye=(1.60, -2.61, 1.74),
                target=(2.3749295, -3.1714643, 0.9731),
            ),
        },
        metadata={
            "room": "kitchen",
            "layout": "8",
            "style": str(style_index),
            "workspace": "existing front counter; x=[1.80, 3.70], y=[-3.50, -2.85], top z=0.92",
            "reference": "lift_book_no_light_camera_randomization_8_8.yaml",
            "glass_wall": "fixed 1.90 x 0.02 x 0.06 m barrier at the far counter edge",
        },
    )


ROBOCASA_8_6 = _robocasa_layout_8_variant(6)
ROBOCASA_8_7 = _robocasa_layout_8_variant(7)
ROBOCASA_8_8 = _robocasa_layout_8_variant(8)

# The InteriorAgent counter's accessible edge is y=-5.429, compared with y=-2.849912 in the
# RoboCasa reference. Translating the robot, book and cameras by (-1.7249295, -2.579088) preserves
# their x-y offsets and keeps the robot exactly 0.45 m into the open aisle.
# Its physical work surface is authored at z=0.85, so the stage is raised by 0.07 m to normalize
# it to the reference's z=0.92. That preserves all vertical offsets and the common success height.
# The book sits in the clear x=[0.41, 1.02] section between the kettle and knives. The glass wall
# is independently centered at the extreme back edge so it fits between appliances at both ends
# and clears the cooker's rear extent.
INTERIOR_AGENT_KUJIALE_0009_KITCHEN = LiftBookSceneVariant(
    slug="InteriorAgent-Kujiale-0009-Kitchen",
    collection="interior_agent",
    scene_id="kujiale_0009",
    stage_pos=(0.0, 0.0, 0.07),
    robot_pos=(0.3816118, -4.979, 0.70),
    robot_yaw=0.5 * math.pi,
    viewer_eye=(-0.1249295, -5.189088, 1.74),
    viewer_lookat=(0.65, -5.7505523, 0.9731),
    objects={
        "book": ObjectPlacement(
            pos=(0.65, -5.7505523, 0.9731),
            yaw=0.0,
            pose_range={
                "x": (-0.05, 0.0),
                "y": (-0.05, 0.05),
                "yaw": (-math.radians(20.0), math.radians(20.0)),
            },
        ),
        "glass_wall": ObjectPlacement(pos=(0.0, -6.002, 0.95), yaw=0.0),
    },
    cameras={
        "side_cam_left": CameraPose(
            eye=(1.1500025, -5.188054, 1.74),
            target=(0.65, -5.7505523, 0.9731),
        ),
        "side_cam_right": CameraPose(
            eye=(-0.1249295, -5.189088, 1.74),
            target=(0.65, -5.7505523, 0.9731),
        ),
    },
    metadata={
        "room": "kitchen",
        "workspace": (
            "kujiale_0009 cabinet_0009 back counter; x=[-1.367, 1.478], "
            "y=[-6.012, -5.429], authored top z=0.85, normalized world top z=0.92"
        ),
        "reference": "RoboCasa layout-8 robot/book/camera arrangement translated without rotation",
        "glass_wall": "fixed 1.90 x 0.02 x 0.06 m barrier at the back counter edge",
    },
)

# The dining table's visible top is x=[-4.376, -1.717], y=[0.515, 3.174], with its right short
# edge opening into the living room. Place the robot 0.25 m beyond that edge and rotate the
# RoboCasa robot/book/camera arrangement clockwise by 90 degrees so the arm approaches along -x.
# Raising the authored top from z=0.6692 to z=0.92 keeps the existing book, barrier and success
# heights valid. The scene-authored table uses one convex hull for a multi-mesh table and its
# decorations, which does not produce a reliable top collision face. An invisible 2 m square,
# 2 cm thick support surface reinforces the physical tabletop at z=0.92. The book and barrier are
# shifted another 0.30 m along -x toward the table center. A 0.50 m barrier follows the y-axis just
# beyond the book and fits between the two chair rows; the 1.90 m reference barrier would intersect
# chairs at both ends.
INTERIOR_AGENT_KUJIALE_0020_DINING = LiftBookSceneVariant(
    slug="InteriorAgent-Kujiale-0020-Dining",
    collection="interior_agent",
    scene_id="kujiale_0020",
    stage_pos=(0.0, 0.0, 0.2508),
    robot_pos=(-1.4673, 2.1085, 0.70),
    robot_yaw=0.0,
    viewer_eye=(-1.477388, 2.6150413, 1.74),
    viewer_lookat=(-2.3388523, 1.8401118, 0.9731),
    objects={
        "book": ObjectPlacement(
            pos=(-2.3388523, 1.8401118, 0.9731),
            yaw=-0.5 * math.pi,
            pose_range={
                "x": (-0.05, 0.05),
                "y": (0.0, 0.05),
                "yaw": (-math.radians(20.0), math.radians(20.0)),
            },
        ),
        "glass_wall": ObjectPlacement(
            pos=(-2.557388, 1.8401118, 0.95),
            yaw=-0.5 * math.pi,
        ),
    },
    cameras={
        "side_cam_left": CameraPose(
            eye=(-1.476354, 1.3401093, 1.74),
            target=(-2.3388523, 1.8401118, 0.9731),
        ),
        "side_cam_right": CameraPose(
            eye=(-1.477388, 2.6150413, 1.74),
            target=(-2.3388523, 1.8401118, 0.9731),
        ),
    },
    metadata={
        "room": "living room / dining area",
        "workspace": (
            "kujiale_0020 table_0001 right short edge; visible top "
            "x=[-4.376, -1.717], y=[0.515, 3.174], authored top z=0.6692, "
            "normalized world top z=0.92"
        ),
        "reference": "RoboCasa layout-8 arrangement rotated clockwise by 90 degrees",
        "glass_wall": "fixed 0.50 x 0.02 x 0.06 m barrier between the chair rows",
    },
    glass_wall_size=(0.50, 0.02, 0.06),
    support_surface=SupportSurface(
        pos=(-3.0652, 1.8335, 0.91),
        size=(2.00, 2.00, 0.02),
    ),
)

# The dining table's visible top is x=[-1.538, 0.062], y=[9.780, 10.580]. Its two long edges have
# four chairs, while the left short edge opens into the room. Preserve the 0020 arrangement by
# rotating it 180 degrees: the robot stands 0.25 m beyond the left edge and approaches along +x,
# with the book and barrier centered between the chair rows. Raising the authored top from
# z=0.7561 to z=0.92 preserves the task's common vertical poses. An invisible support surface
# covers the usable center of the tabletop so the dynamic book does not depend on the composite
# scene asset's collision mesh.
INTERIOR_AGENT_KUJIALE_0031_DINING = LiftBookSceneVariant(
    slug="InteriorAgent-Kujiale-0031-Dining",
    collection="interior_agent",
    scene_id="kujiale_0031",
    stage_pos=(0.0, 0.0, 0.1639),
    robot_pos=(-1.7879, 10.1801, 0.70),
    robot_yaw=math.pi,
    viewer_eye=(-1.7778, 9.4052, 1.74),
    viewer_lookat=(-0.9163, 10.1801, 0.9731),
    objects={
        "book": ObjectPlacement(
            pos=(-0.9163, 10.1801, 0.9731),
            yaw=0.5 * math.pi,
            pose_range={
                "x": (0.0, 0.05),
                "y": (-0.05, 0.05),
                "yaw": (-math.radians(20.0), math.radians(20.0)),
            },
        ),
        "glass_wall": ObjectPlacement(
            pos=(-0.6978, 10.1801, 0.95),
            yaw=0.5 * math.pi,
        ),
    },
    cameras={
        "side_cam_left": CameraPose(
            eye=(-1.7788, 10.6801, 1.74),
            target=(-0.9163, 10.1801, 0.9731),
        ),
        "side_cam_right": CameraPose(
            eye=(-1.7778, 9.4052, 1.74),
            target=(-0.9163, 10.1801, 0.9731),
        ),
    },
    metadata={
        "room": "kitchen / dining area",
        "workspace": (
            "kujiale_0031 dining_table_0000 left short edge; visible top "
            "x=[-1.538, 0.062], y=[9.780, 10.580], authored top z=0.7561, "
            "normalized world top z=0.92"
        ),
        "reference": "0020 arrangement rotated by 180 degrees",
        "glass_wall": "fixed 0.50 x 0.02 x 0.06 m barrier between the chair rows",
    },
    glass_wall_size=(0.50, 0.02, 0.06),
    support_surface=SupportSurface(
        pos=(-0.7379, 10.1801, 0.91),
        size=(1.35, 0.65, 0.02),
    ),
)

# FloorPlan1's center island is x=[-0.620, 0.500], y=[-1.020, 1.010], with two stools on its
# +x side. Approach from the unobstructed -x side and rotate the complete reference arrangement
# counter-clockwise by 90 degrees. Lowering the authored top from z=1.1181 to z=0.92 preserves
# the task's common vertical poses. The 1.90 m wall fits along the island's 2.03 m long axis.
ITHOR_FLOORPLAN1 = _ithor_floorplan_variant(
    1,
    stage_z=-0.1980999,
    wall_xy=(0.220088, -0.005),
    yaw_delta=0.5 * math.pi,
    wall_width=1.90,
    support_surface=SupportSurface(
        pos=(-0.060, -0.005, 0.91),
        size=(1.08, 1.99, 0.02),
    ),
    book_pose_range={
        "x": (-0.05, 0.05),
        "y": (-0.05, 0.0),
        "yaw": (-math.radians(20.0), math.radians(20.0)),
    },
    workspace=(
        "FloorPlan1 center island; x=[-0.620, 0.500], y=[-1.020, 1.010], "
        "authored top z=1.1181, normalized world top z=0.92"
    ),
)

# FloorPlan4's dining table is x=[-1.036, -0.036], y=[1.686, 3.493], with its -x side open to
# the room. Use the same +90-degree transform as FloorPlan1 and shorten the barrier to 1.70 m so
# it remains inside the table's 1.81 m long axis. Lowering the table top from z=1.038238 to z=0.92
# keeps every task object and camera at the shared vertical pose.
ITHOR_FLOORPLAN4 = _ithor_floorplan_variant(
    4,
    stage_z=-0.1182381,
    wall_xy=(-0.196, 2.5895822),
    yaw_delta=0.5 * math.pi,
    wall_width=1.70,
    support_surface=SupportSurface(
        pos=(-0.536, 2.5895822, 0.91),
        size=(0.96, 1.766, 0.02),
    ),
    book_pose_range={
        "x": (-0.05, 0.05),
        "y": (-0.05, 0.0),
        "yaw": (-math.radians(20.0), math.radians(20.0)),
    },
    workspace=(
        "FloorPlan4 dining table; x=[-1.036, -0.036], y=[1.686, 3.493], "
        "authored top z=1.038238, normalized world top z=0.92"
    ),
)

# FloorPlan5's center island is x=[-1.498, 0.223], y=[-0.4775, 0.3975]. Two stools block its
# +y side, while a 0.50 m aisle separates the -y side from the rear counter. Rotate the complete
# reference arrangement by 180 degrees so the robot occupies that aisle and approaches along +y.
# A 1.60 m wall fits along the island's x-axis, and the authored top is already at z=0.92.
ITHOR_FLOORPLAN5 = _ithor_floorplan_variant(
    5,
    stage_z=-0.0000001,
    wall_xy=(-0.637134, 0.362588),
    yaw_delta=math.pi,
    wall_width=1.60,
    support_surface=SupportSurface(
        pos=(-0.637134, -0.040, 0.91),
        size=(1.68, 0.835, 0.02),
    ),
    book_pose_range={
        "x": (0.0, 0.05),
        "y": (-0.05, 0.05),
        "yaw": (-math.radians(20.0), math.radians(20.0)),
    },
    workspace="FloorPlan5 center island; x=[-1.498, 0.223], y=[-0.4775, 0.3975], authored and normalized top z=0.92",
    # The authored collider extends 3.0588 mm below the visible book. Keep the collider at the
    # verified island top and align the visual bottom with the physical contact plane.
    book_visual_offset=(0.0, 0.0, -0.0030588),
)

SCENE_VARIANTS: list[LiftBookSceneVariant] = [
    ROBOCASA_8_6,
    ROBOCASA_8_7,
    ROBOCASA_8_8,
    INTERIOR_AGENT_KUJIALE_0009_KITCHEN,
    INTERIOR_AGENT_KUJIALE_0020_DINING,
    INTERIOR_AGENT_KUJIALE_0031_DINING,
    ITHOR_FLOORPLAN1,
    ITHOR_FLOORPLAN4,
    ITHOR_FLOORPLAN5,
]

_TASK_ROBOT_YAW_OVERRIDES = {"Robocasa-8-8": math.pi}
"""Task-specific robot headings keyed by scene slug, in world-frame radians."""


def lift_book_task_variants() -> list[LiftBookSceneVariant]:
    """Return the scene variants registered for LiftBook without changing shared base variants."""
    return [
        (
            replace(variant, robot_yaw=_TASK_ROBOT_YAW_OVERRIDES[variant.slug])
            if variant.slug in _TASK_ROBOT_YAW_OVERRIDES
            else variant
        )
        for variant in SCENE_VARIANTS
    ]
