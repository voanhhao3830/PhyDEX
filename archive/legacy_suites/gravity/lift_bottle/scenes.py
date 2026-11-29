# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""LiftBottle across RoboCasa layout 8 styles and the InteriorAgent/iTHOR work surfaces."""

from dataclasses import dataclass, replace

from ....envs.scene_variant import CameraPose, SceneVariant
from ...cameras import WristCameraMount
from ..lift_book.scenes import (
    ROBOCASA_8_6,
    LiftBookSceneVariant,
    SupportSurface,
    lift_book_task_variants,
)

WRIST_MOUNT = WristCameraMount()

BOTTLE = "bottle"
"""Scene entity name of the bottle being lifted."""

_BOOK = "book"
_GLASS_WALL = "glass_wall"
_BOOK_ORIGIN_TO_BOTTOM = 0.0531


@dataclass(frozen=True)
class LiftBottleSceneVariant(SceneVariant):
    """A LiftBook scene with the source task's horizontal bottle and no wall."""

    support_surface: SupportSurface | None = None


def _retarget(
    point: tuple[float, float, float],
    old: tuple[float, float, float],
    new: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Retarget a camera only when it was aimed at the source book."""
    return new if point == old else point


def _lift_bottle_variant(
    source: LiftBookSceneVariant, *, resting_origin_height: float, roll: float, pitch: float
) -> LiftBottleSceneVariant:
    """Replace one LiftBook placement with the horizontal bottle and remove its wall."""
    book = source.placement(_BOOK)
    root_z_delta = resting_origin_height - _BOOK_ORIGIN_TO_BOTTOM
    bottle_pos = (book.pos[0], book.pos[1], book.pos[2] + root_z_delta)
    bottle = replace(
        book,
        pos=bottle_pos,
        roll=roll,
        pitch=pitch,
        pose_range={axis: limits for axis, limits in book.pose_range.items() if axis in {"x", "y", "z", "yaw"}},
    )
    objects = {name: placement for name, placement in source.objects.items() if name not in {_BOOK, _GLASS_WALL}}
    objects[BOTTLE] = bottle
    cameras = {
        name: CameraPose(
            eye=pose.eye,
            target=_retarget(pose.target, book.pos, bottle_pos),
        )
        for name, pose in source.cameras.items()
    }
    metadata = {key: value for key, value in source.metadata.items() if key != _GLASS_WALL}
    metadata["object"] = "RoboCasa bottled_water_8"
    metadata["derived_from"] = f"LiftBook scene variant {source.slug}"

    return LiftBottleSceneVariant(
        slug=source.slug,
        collection=source.collection,
        scene_id=source.scene_id,
        stage_pos=source.stage_pos,
        stage_rot=source.stage_rot,
        stage_scale=source.stage_scale,
        robot_pos=source.robot_pos,
        robot_yaw=source.robot_yaw,
        viewer_eye=source.viewer_eye,
        viewer_lookat=(
            _retarget(source.viewer_lookat, book.pos, bottle_pos) if source.viewer_lookat is not None else None
        ),
        objects=objects,
        cameras=cameras,
        metadata=metadata,
        support_surface=source.support_surface,
    )


def _robocasa_layout_8_variant(
    style_index: int, *, resting_origin_height: float, roll: float, pitch: float
) -> LiftBottleSceneVariant:
    """Use the 8-6 bottle, robot and camera arrangement with one layout-8 visual style."""
    reference = _lift_bottle_variant(ROBOCASA_8_6, resting_origin_height=resting_origin_height, roll=roll, pitch=pitch)
    return replace(
        reference,
        slug=f"Robocasa-8-{style_index}",
        scene_id=f"robocasa-robocasakitchen-8-{style_index}",
        metadata={**reference.metadata, "style": str(style_index)},
    )


def lift_bottle_task_variants(
    *, resting_origin_height: float, roll: float, pitch: float
) -> list[LiftBottleSceneVariant]:
    """Build independent placements using the task's resting root height in meters and tilt in radians."""
    variants = [
        _robocasa_layout_8_variant(style, resting_origin_height=resting_origin_height, roll=roll, pitch=pitch)
        for style in range(1, 11)
    ]
    variants.extend(
        _lift_bottle_variant(source, resting_origin_height=resting_origin_height, roll=roll, pitch=pitch)
        for source in lift_book_task_variants()
        if source.collection != "robocasa"
    )
    return variants
