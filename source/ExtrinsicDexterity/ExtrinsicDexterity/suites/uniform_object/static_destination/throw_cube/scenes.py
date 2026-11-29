"""Use the hammer's RoboCasa workcell with a solid cube at the pickup location."""
from dataclasses import replace

from ..throw_object_robocasa.scenes import throw_object_robocasa_task_variants


def throw_cube_task_variants():
    return [replace(variant, metadata={
        **variant.metadata,
        "object": "Solid cube, 0.05 m sides",
        "reference": "RoboCasa throwing workcell; cube at the hammer pickup location",
    }) for variant in throw_object_robocasa_task_variants()]
