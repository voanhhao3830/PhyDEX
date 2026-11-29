"""Reuse the current RoboCasa throwing workcell for the RoboTwin hammer."""
from dataclasses import replace

from ....uniform_object.static_destination.throw_object_robocasa.scenes import throw_object_robocasa_task_variants


def throw_hammer_task_variants():
    return [replace(variant, metadata={
        **variant.metadata,
        "object": "RoboTwin 020_hammer/base0",
        "reference": "RoboCasa layout-8 throwing workcell; hammer at the existing pickup location",
    }) for variant in throw_object_robocasa_task_variants()]
