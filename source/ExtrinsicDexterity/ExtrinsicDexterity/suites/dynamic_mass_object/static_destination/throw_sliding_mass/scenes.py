"""Use the current RoboCasa throwing workcell with internal moving ballast."""
from dataclasses import replace
from ....uniform_object.static_destination.throw_object_robocasa.scenes import throw_object_robocasa_task_variants


def throw_sliding_mass_task_variants():
    return [replace(v, metadata={**v.metadata, "object": "sealed tube with passive sliding ballast"})
            for v in throw_object_robocasa_task_variants()]
