"""The existing throwing workcell with a sealed water container."""
from dataclasses import replace
from ....uniform_object.static_destination.throw_object_robocasa.scenes import throw_object_robocasa_task_variants


def throw_water_task_variants():
    return [replace(v, metadata={**v.metadata, 'object': 'sealed transparent container with PBD water'})
            for v in throw_object_robocasa_task_variants()]
