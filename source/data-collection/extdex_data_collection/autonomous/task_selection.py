"""Resolve one object selector and destination into existing simulator tasks."""
import re

DYNAMIC_OBJECTS = {
    "cube": "CubeBottle", "tablets": "PillBottle", "tennis": "TennisCan",
    "scissors": "Scissors", "lighter": "Lighter", "stapler": "Stapler",
}


def resolve_selection(values, *, object=None, destination=None, scene=None):
    values = dict(values)
    selector = object if object is not None else values.pop("object", None)
    values.pop("object", None)
    selected_destination = destination if destination is not None else values.pop("destination", "static")
    values.pop("destination", None)
    selected_scene = scene if scene is not None else values.pop("scene", "8-8")
    values.pop("scene", None)
    if selector is None:
        if object is not None or destination is not None or scene is not None:
            raise ValueError("Object selection requires an object selector")
        return values  # Existing low-level task configurations remain loadable.
    if "task" in values:
        raise ValueError("Use object selection or an explicit task, not both")
    if selected_destination not in ("static", "multiple", "dynamic"):
        raise ValueError("destination must be static, multiple or dynamic")
    if not isinstance(selected_scene, str) or not re.fullmatch(r"(?:[1-9]|10)-(?:[1-9]|10)", selected_scene):
        raise ValueError("scene must be kitchen-style, each in 1..10 (for example 8-8)")
    if not isinstance(selector, str):
        raise ValueError("object must be uniform/category/variant, irregular/category/variant, or dynamic/name")
    parts = selector.split("/")
    moving = selected_destination == "dynamic"
    if parts[0] == "dynamic":
        if len(parts) != 2 or parts[1] not in DYNAMIC_OBJECTS:
            raise ValueError(f"Unknown dynamic object; choose {sorted(DYNAMIC_OBJECTS)}")
        name = parts[1]
        if moving and name not in ("tennis", "scissors", "lighter"):
            raise ValueError("Moving dynamic-mass tasks currently support tennis, scissors and lighter")
        task = "Throw" + ("MovingTarget" if moving else "") + DYNAMIC_OBJECTS[name] + "Robocasa"
        suffix = ""
        for key, value in {
            "object_mass_randomization": True, "object_friction_randomization": True,
            "com_mode": "geometry", "com_range_m": 0.0, "com_size_fraction": .15,
            "com_max_offset_m": .015, "compound_mass_scale_range": [.5, 1.5],
            "compound_friction_scale_range": [.8, 1.2],
            "compound_position_range_m": .10, "compound_yaw_range_deg": 180.,
        }.items():
            values.setdefault(key, value)
    elif parts[0] in ("uniform", "irregular"):
        if len(parts) != 3 or any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", p) for p in parts[1:]):
            raise ValueError("Catalog objects require family/category/variant")
        name = parts[1].replace("_", " ")
        family = "rigid_object" if parts[0] == "uniform" else "irregular_object"
        suffix = "-" + "-".join([family, *parts[1:]])
        task = "ThrowMovingTargetRobocasa" if moving else "ThrowObjectRobocasa"
    else:
        raise ValueError("Object family must be uniform, irregular or dynamic")
    if values.get("motion_source", "curobo") != "curobo":
        raise ValueError("Unified collection uses motion_source=curobo")
    if values.get("throw_bank_mode", "off") != "off":
        raise ValueError("Unified collection optimizes each throw with SLSQP; throw banks must be off")
    values["task"] = f"ExtDex-Inertial-{task}-Robocasa-{selected_scene}{suffix}"
    values["source_object_name"] = name
    values["task_prompt"] = f"Pick up the {name} and throw it into the instructed target."
    # Reuse the same target identities for single and multiple destinations.
    pool = values.pop("target_pool", ())
    if selected_destination == "multiple":
        values.setdefault("destination_count", 2)
        values.setdefault("destination_pool", pool)
        values["container_success_mode"] = "center_overlap"
        values["instruction_name_style"] = "plain"
    else:
        if values.get("destination_count", 1) != 1 or values.get("destination_pool"):
            raise ValueError("Static/dynamic destinations require one target")
        values["target_pool"] = pool
    return values
