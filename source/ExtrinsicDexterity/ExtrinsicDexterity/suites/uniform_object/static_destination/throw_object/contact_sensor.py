# Adapted from IsaacLab-Extrinsic-Dexterity. See REFERENCE_LICENSE.txt and the repository README for provenance.
"""Resolve per-body contact filters from the referenced ThrowObject workcell assets."""

from dataclasses import MISSING

from pxr import UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass


class ThrowObjectContactSensor(ContactSensor):
    """Report each robot link separately, followed by table, floor, and robot mount."""

    def _initialize_impl(self) -> None:
        env_expression = self.cfg.env_prim_path or self.cfg.prim_path.rsplit("/", 1)[0]
        env_path = str(sim_utils.find_matching_prims(env_expression, stage=self.stage)[0].GetPath())

        def rigid_bodies(asset_name: str) -> list[str]:
            prims = sim_utils.get_all_matching_child_prims(
                f"{env_path}/{asset_name}",
                predicate=lambda prim: (
                    prim.HasAPI(UsdPhysics.RigidBodyAPI)
                    and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
                ),
                stage=self.stage,
            )
            return [str(prim.GetPath()).replace(env_path, env_expression, 1) for prim in prims]

        robot_paths = rigid_bodies("Robot")
        finger_paths = []
        for name in self.cfg.finger_body_names:
            matches = [path for path in robot_paths if path.endswith(f"/{name}")]
            if len(matches) != 1:
                raise ValueError(f"ThrowObject requires one {name} rigid body per robot; found {matches}")
            finger_paths.extend(matches)
        robot_paths = finger_paths + sorted(path for path in robot_paths if path not in finger_paths)
        self.robot_filter_count = len(robot_paths)
        # Surfaces the object must not be resting on once released. The destination
        # is deliberately absent: landing in it is the success, not a failure.
        forbidden_paths = []
        for name in self.cfg.forbidden_asset_names:
            paths = rigid_bodies(name)
            if len(paths) != 1:
                raise ValueError(f"ThrowObject requires one rigid body in {name}; found {paths}")
            forbidden_paths.extend(paths)
        if self.cfg.ground_prim_path is not None:
            floor = sim_utils.get_first_matching_child_prim(
                self.cfg.ground_prim_path,
                predicate=lambda prim: prim.GetTypeName() == "Plane", stage=self.stage,
            )
            if floor is None:
                raise ValueError(
                    f"ThrowObject requires a collidable Plane under {self.cfg.ground_prim_path};"
                    " set ground_prim_path=None for a scene that supplies its own floor.")
            forbidden_paths.insert(min(1, len(forbidden_paths)), str(floor.GetPath()))
        self.forbidden_filter_count = len(forbidden_paths)
        # PhysX pairs each sensor with one body per filter column, including articulated robot links.
        self.cfg.filter_prim_paths_expr = robot_paths + forbidden_paths
        super()._initialize_impl()


@configclass
class ThrowObjectContactSensorCfg(ContactSensorCfg):
    """Select the two grasping finger links before resolving contact filters."""

    env_prim_path: str | None = None
    """Environment root for objects nested inside an assembly; defaults to the sensor's parent."""

    forbidden_asset_names: tuple[str, ...] = ("Table", "RobotMount")
    """Scene assets the released object must not come to rest against."""

    ground_prim_path: str | None = "/World/GroundPlane"
    """Ground plane to add to that set, or None when the scene provides its own floor."""

    class_type: type = ThrowObjectContactSensor
    finger_body_names: tuple[str, str] = MISSING
