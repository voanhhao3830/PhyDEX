# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Selectable primitive and USD destination boxes for throwing tasks."""

from dataclasses import dataclass

import isaaclab.sim as sim
import numpy as np
from isaaclab.assets import RigidObjectCfg

from .....assets.objects import object_usd_path
from .env_cfg import BOX_SIZE, DestinationBox, fixed_cuboid

# Asset name, prim name, local centre and size; the origin is the floor underside.
PRIMITIVE_BOX_PARTS = (
    ("destination", "BoxFloor", (0.0, 0.0, 0.01), (0.34, 0.34, 0.02)),
    ("box_left", "BoxLeft", (0.0, -0.16, 0.13), (0.34, 0.02, 0.22)),
    ("box_right", "BoxRight", (0.0, 0.16, 0.13), (0.34, 0.02, 0.22)),
    ("box_front", "BoxFront", (-0.16, 0.0, 0.13), (0.02, 0.30, 0.22)),
    ("box_back", "BoxBack", (0.16, 0.0, 0.13), (0.02, 0.30, 0.22)),
)
DESTINATION_ASSET_NAMES = tuple(part[0] for part in PRIMITIVE_BOX_PARTS)


SHOE_BOX_ASSET_ID = "robotwin/box/shoe-box"


@dataclass(frozen=True)
class BoxBounds:
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    @property
    def center(self):
        return tuple((low + high) / 2 for low, high in zip(self.lower, self.upper))

    @property
    def size(self):
        return tuple(high - low for low, high in zip(self.lower, self.upper))


@dataclass(frozen=True)
class ShoeBoxGeometry:
    colliders: tuple[BoxBounds, ...]
    cavity: BoxBounds
    outer: BoxBounds

    @classmethod
    def from_colliders(cls, colliders):
        """Bound the open interior of the asset's floor pieces and four upright walls.

        Wall AABBs define a conservative rectangular opening. The floor consists of pieces at different heights, so containment starts at the lowest floor top; the authored colliders enforce contact with each higher piece.
        """
        colliders = tuple(colliders)
        bounds = np.asarray([(box.lower, box.upper) for box in colliders], dtype=float)
        if bounds.shape != (len(colliders), 2, 3) or not len(colliders):
            raise ValueError("Shoe-box colliders must have three-dimensional bounds")
        if not np.isfinite(bounds).all() or (bounds[:, 1] <= bounds[:, 0]).any():
            raise ValueError("Shoe-box colliders must have finite positive dimensions")
        lower, upper = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
        outer = BoxBounds(tuple(lower), tuple(upper))
        sizes = bounds[:, 1] - bounds[:, 0]
        wall_mask = sizes[:, 2] > (upper[2] - lower[2]) / 2
        if not wall_mask.any() or wall_mask.all():
            raise ValueError("Shoe-box needs separate floor and upright wall colliders")
        walls = bounds[wall_mask]
        wall_axes = sizes[wall_mask, :2].argmin(axis=1)
        centers = walls.mean(axis=1)
        for axis in (0, 1):
            negative = walls[(wall_axes == axis) & (centers[:, axis] < outer.center[axis])]
            positive = walls[(wall_axes == axis) & (centers[:, axis] > outer.center[axis])]
            if not len(negative) or not len(positive):
                raise ValueError("Shoe-box needs opposing walls on both horizontal axes")
            lower[axis] = negative[:, 1, axis].max()
            upper[axis] = positive[:, 0, axis].min()
        lower[2] = bounds[~wall_mask, 1, 2].min()
        upper[2] = walls[:, 1, 2].min()
        if (upper <= lower).any():
            raise ValueError("Shoe-box colliders do not leave an open interior")
        return cls(colliders, BoxBounds(tuple(lower), tuple(upper)), outer)


def load_shoe_box_geometry(usd_path: str) -> ShoeBoxGeometry:
    """Read the native Z-up, metre-scale asset after Kit makes USD bindings available."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("The throwing shoe-box must be authored in metres with Z up")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
    colliders = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            bound = cache.ComputeWorldBound(prim).ComputeAlignedBox()
            colliders.append(BoxBounds(tuple(bound.GetMin()), tuple(bound.GetMax())))
    return ShoeBoxGeometry.from_colliders(colliders)


def configure_destination(cfg, kind: str, position: tuple[float, float, float]) -> BoxBounds:
    """Set the box assets and interior volume; return local outer bounds.

    ``position`` is the unrotated box's base in environment coordinates. ``primitive`` uses five cuboids; ``shoe_box`` uses the authored USD walls and floor. Scene configs declare all five destination asset slots so switching boxes clears unused walls. The task's success criteria remain independent of the selected box.
    """
    if len(position) != 3 or not np.isfinite(position).all():
        raise ValueError("Destination position must contain three finite coordinates")
    if kind == "primitive":
        assets = {
            name: fixed_cuboid(prim, tuple(a + b for a, b in zip(position, offset)), size, (0.05, 0.18, 0.40))
            for name, prim, offset, size in PRIMITIVE_BOX_PARTS
        }
        volume = DestinationBox(center=(position[0], position[1], position[2] + 0.13), size=BOX_SIZE)
        outer = BoxBounds((-0.17, -0.17, 0.0), (0.17, 0.17, 0.24))
        geometry = None
    elif kind == "shoe_box":
        usd_path = object_usd_path(SHOE_BOX_ASSET_ID)
        geometry = load_shoe_box_geometry(usd_path)
        assets = {
            "destination": RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Destination",
                init_state=RigidObjectCfg.InitialStateCfg(pos=position),
                spawn=sim.UsdFileCfg(
                    usd_path=usd_path,
                    rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
                ),
            ),
        }
        volume = DestinationBox(
            center=tuple(a + b for a, b in zip(position, geometry.cavity.center)), size=geometry.cavity.size
        )
        outer = geometry.outer
    else:
        raise ValueError(f"Unknown destination type {kind!r}; choose 'primitive' or 'shoe_box'")

    for name in DESTINATION_ASSET_NAMES:
        setattr(cfg.scene, name, assets.get(name))
    cfg.destination_box = volume
    cfg.collision_prims = tuple(name for name in cfg.collision_prims if name not in DESTINATION_ASSET_NAMES)
    if geometry is None:
        cfg.collision_prims += tuple(assets)
    return outer
