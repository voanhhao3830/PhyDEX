# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manipulable objects a task can place into a scene.

A task declares *which* objects it needs (here and in its scene configuration); a scene variant
says *where* they go in each scene. Keeping the two apart is what lets the same task run in several
kitchens without duplicating the object definitions.

Objects come from three sources:

* primitive shapes - :func:`box_object`, :func:`cylinder_object`. No asset download, exact
  dimensions, and the natural choice for extrinsic dexterity: a thin slab that cannot be pinched
  off a flat surface directly.
* USD files - :func:`usd_object`, taking either an absolute path or a nucleus URL such as
  ``f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd"``.
* anything else you build yourself: pass a spawn configuration to :func:`rigid_object`.

Furniture is different: a table the robot is bolted to must not be a rigid body, or the robot's own
weight and reaction forces would shove it around. Use :func:`static_prop` for those.

Physics is left at PhysX's own defaults - solver counts, contact offsets and friction are not
tuned here. Tune them per object, in the task that needs it, once you have seen the behaviour that
asks for it.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

IDENTITY_ROT = (1.0, 0.0, 0.0, 0.0)

##
# Object asset root resolution.
##
#
# Mirrors the scheme in :mod:`.scenes`: objects are downloaded from the same Hugging Face dataset
# (see :obj:`.scenes.ASSETS_HF_REPO`), under that repo's own ``object/`` top-level directory.

OBJECTS_HF_REPO = "extrinsic-dexterity-project/ExtrinsicDexterity-Issac"
OBJECTS_DIR_ENV_VAR = "EXTRINSIC_DEXTERITY_OBJECTS_DIR"
"""Name of the environment variable pointing at the root of the downloaded object assets."""

DEFAULT_OBJECTS_DIR = "~/ExtrinsicDexterity/object"
"""Root used when :obj:`OBJECTS_DIR_ENV_VAR` is not set. See :obj:`.scenes.DEFAULT_SCENES_DIR`."""


def objects_dir() -> str:
    """Return the root directory holding all downloaded objects.

    Resolved on every call (not cached at import time) so that the environment variable can be
    set from a launch script before the first environment is created.
    """
    return os.path.expanduser(os.environ.get(OBJECTS_DIR_ENV_VAR, DEFAULT_OBJECTS_DIR))


def object_stage_path(name: str, filename: str = "object.usda") -> str:
    """Absolute path of a downloaded object's root USD.

    Args:
        name: Name of the object's directory below :func:`objects_dir`, e.g. ``"book"``.
        filename: Name of the root USD file inside that directory.

    Raises:
        FileNotFoundError: If the object's root USD is not on disk. The error lists what is
            available, since a missing object usually means an incomplete download or a wrong
            value for :obj:`OBJECTS_DIR_ENV_VAR`.
    """
    root = objects_dir()
    path = os.path.join(root, name, filename)
    if not os.path.isfile(path):
        available = (
            sorted(entry for entry in os.listdir(root) if os.path.isdir(os.path.join(root, entry)))
            if os.path.isdir(root)
            else []
        )
        hint = ", ".join(available[:10]) + (", ..." if len(available) > 10 else "") if available else "none"
        raise FileNotFoundError(
            f"Object '{name}' not found at: {path}"
            f"\n  Objects root: {root} (override with ${OBJECTS_DIR_ENV_VAR})"
            f"\n  Available objects: {hint}"
        )
    return path


def object_usd_path(asset_id: str, *, collection: str = "objects") -> str:
    """Return the USD entry point for ``<source>/<category>/<variant>``.

    The default downloads the entire object directory into Hugging Face's cache, including all texture and USD layer dependencies. Authentication and offline mode follow huggingface_hub.

    ``collection`` selects ``objects`` (the default) or ``objects_new`` in the dataset. An explicit ``EXTRINSIC_DEXTERITY_OBJECTS_DIR`` or ``EXTRINSIC_DEXTERITY_OBJECTS_NEW_DIR``, respectively, selects an already-downloaded directory. Missing local assets are errors rather than a network fallback.

    Resolution happens when building an environment, never when registering its task.
    """
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_-]*", asset_id):
        raise ValueError(f"Expected an object ID '<source>/<category>/<variant>', received {asset_id!r}.")

    if collection not in ("objects", "objects_new"):
        raise ValueError(f"Unknown object collection: {collection!r}. Expected 'objects' or 'objects_new'.")
    env_var = OBJECTS_DIR_ENV_VAR if collection == "objects" else "EXTRINSIC_DEXTERITY_OBJECTS_NEW_DIR"
    configured_root = os.environ.get(env_var)
    if configured_root is not None:
        if not configured_root.strip():
            raise ValueError(f"{env_var} must point to a downloaded {collection} directory.")
        path = Path(configured_root).expanduser().resolve() / asset_id / "object.usd"
    else:
        from huggingface_hub import snapshot_download

        directory = f"{collection}/{asset_id}"
        snapshot = snapshot_download(
            repo_id=OBJECTS_HF_REPO,
            repo_type="dataset",
            allow_patterns=[f"{directory}/*"],
        )
        path = Path(snapshot) / directory / "object.usd"

    if not path.is_file():
        raise FileNotFoundError(f"Object {asset_id!r} is missing its USD entry point: {path}")
    return str(path)


@dataclass(frozen=True)
class ObjectGeometry:
    """Collision hull in asset coordinates, dimensions in meters, and mass in kg."""

    support_vertices: tuple[tuple[float, float, float], ...]
    size: tuple[float, float, float]
    mass: float


def read_object_geometry(usd_path: str | Path) -> ObjectGeometry:
    """Read composed collision meshes and mass after the USD runtime has started."""
    # Load geometry dependencies only when inspecting an asset.
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull, QhullError

    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root or not root.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f"Object USD must have a rigid-body default prim: {usd_path}")
    mass = UsdPhysics.MassAPI(root).GetMassAttr().Get()
    if mass is None or not math.isfinite(mass) or mass <= 0:
        raise ValueError(f"Object USD must define a positive finite mass: {usd_path}")
    transforms = UsdGeom.XformCache()
    meshes = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
            raise ValueError(f"Collision mesh has no valid vertices: {usd_path}, {prim.GetPath()}")
        transform = np.asarray(transforms.GetLocalToWorldTransform(prim))
        points = vertices @ transform[:3, :3] + transform[3, :3]
        if not np.isfinite(points).all():
            raise ValueError(f"Collision mesh has non-finite vertices: {usd_path}, {prim.GetPath()}")
        meshes.append(points)
    if not meshes:
        raise ValueError(f"Object USD has no collision meshes: {usd_path}")
    points = np.concatenate(meshes)
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError(f"Object collision meshes must define a three-dimensional hull: {usd_path}") from exc
    bounds = (
        UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), ["default", "proxy", "render"], useExtentsHint=False, ignoreVisibility=True
        )
        .ComputeWorldBound(root)
        .ComputeAlignedRange()
    )
    size = np.asarray(bounds.GetMax()) - np.asarray(bounds.GetMin())
    if not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError(f"Object USD must define positive finite dimensions: {usd_path}")
    return ObjectGeometry(tuple(map(tuple, points[hull.vertices])), tuple(size), float(mass))


##
# Object builders.
##


NEVER_SLEEP = dict(sleep_threshold=0.0, stabilization_threshold=0.0)
"""Keep a manipulable object simulating even when it is momentarily still.

PhysX parks a rigid body whose kinetic energy stays under ``sleep_threshold`` for a few frames,
and **a sleeping body ignores gravity** - it will not start moving again until something touches
it. For a box on a table that is exactly the optimisation you want. For the object a demonstration
is about, it is a trap: nudge a book into a tilted, metastable lean and it goes quiet there
instead of toppling, then jumps back to life the moment the gripper brushes it again. From behind
the keyboard that reads as physics only running while the robot moves.

Worse, it is recorded that way. A demonstration where the object hangs at an angle no real object
would hold is not data anyone can learn the right thing from.

The saving is one body's integration, which is nothing next to what this scene already spends on
rendering.
"""


def _never_sleep(spawn):
    """Apply :obj:`NEVER_SLEEP` to a spawn configuration's rigid-body properties."""
    props = getattr(spawn, "rigid_props", None)
    if props is not None:
        for name, value in NEVER_SLEEP.items():
            setattr(props, name, value)
    return spawn


def rigid_object(
    prim_path: str,
    spawn,
    pos: tuple[float, float, float],
    rot: tuple[float, float, float, float] = IDENTITY_ROT,
) -> RigidObjectCfg:
    """Wrap a spawn configuration into a rigid object resting at a pose.

    Poses usually come from a scene variant, as
    ``**variant.placement("book").spawn_pose()``.
    """
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=_never_sleep(spawn),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
    )


def box_object(
    prim_path: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    rot: tuple[float, float, float, float] = IDENTITY_ROT,
    mass: float = 0.2,
    color: tuple[float, float, float] = (0.8, 0.2, 0.2),
) -> RigidObjectCfg:
    """A solid box, sized in meters."""
    return rigid_object(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.6),
        ),
        pos=pos,
        rot=rot,
    )


def cylinder_object(
    prim_path: str,
    pos: tuple[float, float, float],
    radius: float,
    height: float,
    rot: tuple[float, float, float, float] = IDENTITY_ROT,
    mass: float = 0.2,
    color: tuple[float, float, float] = (0.2, 0.4, 0.8),
) -> RigidObjectCfg:
    """A solid cylinder, sized in meters."""
    return rigid_object(
        prim_path=prim_path,
        spawn=sim_utils.CylinderCfg(
            radius=radius,
            height=height,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.6),
        ),
        pos=pos,
        rot=rot,
    )


def usd_object(
    prim_path: str,
    pos: tuple[float, float, float],
    usd_path: str,
    rot: tuple[float, float, float, float] = IDENTITY_ROT,
    scale: tuple[float, float, float] | None = None,
    mass: float | None = None,
) -> RigidObjectCfg:
    """An object loaded from a USD file.

    Args:
        prim_path: Prim path the object is spawned at.
        pos: Resting position of the object, in the environment frame.
        usd_path: Absolute path or nucleus URL of the asset.
        rot: Resting orientation as a ``(w, x, y, z)`` quaternion.
        scale: Optional scale, for assets not authored in meters.
        mass: Optional mass override, in kg. Defaults to whatever the asset authors specified.
    """
    return rigid_object(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            scale=scale,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass) if mass is not None else None,
        ),
        pos=pos,
        rot=rot,
    )


##
# Static props.
##


def static_prop(
    prim_path: str,
    pos: tuple[float, float, float],
    usd_path: str,
    rot: tuple[float, float, float, float] = IDENTITY_ROT,
    scale: tuple[float, float, float] | None = None,
) -> AssetBaseCfg:
    """A prop that never moves - a table, a mount, a fixture the robot works against.

    Spawned as an :class:`~isaaclab.assets.AssetBaseCfg`, so it gets no rigid body view: the
    colliders authored in the USD still stop things passing through it, but nothing can push it.
    Collision properties are left as the asset author set them.

    Args:
        prim_path: Prim path the prop is spawned at.
        pos: Position of the prop's origin, in the environment frame.
        usd_path: Absolute path or nucleus URL of the asset.
        rot: Orientation as a ``(w, x, y, z)`` quaternion.
        scale: Optional scale, for assets not authored in meters.
    """
    return AssetBaseCfg(
        prim_path=prim_path,
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
        spawn=sim_utils.UsdFileCfg(usd_path=usd_path, scale=scale),
    )


def static_box(
    prim_path: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    rot: tuple[float, float, float, float] = IDENTITY_ROT,
    color: tuple[float, float, float] = (0.55, 0.45, 0.35),
    visible: bool = True,
) -> AssetBaseCfg:
    """A static box, for a table or plinth of exactly known dimensions.

    Useful when the geometry has to be certain - a robot bolted to a surface needs that surface's
    height to be a number you chose, not one you inferred from an asset's bounding box.

    Note:
        ``pos`` is the box *centre*, so a table of height ``h`` standing on the floor has
        ``pos.z = h / 2`` and its work surface at ``h``.
    """
    return AssetBaseCfg(
        prim_path=prim_path,
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
        spawn=sim_utils.CuboidCfg(
            size=size,
            visible=visible,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.8),
        ),
    )


def static_glass_box(
    prim_path: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    rot: tuple[float, float, float, float] = IDENTITY_ROT,
    color: tuple[float, float, float] = (0.55, 0.82, 1.0),
    opacity: float = 1.0,
) -> AssetBaseCfg:
    """A fixed, collidable glass panel with dimensions in meters.

    The default is an opaque pale blue so it remains visible against the wood counter in Isaac
    Sim's RTX camera output. The material controls appearance only. The cuboid remains an ordinary
    static collider, so rigid objects cannot pass through it.
    """
    return AssetBaseCfg(
        prim_path=prim_path,
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color,
                roughness=0.1,
                metallic=0.0,
                opacity=opacity,
            ),
        ),
    )
