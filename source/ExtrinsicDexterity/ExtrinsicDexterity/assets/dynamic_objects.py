# Adapted from IsaacLab-Extrinsic-Dexterity commit 4a37f57.
# See suites/uniform_object/static_destination/throw_object/REFERENCE_LICENSE.txt.
"""Portable compound objects, read through standard USD and PhysX schemas."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import os

from huggingface_hub import snapshot_download

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils

ASSET_REPO = "extrinsic-dexterity-project/ExtrinsicDexterity-Issac"
ASSET_REVISION = "9b1c1e46b7eb778d34ea018d4cdcb19d185f1c8f"
ARTICULATED_ASSET_REVISION = "7e378f3cdfdc46263de5c608494d9447b25703fd"


def asset_directory():
    """Resolve the pinned compound assets, with an explicit offline override."""
    local = os.environ.get("EXTRINSIC_DEXTERITY_DYNAMIC_OBJECTS_DIR")
    if local:
        return Path(local).expanduser()
    return Path(snapshot_download(ASSET_REPO, repo_type="dataset", revision=ASSET_REVISION,
                                  allow_patterns=["objects_dynamic/*"])) / "objects_dynamic"

OBJECT_NAMES = ("cube", "tablets", "tennis", "scissors", "lighter", "stapler")
ARTICULATED_OBJECT_NAMES = ("scissors", "lighter", "stapler")


def asset_path(name):
    if name in ("lighter", "stapler"):
        if os.environ.get('EXTRINSIC_DEXTERITY_DYNAMIC_OBJECTS_DIR'):
            return asset_directory() / name / "000" / "object.usd"
        relative = f'objects_new/articulated-object/{name}/000'
        return Path(snapshot_download(ASSET_REPO, repo_type='dataset',
            revision=ARTICULATED_ASSET_REVISION, allow_patterns=[relative+'/*'])) / relative / 'object.usd'
    filename = "tennis_single.usda" if name == "tennis" else f"{name}.usda"
    return asset_directory() / filename


@dataclass
class ObjectGeometry:
    """Body-local envelopes and rest transforms, with SI masses and coordinates."""

    name: str
    paths: list[str]
    vertices: list[np.ndarray]
    positions: list[tuple[float, float, float]]
    rotations: list[tuple[float, float, float, float]]
    masses: list[float]
    sphere_radii: list[float | None]
    cavity_profile: np.ndarray | None
    placement_rotation: tuple[float, float, float, float]
    placement_height: float
    grasp_height: float
    grasp_xy_offset: tuple[float, float]

    @classmethod
    def load(cls, name):
        if name not in OBJECT_NAMES:
            raise ValueError(f"Unknown dynamic object {name!r}")
        stage = Usd.Stage.Open(str(asset_path(name)))
        cache = UsdGeom.XformCache()
        paths, vertices, positions, rotations, masses, sphere_radii = [], [], [], [], [], []
        for body in stage.Traverse():
            if not body.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            transform = cache.GetLocalToWorldTransform(body)
            surfaces = []
            sphere_radius = None
            for prim in Usd.PrimRange(body):
                collision = prim.HasAPI(UsdPhysics.CollisionAPI)
                visible = prim.IsA(UsdGeom.Imageable) and UsdGeom.Imageable(prim).ComputeVisibility() != "invisible"
                if not (collision or visible):
                    continue
                if prim.IsA(UsdGeom.Mesh):
                    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                elif prim.IsA(UsdGeom.Sphere):
                    radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
                    if collision:
                        sphere_radius = radius
                    points = np.array(list(product((-radius, radius), repeat=3)))
                elif prim.IsA(UsdGeom.Cube):
                    half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
                    points = np.array(list(product((-half, half), repeat=3)))
                else:
                    continue
                matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * transform.GetInverse())
                surfaces.append(points @ matrix[:3, :3] + matrix[3, :3])
            points = np.unique(np.concatenate(surfaces), axis=0)
            vertices.append(points[ConvexHull(points).vertices])
            paths.append(str(body.GetPath()))
            positions.append(tuple(transform.ExtractTranslation()))
            quat = transform.ExtractRotationQuat()
            rotations.append((quat.GetReal(), *quat.GetImaginary()))
            masses.append(UsdPhysics.MassAPI(body).GetMassAttr().Get())
            sphere_radii.append(sphere_radius)
        orientation = Rotation.identity()
        if name in ("cube", "tennis"):
            orientation = Rotation.from_euler("y", 90, degrees=True)
        elif name == "scissors":
            orientation = Rotation.from_euler("zyz", [180, -90, 90], degrees=True)
        world = np.concatenate(
            [
                Rotation.from_quat([*q[1:], q[0]]).apply(v) + p
                for v, p, q, radius in zip(vertices, positions, rotations, sphere_radii)
                if radius is None
            ]
        )
        height = -orientation.apply(world)[:, 2].min() + 0.001
        # Pinch one blade across its flat faces, keeping its tip clear of the palm.
        grasp_height = height + {"cube": 0.02, "tablets": 0.0, "tennis": 0.02,
                                 "scissors": 0.06, "lighter": -0.015, "stapler": 0.005}[name]
        grasp_xy = (0.018, 0.001) if name == "scissors" else (0.0, 0.0)
        quat = orientation.as_quat()
        profile = None
        if name in ("cube", "tablets"):
            cavity = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/Object/Body/Cavity")).GetPointsAttr().Get())
            profile = np.array(
                [(z, np.linalg.norm(cavity[cavity[:, 2] == z, :2], axis=1).max()) for z in np.unique(cavity[:, 2])]
            )
        elif name == "tennis":
            shell = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/Object/Tube/Exterior")).GetPointsAttr().Get())
            radial = np.linalg.norm(shell[:, :2], axis=1)
            inside_radius = radial[radial > 1e-6].min()
            heights = shell[np.isclose(radial, inside_radius, atol=1e-8), 2]
            profile = np.array([[heights.min(), inside_radius], [heights.max(), inside_radius]])
        return cls(
            name,
            paths,
            vertices,
            positions,
            rotations,
            masses,
            sphere_radii,
            profile,
            (quat[3], *quat[:3]),
            height,
            grasp_height,
            grasp_xy,
        )


@sim_utils.clone
def spawn_dynamic_object(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the assembly, request CCD and register every body's contacts."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    if any(child.IsA(UsdPhysics.Joint) for child in Usd.PrimRange(prim)):
        if not any(child.HasAPI(UsdPhysics.ArticulationRootAPI) for child in Usd.PrimRange(prim)):
            UsdPhysics.ArticulationRootAPI.Apply(prim)
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            properties = PhysxSchema.PhysxRigidBodyAPI.Apply(child)
            properties.CreateEnableCCDAttr(True)
            PhysxSchema.PhysxContactReportAPI.Apply(child).CreateThresholdAttr(0.0)
        if child.HasAPI(UsdPhysics.CollisionAPI):
            if child.IsA(UsdGeom.Mesh):
                PhysxSchema.PhysxConvexHullCollisionAPI.Apply(child).CreateMinThicknessAttr(0.0)
    # A closed outer contact surface prevents fingers catching inside the thin shell.
    # Exclude free contents from this extra collider; keep the original cavity walls.
    if Path(cfg.usd_path).name == "tennis_single.usda":
        tube = prim.GetChild("Tube")
        proxy = UsdGeom.Cylinder.Define(prim.GetStage(), str(tube.GetPath()) + "/ExteriorContact")
        proxy.CreateRadiusAttr(.0365)
        proxy.CreateHeightAttr(.159)
        proxy.CreateAxisAttr("Z")
        proxy.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(proxy.GetPrim())
        properties = PhysxSchema.PhysxCollisionAPI.Apply(proxy.GetPrim())
        properties.CreateContactOffsetAttr(.001)
        properties.CreateRestOffsetAttr(0.)
        pairs = UsdPhysics.FilteredPairsAPI.Apply(proxy.GetPrim()).CreateFilteredPairsRel()
        for body in Usd.PrimRange(prim):
            if body != tube and body.HasAPI(UsdPhysics.RigidBodyAPI):
                pairs.AddTarget(body.GetPath())
    return prim
