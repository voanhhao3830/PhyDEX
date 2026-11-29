"""USD integration tests for geometry-scaled COM limits (no simulation needed)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pxr.Usd')
from pxr import Usd, UsdGeom, UsdPhysics

PATH = Path(__file__).resolve().parents[3] / 'ExtrinsicDexterity/ExtrinsicDexterity/envs/com_geometry.py'
spec = importlib.util.spec_from_file_location('com_geometry', PATH)
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


def actor():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/Object')
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    return stage, root


def test_collision_bounds_ignore_world_pose_include_scales_and_child_transforms():
    stage, root = actor()
    root.AddTranslateOp().Set((4., 5., 6.))
    root.AddRotateXYZOp().Set((20., 30., 80.))
    root.AddScaleOp().Set((2., 3., 4.))
    shape = UsdGeom.Cube.Define(stage, '/Object/Collision')
    shape.GetSizeAttr().Set(.1)
    shape.AddTranslateOp().Set((.01, 0., 0.))
    shape.AddScaleOp().Set((1., .5, 2.))
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    # A large visual-only mesh and a different rigid body must not inflate the bounds.
    UsdGeom.Cube.Define(stage, '/Object/Visual').GetSizeAttr().Set(100.)
    other = UsdGeom.Cube.Define(stage, '/Object/OtherBody')
    UsdPhysics.RigidBodyAPI.Apply(other.GetPrim())
    UsdPhysics.CollisionAPI.Apply(other.GetPrim())
    np.testing.assert_allclose(geometry.collision_bounds_m(root.GetPrim()),
                               [[-.08, -.075, -.4], [.12, .075, .4]], atol=1e-7)


def test_root_collider_and_stage_units():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, .01)
    root = UsdGeom.Cube.Define(stage, '/Object')
    root.GetSizeAttr().Set(10.)
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.CollisionAPI.Apply(root.GetPrim())
    np.testing.assert_allclose(geometry.collision_bounds_m(root.GetPrim()), [[-.05]*3, [.05]*3])


def test_disabled_or_missing_colliders_are_rejected():
    stage, root = actor()
    shape = UsdGeom.Cube.Define(stage, '/Object/Collision')
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).GetCollisionEnabledAttr().Set(False)
    with pytest.raises(ValueError, match='No enabled collision geometry'):
        geometry.collision_bounds_m(root.GetPrim())


def test_mirrored_actor_is_rejected():
    stage, root = actor()
    root.AddScaleOp().Set((-1., 1., 1.))
    with pytest.raises(ValueError, match='mirrored'):
        geometry.collision_bounds_m(root.GetPrim())
