"""Collision bounds in the rigid actor's local, metre-valued coordinate frame."""


def collision_bounds_m(prim):
    """Bound enabled colliders, including descendant transforms and actor scale.

    This is a bounding-box guard, not a reconstruction of internal density or a
    guarantee that a point lies inside a concave collision mesh.
    """
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = prim.GetStage()
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f'COM geometry requires a rigid actor: {prim.GetPath()}')
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))[:3, :3]
    scale = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('COM geometry requires positive finite actor scale')
    rotation = matrix / scale[:, None]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0:
        raise ValueError('COM geometry does not support sheared or mirrored actors')
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide'],
                             useExtentsHint=False, ignoreVisibility=True)
    bounds = []
    descendants = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
    for child in descendants:
        if child != prim and child.HasAPI(UsdPhysics.RigidBodyAPI):
            descendants.PruneChildren()
            continue
        if child.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get():
            box = (cache.ComputeUntransformedBound(prim) if child == prim else
                   cache.ComputeRelativeBound(child, prim)).ComputeAlignedRange()
            bounds.append((np.asarray(box.GetMin()), np.asarray(box.GetMax())))
            descendants.PruneChildren()
    if not bounds:
        raise ValueError(f'No enabled collision geometry for COM: {prim.GetPath()}')
    bounds = np.asarray(bounds)
    result = np.array([bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)])
    result *= scale * UsdGeom.GetStageMetersPerUnit(stage)
    if not np.isfinite(result).all() or np.any(result[1] <= result[0]):
        raise ValueError(f'Invalid collision bounds for COM: {prim.GetPath()}')
    return result.tolist()
