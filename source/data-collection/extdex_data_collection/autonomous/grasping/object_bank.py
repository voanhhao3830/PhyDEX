"""Object-local GraspGenX poses, generated before pickup and filtered after spawn."""
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np

SCHEMA = 'robotiq_2f85_object_local_base_poses_v1'


def digest(value):
    """Stable content key for grasp-cache identity."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=256)
def usd_identity(path, mtime):
    from pxr import Usd
    stage = Usd.Stage.Open(path)
    if stage is None:
        raise ValueError(f'Cannot open asset {path}')
    # Include referenced USD layers, not only the tiny wrapper file.
    layers = []
    for layer in stage.GetUsedLayers():
        if layer.realPath:
            local = Path(layer.realPath)
            content = local.read_bytes() if local.is_file() else layer.ExportToString().encode()
            layers.append(hashlib.sha256(content).hexdigest())
    return sorted(layers)


def asset_identity(spawn):
    path = getattr(spawn, 'usd_path', None)
    identity = dict(kind=type(spawn).__name__, scale=list(getattr(spawn, 'scale', None) or (1., 1., 1.)))
    if path:
        if '://' in str(path):
            identity['layers'] = usd_identity(str(path), 0)
        else:
            p = Path(path)
            identity['layers'] = usd_identity(str(p.resolve()), p.stat().st_mtime_ns)
    else:
        identity['geometry'] = {k: getattr(spawn, k) for k in ('size', 'radius', 'height') if hasattr(spawn, k)}
    return identity


def bank_key(spawn, detector, *, body_path=None):
    settings = detector.settings
    # Asset contents and model/config timestamps invalidate caches on upgrades.
    root = Path(settings.checkpoint_dir).expanduser()
    checkpoint = [(str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
                  for p in sorted(root.rglob('*')) if p.is_file()]
    hand = Path(settings.assets_dir).expanduser()/'x_grippers/robotiq_2f_85'
    gripper_files = [(str(p.relative_to(hand)), hashlib.sha256(p.read_bytes()).hexdigest())
                     for p in sorted(hand.rglob('*')) if p.is_file()]
    identity = asset_identity(spawn)
    if body_path is not None:
        identity['grasp_body_path'] = body_path
    return digest(dict(schema=SCHEMA, asset=identity, description=detector.description,
                       checkpoint=checkpoint, gripper_files=gripper_files,
                       planner=settings.planner, threshold=settings.threshold))


def distinct_indices(poses, scores, count=64, distance=.01, angle_deg=20.):
    """Reject near-duplicates including the equivalent parallel-jaw finger swap."""
    selected = []
    flip = np.diag([-1., -1., 1.])  # model convention: +Z approach
    for i in np.argsort(-scores, kind='stable'):
        if not np.isfinite(poses[i]).all() or not np.isfinite(scores[i]):
            continue
        duplicate = False
        for j in selected:
            relative = poses[j, :3, :3].T @ poses[i, :3, :3]
            cosine = max((np.trace(relative)-1)/2, (np.trace(relative @ flip)-1)/2)
            if np.linalg.norm(poses[i, :3, 3]-poses[j, :3, 3]) <= distance and cosine >= np.cos(np.deg2rad(angle_deg)):
                duplicate = True
                break
        if not duplicate:
            selected.append(int(i))
            if len(selected) == count:
                break
    return selected


def transform_poses(poses, rotation, position):
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, position
    return transform[None] @ poses


def surface_points(spawn, count=8192, seed=0, *, body_path=None):
    """Sample authored USD mesh surfaces in the spawned rigid object's local frame.

    Uses USD-authored units, as Isaac's asset spawner does, plus spawn.scale.
    For assemblies, body_path selects the grasped link and its actor-local frame.
    This excludes movable contents/lids from the cached grasp target.
    """
    from pxr import Usd, UsdGeom, Gf
    stage = Usd.Stage.Open(spawn.usd_path)
    root = stage.GetPrimAtPath(body_path) if body_path else stage.GetDefaultPrim()
    if not root:
        raise ValueError('Grasp-bank assets require a USD default prim')
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    triangles = []
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            counts = mesh.GetFaceVertexCountsAttr().Get()
        elif prim.IsA(UsdGeom.Cube):
            import trimesh
            cube = trimesh.creation.box(extents=[UsdGeom.Cube(prim).GetSizeAttr().Get()]*3)
            points, indices = np.asarray(cube.vertices), np.asarray(cube.faces).reshape(-1)
            counts = [3]*len(cube.faces)
        elif prim.IsA(UsdGeom.Sphere):
            import trimesh
            sphere = trimesh.creation.icosphere(subdivisions=2, radius=UsdGeom.Sphere(prim).GetRadiusAttr().Get())
            points, indices = np.asarray(sphere.vertices), np.asarray(sphere.faces).reshape(-1)
            counts = [3]*len(sphere.faces)
        else:
            continue
        matrix = cache.GetLocalToWorldTransform(prim) * inverse
        points = np.array([matrix.Transform(Gf.Vec3d(*p)) for p in points])
        points *= np.asarray(getattr(spawn, 'scale', None) or (1., 1., 1.))
        cursor = 0
        for size in counts:
            face = indices[cursor:cursor+size]
            triangles.extend(points[[face[0], face[j], face[j+1]]] for j in range(1, size-1))
            cursor += size
    if not triangles:
        raise ValueError('Grasp-bank build requires mesh geometry in the source USD')
    triangles = np.asarray(triangles)
    area = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)
    if not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError('Source mesh has no finite surface area')
    rng = np.random.default_rng(seed)
    t = triangles[rng.choice(len(triangles), count, p=area/area.sum())]
    u, v = rng.random((2, count))
    u = np.sqrt(u)
    return ((1-u[:, None])*t[:, 0] + (u*(1-v))[:, None]*t[:, 1] + (u*v)[:, None]*t[:, 2]).astype(np.float32)


def compound_grasp_body(env):
    """Match the cached frame to Isaac's root actor, including articulation order."""
    geometry = getattr(env.cfg, 'object_geometry', None)
    if geometry is None:
        return None
    if env.cfg.payload_articulation:
        name = env.scene['manipulated_object'].body_names[0]
        return next(path for path in geometry.paths if path.rsplit('/', 1)[-1] == name)
    return geometry.paths[0]


def prepare_bank(env, config, detector, *, build_missing=False):
    """Called before collection/reset. Never learns grasps from an episode's camera."""
    if config.grasp_bank_mode == 'off':
        return
    spawn = env.cfg.scene.manipulated_object.spawn
    body_path = compound_grasp_body(env)
    key = bank_key(spawn, detector, body_path=body_path)
    path = Path(config.grasp_bank_dir) / (key+'.npz')
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data['schema']) != SCHEMA or str(data['key']) != key:
                raise ValueError('Incompatible grasp bank')
            poses, scores = data['poses'], data['scores']
            if (scores.ndim != 1 or not 1 <= len(scores) <= 64 or poses.shape != (len(scores), 4, 4)
                    or not np.isfinite(poses).all() or not np.isfinite(scores).all()
                    or not np.allclose(poses[:, 3], [0., 0., 0., 1.])
                    or not np.allclose(np.linalg.det(poses[:, :3, :3]), 1., atol=1e-3)
                    or not np.allclose(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3],
                                       np.eye(3), atol=1e-3)):
                raise ValueError('Invalid cached grasp poses')
            detector.object_bank = {k: data[k].copy() for k in ('poses', 'scores')}
        if config.grasp_observation == 'geometry':
            detector.object_bank['surface_points'] = surface_points(spawn, seed=0, body_path=body_path)
            if body_path is not None:
                # Use current body poses for obstacle filtering after settling;
                # never pretend a lid/hinge is rigidly fixed to the grasped link.
                detector.object_bank['other_bodies'] = [
                    (i, surface_points(spawn, count=512, seed=0, body_path=path))
                    for i, path in enumerate(env.cfg.object_geometry.paths)
                    if path != body_path]
        return
    if config.grasp_bank_mode != 'build' and not build_missing:
        raise FileNotFoundError(f'Precompute the object grasp bank first: {path}')
    points = surface_points(spawn, seed=config.seed, body_path=body_path)
    original = detector.settings
    # Generate in an unobstructed object-local frame; apply world approach limits
    # and observed-background collision filtering only after actual spawning.
    detector.settings = replace(original, num_grasps=max(400, original.num_grasps),
                                max_tilt_degrees=180., collision_distance=0.)
    poses, scores = [], []
    try:
        for _ in range(4):
            detector.predict(points, np.ones(len(points), dtype=bool), limit=10000)
            raw = detector.last_prediction
            from .graspgenx import convert_grasps
            for pose, score in zip(raw['poses'], raw['scores']):
                if convert_grasps(pose[None], np.array([score]), points, detector.description, limit=1):
                    poses.append(pose)
                    scores.append(score)
            chosen = distinct_indices(np.asarray(poses), np.asarray(scores))
            if len(chosen) >= 64:
                break
    finally:
        detector.settings = original
    if not chosen:
        raise ValueError('No finite distinct object-local grasps generated')
    poses, scores = np.asarray(poses)[chosen], np.asarray(scores)[chosen]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as tmp:
        np.savez(tmp, schema=SCHEMA, key=key, poses=poses, scores=scores)
    # Builds often run as root in Docker; the host must be able to read/copy
    # this generated numeric cache for evaluation and later collection.
    Path(tmp.name).chmod(0o644)
    Path(tmp.name).replace(path)
    detector.object_bank = dict(poses=poses, scores=scores)
    print(f'Grasp bank built: {len(poses)}/64 distinct poses: {path}', flush=True)
    if config.grasp_observation == 'geometry':
        # Load surface/body metadata through the same path as an existing cache.
        # Building from authored geometry needs no camera or capture-mode change.
        prepare_bank(env, config, detector)


def cached_grasps(detector, points, mask, rotation, position):
    bank = detector.object_bank
    poses = transform_poses(bank['poses'], rotation, position)
    return detector.predict(points, mask, limit=64, cached=(poses, bank['scores']))


def geometry_grasp_cloud(local_points, world, root_position, rotation, position):
    """Supply cached-grasp filters with object mesh and nearby collision-box surfaces.

    collision_world() uses world axes translated by the robot root. Restrict
    obstacle samples to the same 35 cm neighborhood used by depth filtering.
    """
    from scipy.spatial.transform import Rotation
    target = np.asarray(local_points) @ np.asarray(rotation).T + np.asarray(position)
    center = np.asarray(position) - np.asarray(root_position)
    background = []
    radius, spacing = .35, .004
    for box in world.get('cuboid', {}).values():
        pose = np.asarray(box['pose'], dtype=float)
        half = np.asarray(box['dims'], dtype=float) / 2
        orientation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        local_center = (center - pose[:3]) @ orientation
        for axis in range(3):
            tangents = [i for i in range(3) if i != axis]
            lower = np.maximum(-half[tangents], local_center[tangents] - radius)
            upper = np.minimum(half[tangents], local_center[tangents] + radius)
            if (lower > upper).any():
                continue
            coordinates = [np.linspace(lo, hi, max(2, int(np.ceil((hi-lo)/spacing))+1))
                           for lo, hi in zip(lower, upper)]
            grid = np.stack(np.meshgrid(*coordinates, indexing='ij'), axis=-1).reshape(-1, 2)
            for sign in (-1, 1):
                fixed = sign * half[axis]
                if abs(fixed - local_center[axis]) > radius:
                    continue
                surface = np.empty((len(grid), 3))
                surface[:, tangents] = grid
                surface[:, axis] = fixed
                surface = surface[np.linalg.norm(surface - local_center, axis=-1) <= radius]
                background.append(surface @ orientation.T + pose[:3] + root_position)
    background = np.concatenate(background) if background else np.empty((0, 3))
    return (np.concatenate((target, background)).astype(np.float32),
            np.arange(len(target) + len(background)) < len(target))
