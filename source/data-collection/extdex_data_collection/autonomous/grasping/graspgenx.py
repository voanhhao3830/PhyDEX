"""GraspGenX Robotiq 2F-85 adapter, isolated from Isaac Sim dependencies."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from extdex_data_collection.autonomous.grasping.perception import Grasp


def convert_grasps(poses, scores, target, description, limit=20):
    """Map model +Z approach/+X closing base poses to the common tip frame.

    The official 2F-85 fingertip transform is read from its description (0.136 m),
    then grasp_wrist_pose uses the simulation's calibrated wrist-to-tip offset.
    GraspGenX predicts fixed-open-gripper poses, not variable jaw widths. Width
    below is an estimate from observed points inside the finger sweep volume.
    """
    poses, scores = np.asarray(poses), np.asarray(scores)
    if scores.ndim != 1 or poses.shape != (len(scores), 4, 4):
        raise ValueError("Expected poses (N,4,4) and scores (N,)")
    if limit <= 0:
        return []
    tip = np.asarray(description["fingertip"], dtype=float)
    sweep = description["sweep_volume"]
    extent, offset = np.asarray(sweep["extents"]), np.asarray(sweep["offset"])
    results = []
    for i in np.argsort(-scores, kind="stable"):
        pose, score = poses[i], float(scores[i])
        if not np.isfinite(pose).all() or not np.isfinite(score):
            continue
        rotation, base = pose[:3, :3], pose[:3, 3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3) or not np.isclose(
                np.linalg.det(rotation), 1, atol=1e-3):
            continue
        local = (target - base) @ rotation
        region = (np.abs(local[:, 1:] - offset[1:]) <= extent[1:]/2 + .004).all(axis=1)
        if not region.any():
            continue
        width = 2 * np.abs(local[region, 0]).max() + .004
        if not 0 < width <= min(.085, extent[0]):
            continue
        results.append(Grasp(base + rotation @ tip, rotation[:, [2, 0, 1]], float(width), 0., score))
        if len(results) >= limit:
            break
    return results


class GraspGenXDetector:
    """Isolated model inference; cached poses use local bounded-memory filtering."""
    def __init__(self, settings, device="cuda:0", seed=0, *, validate_model=True):
        self.settings, self.device, self.seed = settings, str(device), seed
        self.calls = 0
        self.last_prediction = None
        hand = Path(settings.assets_dir).expanduser() / "x_grippers/robotiq_2f_85"
        self.description = json.loads((hand / "config.json").read_text())
        if validate_model:
            self._run(["--check_runtime"])

    def _run(self, arguments):
        command = [str(Path(self.settings.python).expanduser()),
                   str(Path(__file__).with_name("graspgenx_worker.py")),
                   "--checkpoint_dir", str(Path(self.settings.checkpoint_dir).expanduser().resolve()),
                   "--assets_dir", str(Path(self.settings.assets_dir).expanduser().resolve()),
                   "--device", self.device, "--seed", str(self.seed + self.calls), *arguments]
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=self.settings.timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"GraspGenX timed out after {self.settings.timeout}s") from exc
        if result.returncode:
            raise RuntimeError(f"GraspGenX worker failed (exit {result.returncode}):\n"
                               f"{result.stdout[-2000:]}\n{result.stderr[-6000:]}")

    def _gripper_collision_samples(self):
        """Sample the same authored collision mesh without importing the model stack."""
        if not hasattr(self, '_collision_mesh'):
            import trimesh
            path = Path(self.settings.assets_dir).expanduser()/'x_grippers/robotiq_2f_85/coll_mesh.obj'
            self._collision_mesh = trimesh.load(path, force='mesh')
            if self._collision_mesh.is_empty:
                raise ValueError(f'Empty Robotiq collision mesh: {path}')
        mesh = self._collision_mesh
        rng = np.random.default_rng(self.seed + self.calls)
        triangles = np.asarray(mesh.triangles)[rng.choice(len(mesh.faces), 2000,
            p=mesh.area_faces/mesh.area_faces.sum())]
        u, v = rng.random((2, 2000)); u = np.sqrt(u)
        return ((1-u[:, None])*triangles[:, 0] + (u*(1-v))[:, None]*triangles[:, 1]
                + (u*v)[:, None]*triangles[:, 2])

    def predict(self, points, target_mask, limit=20, *, cached=None):
        """Input and output are in a Z-up world frame, in metres."""
        points = np.asarray(points, dtype=np.float32)
        mask = np.asarray(target_mask, dtype=bool)
        self.last_prediction = None
        if points.ndim != 2 or points.shape[1] != 3 or mask.shape != (len(points),):
            raise ValueError("Point cloud and target mask have incompatible shapes")
        finite = np.isfinite(points).all(axis=1)
        target = points[mask & finite]
        self.last_prediction = dict(target_point_count=np.asarray(len(target), dtype=np.int64),
                                    inference_ran=np.asarray(False))
        if len(target) < 32 or limit <= 0:
            print(f"GraspGenX skipped inference: {len(target)} target points (minimum 32), "
                  f"grasp limit={limit}; check target visibility and camera calibration", flush=True)
            return []
        # Gripper collision checks need only the nearby background. Voxelize it
        # rather than randomly dropping isolated obstacles from the depth cloud.
        background = points[~mask & finite]
        background = background[np.linalg.norm(background - target.mean(axis=0), axis=1) < .35]
        if len(background):
            _, ids = np.unique(np.floor(background / .004), axis=0, return_index=True)
            background = background[ids]
        if cached is not None:
            from .grasp_collision import collision_free_grasps
            poses, scores = map(np.asarray, cached)
            if scores.ndim != 1 or poses.shape != (len(scores), 4, 4):
                raise ValueError('Expected cached poses (N,4,4) and scores (N,)')
            bank_count = len(poses)
            keep = -poses[:, 2, 2] >= np.cos(np.deg2rad(self.settings.max_tilt_degrees)) - 1e-6
            poses, scores = poses[keep], scores[keep]
            approach_count = len(poses)
            if self.settings.collision_distance > 0 and len(poses) and len(background):
                keep = collision_free_grasps(background, poses, self._gripper_collision_samples(),
                                            self.settings.collision_distance)
                poses, scores = poses[keep], scores[keep]
            self.last_prediction = dict(target_point_count=np.asarray(len(target), dtype=np.int64),
                inference_ran=np.asarray(False), bank_used=np.asarray(True), target_points=target,
                poses=poses, scores=scores, branches=np.full(len(scores), 2, dtype=np.int8),
                collision_filter_seed=np.asarray(self.seed + self.calls))
            self.calls += 1
            grasps = convert_grasps(poses, scores, target, self.description, limit=limit)
            self.last_prediction.update(
                bank_candidate_count=np.asarray(bank_count, dtype=np.int64),
                after_approach_filter_count=np.asarray(approach_count, dtype=np.int64),
                after_collision_filter_count=np.asarray(len(poses), dtype=np.int64),
                usable_grasp_count=np.asarray(len(grasps), dtype=np.int64))
            print(f'GraspGenX cached: {len(target)} target points, {len(grasps)} usable grasps', flush=True)
            if not grasps:
                print(f'Grasp rejection counts: bank={bank_count}, approach={approach_count}, '
                      f'collision={len(poses)}, usable={len(grasps)}', flush=True)
            return grasps
        with tempfile.TemporaryDirectory(prefix="extdex-graspgenx-") as directory:
            source, output = Path(directory)/"input.npz", Path(directory)/"output.npz"
            extra = {} if cached is None else dict(cached_poses=cached[0], cached_scores=cached[1])
            np.savez(source, target=target, background=background, **extra)
            self._run(["--input", str(source), "--output", str(output),
                       "--planner", self.settings.planner, "--num_grasps", str(self.settings.num_grasps),
                       "--threshold", str(self.settings.threshold), "--max_points", str(self.settings.max_points),
                       "--max_tilt_degrees", str(self.settings.max_tilt_degrees),
                       "--collision_distance", str(self.settings.collision_distance)])
            self.calls += 1
            with np.load(output, allow_pickle=False) as data:
                poses, scores = data["poses"], data["scores"]
                self.last_prediction = dict(target_point_count=np.asarray(len(target), dtype=np.int64),
                                            inference_ran=np.asarray(cached is None),
                                            bank_used=np.asarray(cached is not None),
                                            target_points=target, poses=poses, scores=scores,
                                            branches=data["branches"])
                grasps = convert_grasps(poses, scores, target, self.description, limit=limit)
        print(f"GraspGenX robotiq_2f_85: {len(target)} target points, {len(grasps)} usable grasps", flush=True)
        return grasps
