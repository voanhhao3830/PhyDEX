"""Nearest-scene-point filtering without a dense GPU distance matrix."""
import numpy as np
from scipy.spatial import cKDTree


def collision_free_grasps(scene_points, poses, gripper_points, threshold):
    """Apply the sampled-surface clearance predicate with a bounded-memory KD tree."""
    poses = np.asarray(poses)
    result = np.ones(len(poses), dtype=bool)
    if not len(scene_points):
        return result
    tree = cKDTree(scene_points)
    for index, pose in enumerate(poses):
        points = np.asarray(gripper_points) @ pose[:3, :3].T + pose[:3, 3]
        distances, _ = tree.query(points, distance_upper_bound=threshold, workers=1)
        result[index] = not np.any(distances < threshold)
    return result
