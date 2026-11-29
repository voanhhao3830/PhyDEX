"""Seeded source poses with a collision hull supported by a horizontal counter."""
import numpy as np
from scipy.spatial.transform import Rotation


def sample_supported_pose(rng, nominal_pose, support_vertices, surface_center, surface_size,
                          surface_rotation, position_range_m, yaw_range_deg, pickup_constraints=None):
    """Uniform world XY/yaw proposals, conditioned on 2 mm counter clearance.

    Optional pickup constraints add front-workspace, 2 cm support and obstacle
    clearance checks without changing the legacy proposal stream.
    Poses use metres and wxyz quaternions. World-Z yaw preserves the authored
    resting orientation; height puts the lowest hull point 1 mm above the surface.
    """
    pose = np.asarray(nominal_pose, dtype=float)
    vertices = np.asarray(support_vertices, dtype=float)
    center, size = np.asarray(surface_center, dtype=float), np.asarray(surface_size, dtype=float)
    if (pose.shape != (7,) or vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or center.shape != (3,) or size.shape != (3,) or (size <= 0).any()
            or not all(np.isfinite(x).all() for x in (pose, vertices, center, size, surface_rotation))
            or not np.isfinite(position_range_m) or position_range_m < 0
            or not np.isfinite(yaw_range_deg) or not 0 <= yaw_range_deg <= 180):
        raise ValueError('Invalid source pose, collision hull, counter, or spawn ranges')
    surface = Rotation.from_quat(np.asarray(surface_rotation)[[1, 2, 3, 0]])
    if not np.allclose(surface.apply([0., 0., 1.]), [0., 0., 1.], atol=1e-6):
        raise ValueError('Spawn randomization requires a horizontal counter')
    resting = Rotation.from_quat(pose[[4, 5, 6, 3]])
    proposal_batches = 128 if pickup_constraints is not None else 16
    for _ in range(proposal_batches):
        xy = pose[:2]+rng.uniform(-position_range_m, position_range_m, (64, 2))
        yaw = rng.uniform(-yaw_range_deg, yaw_range_deg, 64)
        rotations = Rotation.from_euler('z', yaw, degrees=True)*resting
        hulls = np.einsum('bij,vj->bvi', rotations.as_matrix(), vertices)
        positions = np.column_stack((xy, center[2]+size[2]/2-hulls[:, :, 2].min(axis=1)+.001))
        local = (hulls+positions[:, None]-center) @ surface.as_matrix()
        fits = (np.abs(local[:, :, :2]) <= size[:2]/2-.002).all(axis=(1, 2))
        if pickup_constraints is not None:
            constraints = pickup_constraints
            relative = xy-np.asarray(constraints['robot_position'])[:2]
            lo, hi = constraints['forward_range_m']
            lateral_lo, lateral_hi = constraints['lateral_range_m']
            fits &= ((relative[:, 0] >= lo) & (relative[:, 0] <= hi)
                     & (relative[:, 1] >= lateral_lo) & (relative[:, 1] <= lateral_hi)
                     & (np.linalg.norm(relative, axis=1) <= constraints['maximum_xy_radius_m']))
            # Keep the same 2 cm support margin used for joint layout placement.
            fits &= (np.abs(local[:, :, :2]) <= size[:2]/2-.02).all(axis=(1, 2))
            world = hulls+positions[:, None]
            low, high = world[:, :, :2].min(1), world[:, :, :2].max(1)
            for obstacle in constraints['obstacles_xy']:
                obstacle = np.asarray(obstacle)
                distance = np.linalg.norm(np.maximum(0, np.maximum(low-obstacle[1], obstacle[0]-high)), axis=1)
                fits &= distance >= constraints['minimum_gap_m']
        if fits.any():
            index = np.flatnonzero(fits)[0]
            quaternion = rotations[index].as_quat()[[3, 0, 1, 2]]
            return np.r_[positions[index], quaternion], float(yaw[index])
    raise ValueError(f'No supported source spawn in {proposal_batches*64} XY/yaw proposals')
