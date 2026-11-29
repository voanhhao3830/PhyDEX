"""Conservative static fit certificates for catalog container selection."""
from itertools import permutations
import numpy as np


def container_fit_options(size, target, margin=.001, *, mode='any_orientation_half_depth_v1'):
    """Find axis-aligned bounding-box orientations that fit, without resizing.

    A certificate establishes possible fit, not a promised landing orientation.
    Live success scoring checks the actual projected footprint and stable pose.
    """
    if mode not in ('any_orientation_half_depth_v1', 'flat_full_depth_v2'):
        raise ValueError(f'Unknown payload fit mode: {mode}')
    size = np.asarray(size, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('Payload size must contain three finite positive dimensions')
    if not np.isfinite(margin) or margin < 0:
        raise ValueError('Payload margin must be finite and nonnegative')
    if target['kind'] != 'container':
        return []
    options = []
    for dimensions in sorted(set(permutations(size))):
        # Require the broad face to fit: never rely on balancing a large object
        # upright in a smaller opening. The whole height must be below the rim.
        if mode == 'flat_full_depth_v2' and (
                dimensions[2] > min(size)+1e-9 or dimensions[2]+margin > target['depth']):
            continue
        half = np.asarray(dimensions)/2
        if half[2]+margin > target['depth'] or np.any(half[:2]+margin > target['half_size']):
            continue
        opening = target.get('opening')
        if opening:
            cells = 16
            axis = (np.arange(cells)+.5)*2/cells-1
            grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
            xy = grid*(half[:2]+margin)+np.asarray(target['center'][:2])
            origin, spacing = np.asarray(opening['origin']), np.asarray(opening['spacing'])
            distances = np.asarray(opening['distances'])*opening['distance_unit']
            indices = np.rint((xy-origin)/spacing).astype(int)
            if np.any(indices < 0) or np.any(indices >= np.array(distances.shape[::-1])):
                continue
            clearance = distances[indices[:, 1], indices[:, 0]]-np.linalg.norm(xy-(origin+indices*spacing), axis=-1)
            if np.any(clearance < np.linalg.norm((half[:2]+margin)/cells)):
                continue
        options.append(list(dimensions))
    return options
