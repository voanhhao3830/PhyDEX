"""Deterministic, geometry-checked tabletop layouts; independent of the simulator."""
import numpy as np
from scipy.spatial.transform import Rotation


def corners(bounds):
    b = np.asarray(bounds, dtype=float)
    return np.array([[x, y, z] for x in b[:, 0] for y in b[:, 1] for z in b[:, 2]])


def yaw_matrix(yaw):
    return Rotation.from_euler('z', yaw).as_matrix()


def footprint(bounds, position, yaw):
    points = corners(bounds) @ yaw_matrix(yaw).T + position
    return np.array([points[:, :2].min(0), points[:, :2].max(0)])


def clearance(first, second):
    """Conservative edge distance between world XY bounding rectangles."""
    a, b = np.asarray(first), np.asarray(second)
    return float(np.linalg.norm(np.maximum(0, np.maximum(a[0]-b[1], b[0]-a[1]))))


def supported(bounds, position, yaw, surface_center, surface_size, surface_quat, margin=.02):
    rotation = Rotation.from_quat(np.asarray(surface_quat)[[1, 2, 3, 0]]).as_matrix()
    local = (corners(bounds) @ yaw_matrix(yaw).T + position - surface_center) @ rotation
    return bool((np.abs(local[:, :2]) <= np.asarray(surface_size)[:2]/2-margin+1e-10).all())


def protected_regions(source_position, source_size, robot_position, source_jitter=.1):
    # All yaw angles plus the whole randomized source XY region, not just its nominal pose.
    radius = np.linalg.norm(source_size)/2 + source_jitter
    source = np.asarray(source_position)[:2]
    robot = np.asarray(robot_position)[:2]
    return [np.array([source-radius, source+radius]), np.array([robot-.25, robot+.25])]


def sample_source_anchor(vertices, nominal_position, quaternion, surface_center,
                         surface_size, surface_quat, robot_position, seed):
    """Move the pickup anchor within +/-15 cm of the calibrated pickup workspace."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 6183]))
    points = Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]]).apply(vertices)
    bounds = [points.min(0), points.max(0)]
    nominal = np.asarray(nominal_position, dtype=float)
    for _ in range(8192):
        position = nominal.copy()
        position[:2] += rng.uniform(-.15, .15, 2)
        relative = position[:2]-np.asarray(robot_position)[:2]
        if not (.30 <= relative[0] <= .75 and .35 <= np.linalg.norm(relative) <= .80):
            continue
        if supported(bounds, position, 0., surface_center, surface_size, surface_quat):
            return dict(anchor=position.tolist(), original_anchor=nominal.tolist(),
                        anchor_range_m=.15, seed=seed, scope='scene_batch',
                        distribution='uniform_XY_conditioned_on_counter_support_and_pickup_workspace')
    raise ValueError('No supported source anchor within the calibrated pickup workspace')


def sample_target_pose(bounds, nominal_position, surface_center, surface_size, surface_quat,
                       robot_position, protected, span, yaw_range_deg, random_anchor, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4913]))
    surface_rotation = Rotation.from_quat(np.asarray(surface_quat)[[1, 2, 3, 0]]).as_matrix()
    nominal = np.asarray(nominal_position, dtype=float)
    robot = np.asarray(robot_position)
    for _ in range(8192):
        anchor = nominal.copy()
        if random_anchor:
            local = np.array([*rng.uniform(-np.asarray(surface_size)[:2]/2,
                                          np.asarray(surface_size)[:2]/2), 0.])
            anchor[:2] = (np.asarray(surface_center) + surface_rotation @ local)[:2]
        offset = np.array([*rng.uniform(-span, span, 2), 0.])
        position = anchor + offset
        yaw = float(rng.uniform(-yaw_range_deg, yaw_range_deg)*np.pi/180)
        if random_anchor:
            relative = position[:2]-robot[:2]
            # Stay in the forward throwing workcell rather than sampling behind the arm.
            if not (.75 <= relative[0] <= 1.60 and np.linalg.norm(relative) <= 1.65):
                continue
        if not supported(bounds, position, yaw, surface_center, surface_size, surface_quat):
            continue
        box = footprint(bounds, position, yaw)
        if any(clearance(box, obstacle) < .10 for obstacle in protected):
            continue
        return dict(position=position.tolist(), anchor=anchor.tolist(), offset=offset.tolist(),
                    yaw_rad=yaw, yaw_deg=float(np.rad2deg(yaw)))
    raise ValueError('No supported target pose with pickup/robot clearance in 8192 proposals')


def sample_distractors(assets, surface_center, surface_size, surface_quat, surface_z,
                       protected, count_range, gap, seed):
    if len(assets) < count_range[1]:
        raise ValueError('Distractor pool must contain at least the maximum requested count')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7319]))
    count = int(rng.integers(count_range[0], count_range[1]+1))
    rotation = Rotation.from_quat(np.asarray(surface_quat)[[1, 2, 3, 0]]).as_matrix()
    # Resample whole layouts: a greedy first placement must not prevent fitting the rest.
    for _ in range(64):
        placements, occupied, used = [], list(protected), set()
        for _ in range(4096):
            asset = assets[int(rng.integers(len(assets)))]
            if asset['asset_id'] in used:
                continue
            bounds = np.asarray(asset['bounds'])
            yaw = float(rng.uniform(-np.pi, np.pi))
            local = np.array([*rng.uniform(-np.asarray(surface_size)[:2]/2,
                                          np.asarray(surface_size)[:2]/2), 0.])
            position = np.asarray(surface_center) + rotation @ local
            position[2] = surface_z - bounds[0, 2] + .001
            if not supported(bounds, position, yaw, surface_center, surface_size, surface_quat):
                continue
            box = footprint(bounds, position, yaw)
            if any(clearance(box, other) < gap for other in occupied):
                continue
            placements.append(dict(asset, position=position.tolist(), yaw_rad=yaw,
                quaternion=[float(np.cos(yaw/2)), 0., 0., float(np.sin(yaw/2))],
                footprint=box.tolist()))
            occupied.append(box); used.add(asset['asset_id'])
            if len(placements) == count:
                return placements
    raise ValueError(f'Cannot place {count} distractors with {gap:.3f} m edge clearance; no clearance relaxation')


class PickupLayoutError(ValueError):
    """A sampled source/clutter group cannot fit without relaxing its clearances."""


def sample_pickup_group(assets, source_vertices, source_quaternion, surface_center,
                        surface_size, surface_quat, surface_z, robot_position,
                        protected, count_range, gap, seed, *, workspace=None, source_workspace=None,
                        source_table_margin_m=.02, source_yaw_range_deg=180.):
    """Resample infeasible clutter groups within the requested count range."""
    for attempt in range(8):
        layout_seed = seed + attempt * 104729
        try:
            pickup, clutter, layout = _sample_pickup_group(assets, source_vertices,
                source_quaternion, surface_center, surface_size, surface_quat, surface_z,
                robot_position, protected, count_range, gap, layout_seed,
                **({'workspace': workspace} if workspace is not None else {}),
                **({'source_workspace': source_workspace} if source_workspace is not None else {}),
                **({'source_table_margin_m': source_table_margin_m} if source_table_margin_m != .02 else {}),
                **({'source_yaw_range_deg': source_yaw_range_deg} if source_yaw_range_deg != 180. else {}))
            layout.update(layout_seed=layout_seed, layout_sampling_attempts=attempt+1)
            return pickup, clutter, layout
        except PickupLayoutError:
            if attempt == 7:
                raise


def _sample_pickup_group(assets, source_vertices, source_quaternion, surface_center,
                        surface_size, surface_quat, surface_z, robot_position,
                        protected, count_range, gap, seed, *, workspace=None, source_workspace=None,
                        source_table_margin_m=.02, source_yaw_range_deg=180.):
    """Jointly place the source and clutter with an optional closer source region.

    Randomizing insertion order avoids reserving the central/first position for
    the source. Shape-dependent rejection is intentional; no identity has an
    assigned anchor. Whole layouts are retried without reducing count or gap.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 28461]))
    policy = workspace or dict(forward_range_m=[.25, .75], lateral_range_m=[-.65, .65], maximum_xy_radius_m=.80)
    forward, lateral = policy['forward_range_m'], policy['lateral_range_m']
    count = int(rng.integers(count_range[0], count_range[1]+1))
    if len(assets) < count:
        raise ValueError('Insufficient distractor assets')
    selected = [dict(assets[i]) for i in rng.choice(len(assets), count, replace=False)]
    resting = Rotation.from_quat(np.asarray(source_quaternion)[[1, 2, 3, 0]])
    vertices = resting.apply(source_vertices)
    source = dict(asset_id='__pickup__', bounds=[vertices.min(0).tolist(), vertices.max(0).tolist()])
    identities = [source, *selected]
    robot = np.asarray(robot_position)
    surface_rotation = Rotation.from_quat(np.asarray(surface_quat)[[1, 2, 3, 0]]).as_matrix()
    for _ in range(256):
        placements, occupied = {}, list(protected)
        order = rng.permutation(len(identities))
        for index in order:
            item = identities[index]
            bounds = np.asarray(item['bounds'])
            # Optional closer source region; clutter retains the shared workspace.
            item_policy = source_workspace if index == 0 and source_workspace is not None else policy
            item_forward, item_lateral = item_policy['forward_range_m'], item_policy['lateral_range_m']
            xy = robot[:2] + rng.uniform([item_forward[0], item_lateral[0]], [item_forward[1], item_lateral[1]], (1024, 2))
            yaw_span = np.deg2rad(source_yaw_range_deg) if index == 0 else np.pi
            yaws = rng.uniform(-yaw_span, yaw_span, 1024)
            rotations = Rotation.from_euler('z', yaws).as_matrix()
            hulls = np.einsum('bij,vj->bvi', rotations, corners(bounds))
            positions = np.column_stack((xy, np.full(1024, surface_z-bounds[0, 2]+.001)))
            points = hulls + positions[:, None]
            local = (points-np.asarray(surface_center)) @ surface_rotation
            margin = source_table_margin_m if index == 0 else .02
            fits = (np.abs(local[:, :, :2]) <= np.asarray(surface_size)[:2]/2-margin).all((1, 2))
            fits &= np.linalg.norm(xy-robot[:2], axis=1) <= item_policy['maximum_xy_radius_m']
            boxes = np.stack((points[:, :, :2].min(1), points[:, :, :2].max(1)), axis=1)
            for other in occupied:
                other = np.asarray(other)
                distances = np.linalg.norm(np.maximum(0, np.maximum(boxes[:, 0]-other[1], other[0]-boxes[:, 1])), axis=1)
                # Equal slack for every identity avoids nearly tangent packed layouts.
                fits &= distances >= gap+.01
            if not fits.any():
                break
            choice = np.flatnonzero(fits)[0]
            yaw = float(yaws[choice])
            quat = Rotation.from_euler('z', yaw)
            if index == 0:
                quat = quat*resting
            placements[int(index)] = dict(item, position=positions[choice].tolist(), yaw_rad=yaw,
                quaternion=quat.as_quat()[[3, 0, 1, 2]].tolist(), footprint=boxes[choice].tolist())
            occupied.append(boxes[choice])
        if len(placements) == len(identities):
            return placements[0], [placements[i] for i in range(1, count+1)], dict(
                version=('source_nearer_pickup_v1' if source_workspace is not None else
                         'shared_front_pickup_v3' if workspace is not None else 'shared_front_pickup_v2'), placement_order=order.tolist(),
                initial_layout_gap_m=gap+.01, reset_minimum_gap_m=gap,
                source_table_margin_m=source_table_margin_m,
                source_insertion_index=int(np.flatnonzero(order == 0)[0]),
                robot_position=robot.tolist(), forward_range_m=list(forward),
                lateral_range_m=list(lateral), maximum_xy_radius_m=policy['maximum_xy_radius_m'],
                distribution=('uniform source-specific and clutter XY/yaw proposals; random identity order; conditioned on support and edge clearance'
                    if source_workspace is not None else 'identical uniform front-workspace XY/yaw proposals; random identity order; conditioned on support and edge clearance'),
                **({'source_workspace': source_workspace} if source_workspace is not None else {}))
    raise PickupLayoutError(f'Cannot jointly fit source and {count} distractors in front pickup workspace with {gap} m gaps')
