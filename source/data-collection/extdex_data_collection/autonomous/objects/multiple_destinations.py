"""Front-facing container choices with a separately assigned instructed goal."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .scene_layout import clearance, corners, footprint, protected_regions, supported
from .targets import plain_target_name


def sample_equal_range_pair(catalog, pool, surface_center, surface_size,
                            surface_quat, surface_z, robot_position, protected, seed,
                            *, original_anchor, eligible_goals, goal_index,
                            lateral_limit=.20):
    """Two nearby goals on the original robot-to-destination horizontal radius.

    The pair straddles the original destination's Y coordinate. Forward X is
    solved from the original radius, so neither side increases throwing range.
    """
    robot = np.asarray(robot_position, dtype=float)[:2]
    anchor = np.asarray(original_anchor, dtype=float)[:2]
    radius = np.linalg.norm(anchor-robot)
    if goal_index not in (0, 1) or anchor[0] <= robot[0] or radius > 1.65:
        raise ValueError('Equal-range destinations require a forward anchor and left/right goal rank')
    pool = sorted(a for a in set(pool) if catalog[a]['kind']=='container' and catalog[a]['physics']=='rigid')
    goals = sorted(set(pool) & set(eligible_goals))
    if not goals:
        raise ValueError('No destination has a certified payload fit; larger container assets are required')
    names = {a: plain_target_name(a, catalog[a]['name']) for a in pool}
    pairs = [(goal, other) for goal in goals for other in pool if names[goal] != names[other]]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8919]))
    rng.shuffle(pairs)
    for goal, other in pairs:
        assets = (goal, other) if goal_index == 0 else (other, goal)
        left, right = [np.asarray(catalog[a]['bounds']) for a in assets]
        minimum = max(.075, (right[1, 1]-left[0, 1]+.10)/2)+1e-6
        if minimum > lateral_limit:
            continue
        offsets = np.r_[rng.uniform(minimum, min(minimum+.005, lateral_limit)),
                        np.linspace(minimum, lateral_limit, 24)]
        for offset in offsets:
            placements, occupied = [], list(protected)
            for index, asset in enumerate(assets):
                y = anchor[1]+(offset if index == 0 else -offset)
                remaining = radius**2-(y-robot[1])**2
                if remaining <= 0:
                    break
                x = robot[0]+np.sqrt(remaining)
                if not .85 <= x-robot[0] <= 1.60:
                    break
                position = [float(x), float(y), float(surface_z+.003)]
                bounds = catalog[asset]['bounds']
                if not supported(bounds, position, 0., surface_center, surface_size, surface_quat):
                    break
                box = footprint(bounds, position, 0.)
                if any(clearance(box, obstacle) < .10 for obstacle in occupied):
                    break
                placements.append(dict(asset_id=asset, name=names[asset], position=position,
                    quaternion=[1., 0., 0., 0.], bounds=bounds, footprint=box.tolist(),
                    lateral_rank=index, position_label=('left', 'right')[index]))
                occupied.append(box)
            if len(placements) == 2:
                return placements
    raise ValueError('Cannot fit two supported equal-range destinations within the lateral limit')


def sample_destinations(catalog, pool, count, surface_center, surface_size,
                        surface_quat, surface_z, robot_position, protected, seed,
                        *, original_anchor=None, anchor_radius=.35, forward_span=.15,
                        eligible_goals=None, goal_index=None, goal_first=False):
    """Sample distinct named categories into left/right or left/middle/right lanes.

    Robot axes are world aligned in catalog throwing tasks: +X is forward and
    +Y is left. Goal assignment occurs after layout, so it cannot affect poses.
    """
    groups = {}
    for asset in sorted(set(pool)):
        target = catalog[asset]
        if target['kind'] == 'container' and target['physics'] == 'rigid':
            groups.setdefault(plain_target_name(asset, target['name']), []).append(asset)
    if count not in (2, 3) or len(groups) < count:
        raise ValueError('Need two or three distinct container categories')
    goal_groups = None
    if eligible_goals is not None:
        if goal_index is None or not 0 <= goal_index < count:
            raise ValueError('Payload-filtered destinations require a valid goal rank')
        eligible_goals = set(eligible_goals)
        goal_groups = {name: [asset for asset in assets if asset in eligible_goals]
                       for name, assets in groups.items()}
        goal_groups = {name: assets for name, assets in goal_groups.items() if assets}
        if not goal_groups:
            raise ValueError('No destination has a certified payload fit; larger container assets are required')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8917]))
    labels = ['left', 'right']
    if count == 3:
        labels.insert(1, 'middle')
    robot = np.asarray(robot_position)
    half = np.asarray(surface_size)/2
    counter_corners = np.array([[x, y, 0.] for x in (-half[0], half[0]) for y in (-half[1], half[1])])
    rotation = Rotation.from_quat(np.asarray(surface_quat)[[1, 2, 3, 0]])
    world = rotation.apply(counter_corners) + surface_center
    lower = max(world[:, 1].min()+.02, robot[1]-.75)
    upper = min(world[:, 1].max()-.02, robot[1]+.75)
    forward_lower, forward_upper = robot[0]+.85, robot[0]+1.60
    if original_anchor is not None:
        original_anchor = np.asarray(original_anchor, dtype=float)[:2]
        lower = max(lower, original_anchor[1]-anchor_radius)
        upper = min(upper, original_anchor[1]+anchor_radius)
        forward_lower = max(forward_lower, original_anchor[0]-forward_span)
        forward_upper = min(forward_upper, original_anchor[0]+forward_span)
        if forward_lower >= forward_upper:
            raise ValueError('Original destination neighborhood is outside forward workspace')
    if upper-lower < .15*(count-1):
        raise ValueError('Counter has insufficient forward lateral space for distinct destination ranks')
    edges = np.linspace(lower, upper, count+1)
    lanes = [(edges[i], edges[i+1]) for i in reversed(range(count))]
    for _ in range(2048 if original_anchor is not None else 128):
        if goal_groups is None:
            names = rng.choice(sorted(groups), count, replace=False)
            assets = [groups[name][int(rng.integers(len(groups[name])))] for name in names]
        else:
            # Keep the requested rank; draw its identity only from compatible assets.
            goal_name = str(rng.choice(sorted(goal_groups)))
            names = list(rng.choice(sorted(set(groups)-{goal_name}), count-1, replace=False))
            names.insert(goal_index, goal_name)
            assets = []
            for index, name in enumerate(names):
                choices = goal_groups[name] if index == goal_index else groups[name]
                assets.append(choices[int(rng.integers(len(choices)))])
        placements, occupied = [], list(protected)
        # Reserve room for a size-constrained goal before placing alternatives.
        # Its requested lateral rank is unchanged. Legacy layouts retain their
        # original randomized insertion order for exact replay.
        order = (rng.permutation(count) if goal_groups is None or not goal_first else
                 [goal_index, *rng.permutation([i for i in range(count) if i != goal_index])])
        for index in order:
            asset = assets[index]
            target = catalog[asset]
            if original_anchor is not None:
                # Compact counter layouts need enough joint proposals, without
                # repeatedly constructing rotations for every rejected point.
                positions = np.column_stack((rng.uniform(forward_lower, forward_upper, 512),
                    rng.uniform(*lanes[index], 512), np.full(512, surface_z+.003)))
                if goal_first:
                    # Large goals can require placing peers near their support
                    # limits. Include edge proposals instead of relying on a
                    # rare random draw in those narrow feasible strips.
                    bounds = np.asarray(target['bounds'])
                    lo = np.maximum([forward_lower, lanes[index][0]],
                                    world[:, :2].min(0)+.02-bounds[0, :2])
                    hi = np.minimum([forward_upper, lanes[index][1]],
                                    world[:, :2].max(0)-.02-bounds[1, :2])
                    if np.any(lo > hi):
                        break
                    edge_xy = np.array([(x, y) for x in (lo[0], hi[0])
                                        for y in np.linspace(lo[1], hi[1], 17)] +
                                       [(x, y) for y in (lo[1], hi[1])
                                        for x in np.linspace(lo[0], hi[0], 17)])
                    rng.shuffle(edge_xy)
                    positions = np.vstack((np.column_stack((edge_xy,
                        np.full(len(edge_xy), surface_z+.003))), positions))
                fits = np.linalg.norm(positions[:, :2]-original_anchor, axis=1) <= anchor_radius
                fits &= np.linalg.norm(positions[:, :2]-robot[:2], axis=1) <= 1.65
                points = corners(target['bounds'])[None] + positions[:, None]
                local = (points-np.asarray(surface_center)) @ rotation.as_matrix()
                fits &= (np.abs(local[:, :, :2]) <= np.asarray(surface_size)[:2]/2-.02+1e-10).all((1, 2))
                boxes = np.stack((points[:, :, :2].min(1), points[:, :, :2].max(1)), axis=1)
                for other in occupied:
                    other = np.asarray(other)
                    distance = np.linalg.norm(np.maximum(0, np.maximum(boxes[:, 0]-other[1], other[0]-boxes[:, 1])), axis=1)
                    fits &= distance >= .10
                for other in placements:
                    fits &= np.abs(positions[:, 1]-other['position'][1]) >= .15
                valid = np.flatnonzero(fits)
                if not len(valid):
                    break
                chosen = valid[0]
                box = boxes[chosen]
                placements.append(dict(asset_id=asset, name=str(names[index]),
                    position=positions[chosen].tolist(), quaternion=[1., 0., 0., 0.], bounds=target['bounds'],
                    footprint=box.tolist(), lateral_rank=int(index), position_label=labels[index]))
                occupied.append(box)
                continue
            for _ in range(256):
                position = [float(robot[0] + rng.uniform(.85, 1.60)),
                            float(rng.uniform(*lanes[index])), float(surface_z + .003)]
                if np.linalg.norm(np.asarray(position[:2])-robot[:2]) > 1.65:
                    continue
                if not supported(target['bounds'], position, 0., surface_center,
                                 surface_size, surface_quat):
                    continue
                box = footprint(target['bounds'], position, 0.)
                if any(clearance(box, other) < .10 for other in occupied):
                    continue
                if any(abs(position[1]-other['position'][1]) < .15 for other in placements):
                    continue
                placements.append(dict(asset_id=asset, name=str(names[index]),
                    position=position, quaternion=[1., 0., 0., 0.], bounds=target['bounds'],
                    footprint=box.tolist(), lateral_rank=int(index), position_label=labels[index]))
                occupied.append(box)
                break
            else:
                break
        if len(placements) == count:
            return sorted(placements, key=lambda p: p['lateral_rank'])
    raise ValueError('Cannot fit all requested destination containers in the forward lanes')


def prepare_destinations(cfg, config):
    from .targets import target_catalog
    catalog = target_catalog()
    surface = getattr(cfg.scene, 'work_surface', None) or getattr(cfg.scene, 'table', None)
    if surface is None or np.linalg.norm(np.asarray(cfg.scene.robot.init_state.rot)[1:]) > 1e-6:
        raise ValueError('Multiple destinations require a counter and world-aligned robot')
    protected = protected_regions(cfg.scene.manipulated_object.init_state.pos,
        cfg.object_spec.size, cfg.scene.robot.init_state.pos, .1)
    neighborhood = {}
    if config.destination_layout == 'original_neighborhood_v2':
        anchor = list(cfg.destination_box.center[:2])
        neighborhood = dict(original_anchor=anchor,
            anchor_radius=config.destination_anchor_radius_m, forward_span=config.destination_forward_span_m)
        cfg._destination_neighborhood = dict(original_destination_xy=anchor,
            maximum_anchor_distance_m=config.destination_anchor_radius_m,
            maximum_forward_offset_m=config.destination_forward_span_m,
            forward_range_m=[max(.85, anchor[0]-config.destination_forward_span_m-cfg.scene.robot.init_state.pos[0]),
                             min(1.60, anchor[0]+config.destination_forward_span_m-cfg.scene.robot.init_state.pos[0])])
    index = config.destination_goal_index
    if index is None:
        index = int(np.random.default_rng(np.random.SeedSequence([config.seed, 8918])).integers(config.destination_count))
    if config.destination_require_payload_fit:
        from ExtrinsicDexterity.suites.uniform_object.static_destination.throw_object.target_fit import container_fit_options
        candidates = {}
        for asset in sorted(config.destination_pool):
            options = container_fit_options(cfg.object_spec.size, catalog[asset],
                margin=config.destination_payload_margin_m, mode=config.destination_payload_fit_mode)
            candidates[asset] = dict(eligible=bool(options), fitting_oriented_sizes_m=options)
        eligible = [asset for asset, row in candidates.items() if row['eligible']]
        cfg._destination_payload_fit = dict(method='bounding_box_orientation_certificates_v1',
            scope='instructed_goal_only', source_size_m=list(cfg.object_spec.size),
            fit_mode=config.destination_payload_fit_mode,
            margin_m=config.destination_payload_margin_m, candidates=candidates,
            note=('Broad-face opening fit and full-height containment; does not guarantee a successful landing.'
                  if config.destination_payload_fit_mode == 'flat_full_depth_v2' else
                  'Possible opening fit and at least half-height containment; does not guarantee landing orientation.'))
        neighborhood.update(eligible_goals=eligible, goal_index=index,
            goal_first=config.destination_payload_fit_mode == 'flat_full_depth_v2')
    if config.destination_layout == 'equal_range_pair_v1':
        anchor = list(cfg.destination_box.center[:2])
        placements = sample_equal_range_pair(catalog, config.destination_pool,
            surface.init_state.pos, surface.spawn.size, surface.init_state.rot,
            cfg.criteria.table_height, cfg.scene.robot.init_state.pos, protected, config.seed,
            original_anchor=anchor, eligible_goals=neighborhood.get('eligible_goals', config.destination_pool),
            goal_index=index, lateral_limit=config.destination_pair_lateral_limit_m)
        cfg._destination_equal_range = dict(original_destination_xy=anchor,
            distance_reference='robot base; horizontal XY distance',
            equal_range_m=float(np.linalg.norm(np.asarray(anchor)-np.asarray(cfg.scene.robot.init_state.pos)[:2])),
            maximum_lateral_offset_m=config.destination_pair_lateral_limit_m,
            actual_lateral_offset_m=abs(placements[0]['position'][1]-anchor[1]))
    else:
        placements = sample_destinations(catalog, config.destination_pool, config.destination_count,
            surface.init_state.pos, surface.spawn.size, surface.init_state.rot,
            cfg.criteria.table_height, cfg.scene.robot.init_state.pos, protected, config.seed, **neighborhood)
    for i, item in enumerate(placements):
        item['is_goal'] = i == index
    selected = placements[index]
    cfg.destination_box = cfg.destination_box.replace(
        center=(*selected['position'][:2], cfg.destination_box.center[2]))
    return placements, selected


def configure_other_destinations(cfg, placements):
    """Spawn alternatives with authored physics; retain the selected goal monitor."""
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg
    from ExtrinsicDexterity.assets.objects import object_usd_path
    from .targets import target_catalog
    catalog = target_catalog()
    for item in placements:
        if item['is_goal']:
            item['scene_asset_name'] = 'destination'
            continue
        name = f"destination_alternative_{item['lateral_rank']}"
        prim = f"DestinationAlternative_{item['lateral_rank']}"
        path = object_usd_path(item['asset_id'], collection='objects_new')
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != catalog[item['asset_id']]['asset_sha256']:
            raise ValueError(f'Destination asset changed: {path}')
        setattr(cfg.scene, name, RigidObjectCfg(prim_path='{ENV_REGEX_NS}/'+prim,
            spawn=sim.UsdFileCfg(usd_path=path),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(item['position']), rot=tuple(item['quaternion']))))
        bounds = np.asarray(item['bounds'])
        center = np.asarray(item['position']) + bounds.mean(0)
        cfg.target_obstacles[name] = dict(dims=(bounds[1]-bounds[0]).tolist(),
            pose=center.tolist()+item['quaternion'])
        item.update(scene_asset_name=name, usd_path=path)
    cfg.episode_task['destination_choices'] = dict(
        layout_version='forward_supported_ranked_v1',
        count=len(placements), objects=placements, scope='scene_batch',
        goal_index=next(i for i, p in enumerate(placements) if p['is_goal']),
        robot_position=list(cfg.scene.robot.init_state.pos),
        positions_frame='environment-local world axes before env_origin translation; robot_position uses the same frame',
        reference_frame='robot: +X forward, +Y left; rank ordered left to right',
        forward_range_m=[.85, 1.60], maximum_xy_radius_m=1.65,
        minimum_edge_gap_m=.10, minimum_lateral_center_gap_m=.15,
        selection='goal rank assigned independently of container identity and placement')
    if hasattr(cfg, '_destination_neighborhood'):
        cfg.episode_task['destination_choices'].update(
            layout_version='original_neighborhood_v2', **cfg._destination_neighborhood)
    if hasattr(cfg, '_destination_payload_fit'):
        cfg.episode_task['destination_choices'].update(
            payload_fit=cfg._destination_payload_fit,
            selection='goal rank assigned independently; goal identity filtered by payload fit')
    if hasattr(cfg, '_destination_equal_range'):
        cfg.episode_task['destination_choices'].update(
            layout_version='equal_range_pair_v1', **cfg._destination_equal_range)
