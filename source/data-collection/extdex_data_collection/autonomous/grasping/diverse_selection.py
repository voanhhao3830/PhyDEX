"""Confidence-first pose groups, with every detected candidate retained."""
import numpy as np

from .success_ranking import angle_distances


def confidence_diverse_order(grasps, position_m=.01, angle_deg=20.):
    """Try each group's best pose first, then deferred poses by confidence.

    Similarity is measured against the highest-confidence representative, not
    transitively through neighbours. Parallel-jaw finger swaps are equivalent.
    """
    if not grasps:
        return [], []
    positions = np.asarray([g.position for g in grasps])
    rotations = np.asarray([g.rotation for g in grasps])
    scores = np.asarray([g.score for g in grasps])
    if not all(np.isfinite(x).all() for x in (positions, rotations, scores)):
        raise ValueError('Grasp diversity requires finite poses and scores')
    distance = np.linalg.norm(positions[:, None] - positions, axis=-1)
    angles = angle_distances(rotations, rotations)
    representatives, deferred = [], []
    groups = [-1] * len(grasps)
    for index in np.argsort(-scores, kind='stable').tolist():
        group = next((j for j, representative in enumerate(representatives)
                      if distance[index, representative] <= position_m
                      and angles[index, representative] <= angle_deg), None)
        if group is None:
            groups[index] = len(representatives)
            representatives.append(index)
        else:
            groups[index] = group
            deferred.append(index)
    return representatives + deferred, groups


def configure_diverse_selection(config, detection, cache):
    """Set an order once per new observation; retries consume it without refill."""
    if getattr(config, 'grasp_selection', 'seeded') != 'confidence_diverse':
        return
    grasps = detection[0]
    order, groups = confidence_diverse_order(
        grasps, config.grasp_diversity_position_m, config.grasp_diversity_angle_deg)
    for key in ('grasp_order', 'grasp_remaining', 'grasp_started', 'grasp_rng'):
        cache.pop(key, None)
    cache['grasp_order'] = order
    cache['grasp_selection_detail'] = dict(
        policy='confidence_diverse', order=order, groups=groups,
        position_m=config.grasp_diversity_position_m, angle_deg=config.grasp_diversity_angle_deg)
    print(f'Grasp selection: confidence_diverse; groups={len(set(groups))}; order={order}', flush=True)
