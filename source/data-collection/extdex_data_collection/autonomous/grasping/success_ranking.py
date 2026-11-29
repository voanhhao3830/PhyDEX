"""Soft, object-local success prior for existing grasp candidates.

This changes selection order only. References are measured closure poses, not
guaranteed feasible targets or calibrated success probabilities.
"""
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


def angle_distances(rotations, references):
    """Pairwise SO(3) angles in degrees, modulo a parallel-jaw swap about +X."""
    relative = np.einsum("nki,mkj->nmij", rotations, references)
    diagonal = np.diagonal(relative, axis1=-2, axis2=-1)
    trace = np.maximum(diagonal.sum(-1), (diagonal * [1, -1, -1]).sum(-1))
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


@lru_cache(maxsize=4)
def load_reference_bank(path):
    """Freeze a validated bank for this process; retain its digest in every log."""
    raw = Path(path).expanduser().read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty successful_grasps.json pose list")
    for row in rows:
        position = np.asarray(row['position'], dtype=float)
        rotation = np.asarray(row['rotation'], dtype=float)
        if (not isinstance(row['object'], str) or position.shape != (3,)
                or rotation.shape != (3, 3) or not np.isfinite(position).all()
                or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3)):
            raise ValueError("Invalid success-reference pose")
        if not isinstance(row['seed'], int):
            raise ValueError("Reference seeds are required to avoid counting repeated runs as independent support")
    return rows, hashlib.sha256(raw).hexdigest()


def rank_candidates(positions, rotations, scores, object_id, references, settings, *, exclude_seed=None):
    """Return original candidate indices and auditable score components.

    The prior is the strongest nearby exemplar, weighted by the number of
    distinct successful seeds around that exemplar. It never averages poses.
    No-reference and zero-weight cases return None: preserve the baseline retry
    policy, including its RNG state. Same-seed references are excluded.
    """
    positions, rotations, scores = (np.asarray(x, dtype=float) for x in (positions, rotations, scores))
    n = len(scores)
    if positions.shape != (n, 3) or rotations.shape != (n, 3, 3):
        raise ValueError("Expected positions (N,3), rotations (N,3,3), scores (N,)")
    if scores.shape != (n,) or not all(np.isfinite(x).all() for x in (positions, rotations, scores)):
        raise ValueError("Candidate poses and scores must be finite")
    group = [r for r in references if r['object'] == object_id and r['seed'] != exclude_seed]
    detail = dict(object=object_id, reference_count=len(group),
                  reference_seed_count=len({r['seed'] for r in group}),
                  original_scores=scores.tolist(), settings=asdict(settings),
                  excluded_seed=exclude_seed, positions=positions.tolist(), rotations=rotations.tolist())
    if not n or not group or settings.weight == 0:
        detail['status'] = 'empty_candidates' if not n else ('no_references' if not group else 'zero_weight')
        return None, detail
    ref_positions = np.asarray([r['position'] for r in group])
    ref_rotations = np.asarray([r['rotation'] for r in group])
    seeds = np.asarray([r['seed'] for r in group])
    ref_distance = np.linalg.norm(ref_positions[:, None] - ref_positions, axis=-1)
    ref_angle = angle_distances(ref_rotations, ref_rotations)
    nearby = (ref_distance <= settings.position_scale_m) & (ref_angle <= settings.angle_scale_deg)
    support = np.asarray([len(np.unique(seeds[mask])) for mask in nearby])
    confidence = support / (support + settings.support_prior)
    distance = np.linalg.norm(positions[:, None] - ref_positions, axis=-1)
    angles = angle_distances(rotations, ref_rotations)
    similarity = np.exp(-0.5 * ((distance / settings.position_scale_m)**2
                                + (angles / settings.angle_scale_deg)**2))
    evidence = similarity * confidence
    best = evidence.argmax(axis=1)
    prior = evidence[np.arange(n), best]
    spread = float(np.ptp(scores))
    normalized = (scores - scores.min()) / spread if spread > 1e-8 else np.zeros(n)
    combined = normalized + settings.weight * prior
    order = np.argsort(-combined, kind='stable').tolist()
    detail.update(status='ranked', order=order, normalized_scores=normalized.tolist(),
                  success_prior=prior.tolist(), combined_scores=combined.tolist(),
                  position_distance_m=distance[np.arange(n), best].tolist(),
                  angle_distance_deg=angles[np.arange(n), best].tolist(),
                  support_seeds=support[best].tolist(),
                  matched_references=[{key: group[j].get(key) for key in ('seed', 'collection', 'episode')}
                                      for j in best])
    return order, detail


def configure_ranking(env, ctx, robot, config, detection, cache, seed, env_id=0):
    """Snapshot object-relative candidates once, without changing detection IDs."""
    settings = getattr(config, 'grasp_ranking', None)
    if settings is None or not settings.reference_bank:
        return
    from isaaclab.utils.math import matrix_from_quat
    from extdex_data_collection.autonomous.visualization.grasp_visualization import candidate_poses_in_env

    def array(x):
        return x.detach().cpu().numpy()

    grasps, source_rotation, source_position = detection
    poses = candidate_poses_in_env(grasps, source_rotation, source_position,
        array(matrix_from_quat(robot.data.root_quat_w[env_id])), array(robot.data.root_pos_w[env_id]))
    obj = ctx.object.data
    object_rotation = array(matrix_from_quat(obj.root_quat_w[env_id]))
    object_position = array(obj.root_pos_w[env_id])
    local_positions = (poses[:, :3, 3] - object_position) @ object_rotation
    local_rotations = object_rotation.T @ poses[:, :3, :3]
    identity = getattr(env.cfg, 'episode_task', None) or {}
    object_id = identity.get('source_object_id', '')
    bank, digest = load_reference_bank(str(Path(settings.reference_bank).expanduser().resolve()))
    order, detail = rank_candidates(local_positions, local_rotations, [g.score for g in grasps],
                                   object_id, bank, settings, exclude_seed=seed)
    # An empty observation can be retried. Never carry indices into a new pool.
    for key in ('grasp_order', 'grasp_remaining', 'grasp_started', 'grasp_rng'):
        cache.pop(key, None)
    if order is not None:
        cache['grasp_order'] = order
    detail.update(reference_bank_sha256=digest, seed=seed, env_id=env_id,
                  object_position=object_position.tolist(), object_rotation=object_rotation.tolist())
    cache['grasp_ranking'] = detail
    path = Path(config.output_dir) / f'grasp_ranking_seed_{seed}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(detail, indent=2) + '\n')
    print(f"Grasp ranking: {detail['status']}; object={object_id}; references={detail['reference_count']}; "
          f"candidate order={order}", flush=True)


def record_ranking(recorder, cache):
    """Keep numeric diagnostics in native episodes, including physical retries."""
    detail = cache.get('grasp_ranking')
    if not detail or detail['status'] != 'ranked':
        return
    import torch
    for key in ('order', 'normalized_scores', 'success_prior', 'combined_scores', 'support_seeds'):
        recorder.episode.add(f'autonomous/grasp_ranking/{key}', torch.tensor(detail[key]))
