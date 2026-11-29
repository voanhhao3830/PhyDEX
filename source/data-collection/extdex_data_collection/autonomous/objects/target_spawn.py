"""Seeded batch-level target translation with complete counter support."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def supported_target_offset(bounds, position, surface_center, surface_size,
                            surface_rotation, span, seed):
    bounds, position = np.asarray(bounds), np.asarray(position)
    corners = np.array([[x, y, z] for x in bounds[:, 0]
                        for y in bounds[:, 1] for z in bounds[:, 2]])
    rotation = Rotation.from_quat(np.asarray(surface_rotation)[[1, 2, 3, 0]]).as_matrix()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4913]))
    offsets = np.column_stack((rng.uniform(-span, span, (4096, 2)), np.zeros(4096)))
    local = (corners[None] + position + offsets[:, None] - surface_center) @ rotation
    fits = (np.abs(local[..., :2]) <= np.asarray(surface_size)[:2]/2 - .002).all(axis=(1, 2))
    if not fits.any():
        raise ValueError('No supported target placement in 4096 XY proposals')
    return offsets[np.flatnonzero(fits)[0]]


def propose_target_spawn(cfg, target, span, seed, *, random_anchor=False, yaw_range_deg=0., source_jitter=.1):
    from .scene_layout import protected_regions, sample_target_pose
    surface = getattr(cfg.scene, 'work_surface', None) or getattr(cfg.scene, 'table', None)
    if surface is None or target['kind'] != 'container' or target['physics'] != 'rigid':
        raise ValueError('Target pose randomization requires a rigid container and a counter')
    position = [*cfg.destination_box.center[:2], cfg.criteria.table_height+.003]
    protected = protected_regions(cfg.scene.manipulated_object.init_state.pos, cfg.object_spec.size,
                                  cfg.scene.robot.init_state.pos, source_jitter)
    return sample_target_pose(target['bounds'], position, surface.init_state.pos, surface.spawn.size,
        surface.init_state.rot, cfg.scene.robot.init_state.pos, protected, span, yaw_range_deg, random_anchor, seed)


def configure_target_spawn(cfg, asset_id, span, seed, *, random_anchor=False, yaw_range_deg=0., source_jitter=.1):
    import ExtrinsicDexterity
    catalog = json.loads((Path(ExtrinsicDexterity.__file__).parent/'assets/target_catalog.json').read_text())
    target = catalog[asset_id]
    if random_anchor or yaw_range_deg:
        pose = propose_target_spawn(cfg, target, span, seed, random_anchor=random_anchor,
                                    yaw_range_deg=yaw_range_deg, source_jitter=source_jitter)
        cfg.destination_box = cfg.destination_box.replace(center=(*pose['position'][:2], cfg.destination_box.center[2]))
        return dict(position_range_m=span, random_anchor=random_anchor, yaw_range_deg=yaw_range_deg,
                    seed=seed, scope='scene_batch', distribution='uniform_counter_anchor_and_yaw_conditioned_on_support_and_clearance', **pose)
    if target['kind'] != 'container' or target['physics'] != 'rigid':
        raise ValueError('Target translation requires a rigid container')
    surface = getattr(cfg.scene, 'work_surface', None) or getattr(cfg.scene, 'table', None)
    if surface is None:
        raise ValueError('Target translation requires counter geometry')
    position = np.array([*cfg.destination_box.center[:2], cfg.criteria.table_height+.003])
    offset = supported_target_offset(target['bounds'], position, surface.init_state.pos,
        surface.spawn.size, surface.init_state.rot, span, seed)
    cfg.destination_box = cfg.destination_box.replace(center=tuple(np.asarray(cfg.destination_box.center)+offset))
    return dict(position_range_m=span, offset_m=offset.tolist(), seed=seed,
                distribution='uniform_world_XY_conditioned_on_counter_support', scope='scene_batch')
