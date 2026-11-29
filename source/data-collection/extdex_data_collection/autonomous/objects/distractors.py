"""Spawn a spaced RoboTwin distractor layout and include it in collision metadata."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .scene_layout import protected_regions, footprint, sample_distractors, yaw_matrix


def configure_distractors(cfg, config, *, source_jitter):
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg
    manifest_path = Path(config.distractor_manifest).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    assets = manifest['assets']
    source_name = (config.source_object_name or '').casefold()
    assets = [a for a in assets if a['name'].casefold() != source_name]
    surface = getattr(cfg.scene, 'work_surface', None) or getattr(cfg.scene, 'table', None)
    if surface is None or not getattr(cfg, 'target_goal', None):
        raise ValueError('Distractors require a counter and configured catalog destination')
    protected = protected_regions(cfg.scene.manipulated_object.init_state.pos, cfg.object_spec.size,
                                  cfg.scene.robot.init_state.pos, source_jitter)
    goal = cfg.target_goal
    yaw = 2*np.arctan2(goal['quaternion'][3], goal['quaternion'][0])
    protected.append(footprint(goal['bounds'], goal['position'], yaw))
    choices = getattr(cfg, 'episode_task', {}).get('destination_choices', {})
    protected.extend(np.asarray(item['footprint']) for item in choices.get('objects', [])
                     if not item['is_goal'])
    layout = None
    if config.distractor_layout == 'shared_pickup':
        from .scene_layout import sample_pickup_group
        initial = cfg.scene.manipulated_object.init_state
        original = list(initial.pos)
        original_quaternion = list(initial.rot)
        # No reserved pickup region: the pickup participates in joint placement.
        protected = protected[1:]
        workspace = None
        if (tuple(config.pickup_forward_range_m) != (.25, .75)
                or tuple(config.pickup_lateral_range_m) != (-.65, .65)
                or config.pickup_maximum_xy_radius_m != .80):
            workspace = dict(forward_range_m=config.pickup_forward_range_m,
                lateral_range_m=config.pickup_lateral_range_m,
                maximum_xy_radius_m=config.pickup_maximum_xy_radius_m)
        source_workspace = None
        if config.source_pickup_forward_range_m is not None or config.source_pickup_maximum_xy_radius_m is not None:
            source_workspace = dict(
                forward_range_m=config.source_pickup_forward_range_m or config.pickup_forward_range_m,
                lateral_range_m=config.pickup_lateral_range_m,
                maximum_xy_radius_m=(config.source_pickup_maximum_xy_radius_m
                    if config.source_pickup_maximum_xy_radius_m is not None else config.pickup_maximum_xy_radius_m))
        pickup, placements, layout = sample_pickup_group(assets, cfg.object_support_vertices,
            initial.rot, surface.init_state.pos, surface.spawn.size, surface.init_state.rot,
            cfg.criteria.table_height, cfg.scene.robot.init_state.pos, protected,
            config.distractor_count_range, config.distractor_min_gap_m, config.seed, workspace=workspace,
            source_workspace=source_workspace, source_yaw_range_deg=config.pickup_yaw_range_deg,
            # A horizontal tennis can can roll while its randomized CoM settles.
            # Half a turn travels ~11.5 cm; reserve 15 cm beyond its footprint.
            source_table_margin_m=.15 if getattr(cfg, 'compound_object_name', None) == 'tennis' else .02)
        initial.pos, initial.rot = tuple(pickup['position']), tuple(pickup['quaternion'])
        if getattr(cfg, 'compound_object_name', None):
            # Move the entire assembly by the same rigid transform. Contents
            # must not remain at the previous source anchor.
            from scipy.spatial.transform import Rotation
            old = Rotation.from_quat(np.asarray(original_quaternion)[[1, 2, 3, 0]])
            new = Rotation.from_quat(np.asarray(initial.rot)[[1, 2, 3, 0]])
            delta = new * old.inv()
            for name in cfg.payload_body_names[1:]:
                body = getattr(cfg.scene, name).init_state
                body.pos = tuple(delta.apply(np.asarray(body.pos)-original)+initial.pos)
                q = (delta * Rotation.from_quat(np.asarray(body.rot)[[1, 2, 3, 0]])).as_quat()
                body.rot = tuple(q[[3, 0, 1, 2]])
        cfg.episode_task.update(source_initial_position=pickup['position'],
            source_initial_quaternion=pickup['quaternion'],
            source_anchor_randomization=dict(anchor=pickup['position'], original_anchor=original,
                seed=config.seed, scope='scene_batch', **layout))
        source_region = layout.get('source_workspace', layout)
        cfg.pickup_spawn_constraints = dict(robot_position=layout['robot_position'],
            forward_range_m=source_region['forward_range_m'], lateral_range_m=source_region['lateral_range_m'],
            maximum_xy_radius_m=source_region['maximum_xy_radius_m'], minimum_gap_m=config.distractor_min_gap_m,
            table_margin_m=layout['source_table_margin_m'],
            obstacles_xy=[p.tolist() for p in protected]+[p['footprint'] for p in placements])
        protected.append(np.asarray(pickup['footprint']))
    else:
        placements = sample_distractors(assets, surface.init_state.pos, surface.spawn.size,
            surface.init_state.rot, cfg.criteria.table_height, protected,
            config.distractor_count_range, config.distractor_min_gap_m, config.seed)
    for index, item in enumerate(placements):
        path = manifest_path.parent/item['usd_path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Distractor asset changed: {path}')
        name, prim = f'distractor_{index}', f'Distractor_{index}'
        setattr(cfg.scene, name, RigidObjectCfg(prim_path='{ENV_REGEX_NS}/'+prim,
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(item['position']), rot=tuple(item['quaternion'])),
            spawn=sim.UsdFileCfg(usd_path=str(path),
                rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.))))
        bounds = np.asarray(item['bounds'])
        center = np.asarray(item['position'])+yaw_matrix(item['yaw_rad'])@bounds.mean(0)
        cfg.target_obstacles[name] = dict(dims=(bounds[1]-bounds[0]).tolist(),
                                          pose=center.tolist()+item['quaternion'])
        item.update(scene_asset_name=name, usd_path=str(path))
        cfg.scene.object_contact.forbidden_asset_names = (*cfg.scene.object_contact.forbidden_asset_names, prim)
        for name, sensor in vars(cfg.scene).items():
            if name.startswith('content_contact_'):
                sensor.forbidden_asset_names = (*sensor.forbidden_asset_names, prim)
    report = dict(count=len(placements), count_range=list(config.distractor_count_range),
        minimum_edge_gap_m=config.distractor_min_gap_m, source_jitter_m=source_jitter,
        seed=config.seed, scope='scene_batch',
        physics='kinematic rigid distractors with convex colliders',
        catalog_url=manifest['catalog_url'], source_revision=manifest['source_revision'],
        protected_regions_xy=[p.tolist() for p in protected], objects=placements)
    if layout is not None:
        report['joint_pickup_layout'] = layout
        report['source_spawn_constraints'] = cfg.pickup_spawn_constraints
        report['source_reset_clearance'] = 'collision-conditioned XY/yaw rejection, not a reserved envelope'
    cfg.episode_task['distractors'] = report
    return report
