"""Explain the task's lifted-grasp predicate using the latest physics sample."""
import json
import math
import torch


FAILURE = 'Task did not verify a lifted bilateral grasp'


def grasp_diagnostics(env, context, rotation, env_id=0):
    sensor = env.scene['object_contact']
    points = sensor.data.contact_pos_w[env_id, 0]
    forces = sensor.data.force_matrix_w[env_id, 0].norm(dim=-1)
    contacts = torch.isfinite(points).all(-1)
    loaded = contacts & (forces > 0.01)
    n = sensor.robot_filter_count
    paths = sensor.cfg.filter_prim_paths_expr
    mode = getattr(getattr(env, 'cfg', None), 'grasp_contact_mode', 'inner_fingers')
    columns = getattr(context, '_grasp_contact_columns', None)
    if columns is None:
        if mode != 'inner_fingers':
            raise ValueError('Relaxed grasp filters have not been initialized by the task')
        columns = ([0], [1])
    sides = torch.stack([loaded[ids].any() for ids in columns])
    progress = context.progress
    criteria = progress.criteria
    position = context.object.data.root_pos_w[env_id] - env.scene.env_origins[env_id]
    extent = context.spec.half_extents(rotation)
    bottom = float(position[2] - extent[2])
    clearance = bottom - criteria.table_height
    count = int(progress.grasp_count[env_id])
    def finite(value):
        value = float(value)
        return value if math.isfinite(value) else None
    fingers = []
    blockers = []
    for index in range(2):
        name = paths[index].rsplit('/', 1)[-1]
        fingers.append({'body': name, 'contact_point_valid': bool(contacts[index]),
                        'force_n': finite(forces[index]), 'loaded': bool(loaded[index])})
        if mode == 'inner_fingers' and not bool(loaded[index]):
            blockers.append(f'{name}: no valid contact' if not bool(contacts[index])
                            else f'{name}: force is not above 0.01 N')
    if mode != 'inner_fingers':
        for index, side in enumerate(('left', 'right')):
            if not bool(sides[index]):
                blockers.append(f'{side} finger/inner-knuckle group: no loaded contact')
    forbidden = [{'body': paths[i], 'force_n': finite(forces[i])}
                 for i in range(n, len(loaded)) if bool(loaded[i])]
    if not bool(position[2]-extent[2] >= criteria.table_height+criteria.lift_clearance):
        blockers.append('object bottom below required lift clearance')
    if forbidden:
        blockers.append('loaded contact with forbidden surface')
    detached = bool(progress.detached[env_id])
    failed = bool(progress.failed[env_id])
    success = bool(progress.success[env_id])
    if detached:
        blockers.append('object already marked detached')
    if failed or success:
        blockers.append('task no longer active')
    if count < progress.grasp_steps:
        blockers.append('continuous qualified-grasp duration too short')
    return {'sample': 'latest physics step; not a history', 'env_id': env_id,
            'grasp_contact_mode': mode, 'qualified_side_contacts': [bool(x) for x in sides],
            'blocking_conditions': blockers, 'fingers': fingers, 'minimum_force_n_exclusive': 0.01,
            'object_center_z_m': finite(position[2]), 'vertical_half_extent_m': finite(extent[2]),
            'object_bottom_z_m': finite(bottom), 'table_height_m': criteria.table_height,
            'clearance_m': finite(clearance), 'required_clearance_m': criteria.lift_clearance,
            'consecutive_grasp_steps': count, 'required_grasp_steps': progress.grasp_steps,
            'consecutive_grasp_s': count*progress.dt, 'required_grasp_s': criteria.grasp_s,
            'forbidden_contacts': forbidden,
            'contacted_robot_bodies': [paths[i] for i in range(n) if bool(contacts[i])],
            'lifted': bool(progress.lifted[env_id]), 'detached': detached, 'failed': failed,
            'task_elapsed_s': int(progress.elapsed[env_id])*progress.dt}


def grasp_failure_reason(env, context, rotation, env_id=0):
    try:
        details = grasp_diagnostics(env, context, rotation, env_id)
        return FAILURE + '; grasp_diagnostics=' + json.dumps(details, allow_nan=False)
    except Exception as exc:
        # Diagnostics must never replace the original collection failure.
        return FAILURE + f'; diagnostics unavailable: {type(exc).__name__}: {exc}'
