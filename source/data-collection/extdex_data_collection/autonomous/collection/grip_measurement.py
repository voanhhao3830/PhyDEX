"""Read actual PhysX finger patches; do not infer friction from normal-force data."""
import json
import numpy as np
import torch


def observe_grip(collector, phase):
    from isaaclab.utils.math import matrix_from_quat
    sensor = collector.env.scene['object_contact']
    forces = sensor.data.force_matrix_w[0, 0, :2].detach().cpu().clone()
    positions = sensor.data.contact_pos_w[0, 0, :2].detach().cpu().clone()
    rotation = matrix_from_quat(collector.robot.data.body_quat_w[0, collector.wrist])
    relative = rotation.T @ (collector.ctx.object.data.root_pos_w[0]
                            - collector.robot.data.body_pos_w[0, collector.wrist])
    relative_rotation = rotation.T @ matrix_from_quat(collector.ctx.object.data.root_quat_w[0])
    collector.recorder.episode.add('autonomous/grip/normal_force_w', forces)
    collector.recorder.episode.add('autonomous/grip/contact_position_w', positions)
    collector.recorder.episode.add('autonomous/grip/object_position_wrist', relative.detach().cpu())
    collector.recorder.episode.add('autonomous/grip/object_rotation_wrist', relative_rotation.detach().cpu())
    collector.grip_history.append((int(phase), forces.norm(dim=-1).numpy()))
    del collector.grip_history[:-48]


def material_friction(collector, sensor):
    """Use runtime finger/object coefficients and USD modes, bounded over shapes."""
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdPhysics, UsdShade, PhysxSchema
    from extdex_data_collection.autonomous.planning.grip_constraint import combine_friction
    stage = sensor.stage
    def modes(expression):
        result = set()
        for root in sim_utils.find_matching_prims(expression, stage=stage):
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose='physics')
                if material:
                    mode = PhysxSchema.PhysxMaterialAPI(material.GetPrim()).GetFrictionCombineModeAttr().Get()
                    result.add(mode or 'average')
                else:
                    result.add(collector.env.cfg.sim.physics_material.friction_combine_mode)
        if not result:
            raise ValueError('No collision material modes found for '+expression)
        return sorted(result)
    obj = collector.ctx.object.root_physx_view.get_material_properties()[0].detach().cpu().numpy()
    object_mu = float(obj[..., :2].min())
    object_modes = modes(sensor.cfg.prim_path)
    finger_modes = [modes(expr) for expr in sensor.cfg.filter_prim_paths_expr[:2]]
    # A rigid view of each articulation link avoids guessing the articulation's
    # flattened shape indices (finger pads can have different material values).
    if not hasattr(collector, 'grip_finger_views'):
        views = []
        for expr in sensor.cfg.filter_prim_paths_expr[:2]:
            prims = sim_utils.find_matching_prims(expr, stage=stage)
            if len(prims) != 1:
                raise ValueError('Expected one finger body per contact column')
            view = sensor._physics_sim_view.create_rigid_body_view(str(prims[0].GetPath()))
            if view.count != 1:
                raise ValueError('Could not read runtime finger materials')
            views.append(view)
        collector.grip_finger_views = views
    fingers = [view.get_material_properties()[0].detach().cpu().numpy()
               for view in collector.grip_finger_views]
    effective = [min(combine_friction(object_mu, float(material[..., :2].min()), a, b)
                     for a in object_modes for b in modes_) for material, modes_ in zip(fingers, finger_modes)]
    return effective, dict(object_materials=obj.tolist(), finger_materials=[x.tolist() for x in fingers],
        object_modes=object_modes, finger_modes=finger_modes,
        coefficient_policy='minimum of static/dynamic coefficients across object and each finger shapes',
        effective_friction=effective)


def measured_grip_constraint(collector, model, com, mass, directory):
    from isaaclab.utils.math import matrix_from_quat
    from extdex_data_collection.autonomous.planning.grip_constraint import build_grip_constraint
    sensor = collector.env.scene['object_contact']
    history = collector.grip_history[-round(.1/collector.env.step_dt):]
    if len(history) < 12 or any(phase not in (4, 8) for phase, _ in history):
        raise ValueError('Need at least 0.05s of measured lifted-hold contact history')
    measured = np.quantile(np.stack([forces for _, forces in history]), .2, axis=0)
    caps = measured*collector.config.grip_force_margin
    effective, material = material_friction(collector, sensor)
    # These buffers are impulse-derived NORMAL forces, with dt explicitly applied.
    raw = sensor.contact_physx_view.get_contact_data(dt=collector.env.step_dt)
    forces, points, normals, _, counts, starts = [x.detach().cpu().numpy() for x in raw]
    counts, starts = counts.reshape(-1, counts.shape[-1])[0], starts.reshape(-1, starts.shape[-1])[0]
    aggregated = sensor.data.force_matrix_w[0, 0, :2].detach().cpu().numpy()
    patch_points, patch_normals, fingers = [], [], []
    raw_load_ranges = []
    for finger in (0, 1):
        start, count = int(starts[finger]), int(counts[finger])
        if count < 1 or start < 0 or start+count > len(points):
            raise ValueError(f'Missing or truncated finger {finger} contact patch')
        load = forces[start:start+count].reshape(-1)
        raw_load_ranges.append([float(load.min()), float(load.max())])
        # PhysX can expose signed scalar normal forces. Keep the force vector,
        # then express it as a positive compressive load and inward direction.
        normal = normals[start:start+count].copy()*np.sign(load)[:,None]
        load = np.abs(load)
        summed = (load[:,None]*normal).sum(0)
        if np.dot(summed, aggregated[finger]) < 0:
            normal *= -1
            summed *= -1
        if not np.allclose(summed, aggregated[finger], rtol=.02, atol=.01):
            raise ValueError('Raw normal forces disagree with sensor aggregate (units or truncated buffer)')
        active = load > 1e-5
        patch_points.extend(points[start:start+count][active])
        patch_normals.extend(normal[active])
        fingers.extend([finger]*int(active.sum()))
    if set(fingers) != {0, 1}:
        raise ValueError(f'No loaded bilateral patch: counts={counts[:2]}, raw force ranges={raw_load_ranges}')
    rotation = matrix_from_quat(collector.robot.data.body_quat_w[0,collector.wrist].double()).cpu().numpy()
    origin = collector.robot.data.body_pos_w[0,collector.wrist].double().cpu().numpy()
    points_wrist = (np.asarray(patch_points)-origin)@rotation
    normals_wrist = np.asarray(patch_normals)@rotation
    q = collector.q().to(com)
    static = model.payload_wrench(q, torch.zeros_like(q), torch.zeros_like(q), com, mass)
    diagnostics = dict(material=material, raw_normal_force_ranges=raw_load_ranges,
        measured_normal_loads_n=measured.tolist(),
        normal_budgets_n=caps.tolist(), force_margin=collector.config.grip_force_margin,
        points_wrist=points_wrist.tolist(), normals_wrist=normals_wrist.tolist(), fingers=fingers,
        com_wrist=com.detach().cpu().tolist(), static_wrench=static.detach().cpu().tolist())
    data = collector.recorder.episode.data['autonomous']
    path = directory/f'grip_condition_{int(data["condition_id"][0])}_attempt_{int(data["attempt_id"][0])}.json'
    path.write_text(json.dumps(diagnostics, indent=2)+'\n')
    try:
        constraint = build_grip_constraint(points_wrist, normals_wrist, fingers,
            np.asarray(effective)[fingers], caps, com.detach().cpu().numpy(),
            static.detach().cpu().numpy(), com)
    except ValueError as exc:
        diagnostics['rejection'] = str(exc)
        path.write_text(json.dumps(diagnostics, indent=2)+'\n')
        raise
    diagnostics.update(constraint.metadata)
    path.write_text(json.dumps(diagnostics, indent=2)+'\n')
    collector.recorder.episode.add('autonomous/grip/model_json',
        torch.tensor(list(json.dumps(diagnostics).encode()), dtype=torch.uint8))
    print(f'GRIP calibrated {len(fingers)} points, budgets {caps.tolist()} N, mu {effective}, '
          f'static margin {constraint.metadata["static_margin"]:.3f}', flush=True)
    return constraint
