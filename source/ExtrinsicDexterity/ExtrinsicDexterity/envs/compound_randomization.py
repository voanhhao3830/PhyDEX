"""Assembly-preserving reset randomization for free contents and passive hinges.

Nominal properties are captured once; each reset samples from those references.
Retries use ThrowCheckpoint, which restores every body's properties and poses
without invoking reset events. No robot, camera, fixture or joint is randomized.
"""
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
import torch


def rotation(quaternion):
    q = np.asarray(quaternion)
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def com_half_ranges(bounds, centers, fraction, cap):
    """The existing geometry policy, applied separately to each actor/link."""
    clearance = torch.minimum(centers - bounds[..., 0, :], bounds[..., 1, :] - centers)
    if not torch.isfinite(clearance).all() or (clearance <= 0).any():
        raise ValueError('Every authored component CoM must lie strictly inside its collision bounds')
    return torch.minimum(((bounds[..., 1, :] - bounds[..., 0, :])*fraction).clamp(max=cap),
                         .8*clearance)


def inertia_readback_matches(actual, expected):
    """Compare each tensor at its physical scale after PhysX diagonalization.

    Rotating principal axes back to actor coordinates introduces float32 noise
    in near-zero off-diagonal entries. A per-component relative check magnifies
    that noise; a per-body Frobenius norm retains the same 1e-5 relative limit.
    """
    error = torch.linalg.vector_norm(actual-expected, dim=-1)
    scale = torch.linalg.vector_norm(expected, dim=-1)
    return bool(torch.all(error <= 1e-12 + 1e-5*scale))


def sphere_support_points(centers, radii):
    """Exact world-axis extrema of spheres, independent of their orientation."""
    centers = np.asarray(centers).reshape(-1, 3)
    axes = np.concatenate((np.eye(3), -np.eye(3)))
    return (centers[:, None, :] + np.asarray(radii)[:, None, None]*axes).reshape(-1, 3)


class CompoundRandomizer:
    def __init__(self, env, settings, bounds):
        self.settings = settings
        self.names = tuple(env.cfg.payload_body_names)
        self.nominal = {}
        self.rng = {}
        for key in ('mass', 'com', 'friction', 'pose'):
            salt = int.from_bytes(hashlib.sha256(('compound:'+key).encode()).digest()[:4], 'little')
            self.rng[key] = torch.Generator().manual_seed((int(env.cfg.seed)+salt) % (2**63-1))
        geometry = env.cfg.object_geometry
        radii = getattr(geometry, 'sphere_radii', [None]*len(geometry.vertices))
        self.local_points = np.concatenate([rotation(q).apply(v)+p
            for v, p, q, r in zip(geometry.vertices, geometry.positions, geometry.rotations, radii)
            if r is None])
        root_index = (next(i for i, p in enumerate(geometry.paths)
                          if p.rsplit('/', 1)[-1] == env.scene[self.names[0]].body_names[0])
                      if getattr(env.cfg, 'payload_articulation', False) else 0)
        self.origin = np.asarray(geometry.positions[root_index])
        root_rotation = rotation(geometry.rotations[root_index]).inv()
        self.local_points = root_rotation.apply(self.local_points-self.origin)
        self.sphere_radii = [r for r in radii if r is not None]
        self.sphere_centers = (root_rotation.apply(np.asarray([p for p,r in zip(geometry.positions,radii)
            if r is not None])-self.origin) if self.sphere_radii else np.empty((0,3)))
        self.surface = env.cfg.scene.work_surface
        self.pickup_constraints = getattr(env.cfg, 'pickup_spawn_constraints', None)
        self.samples = [{} for _ in range(env.num_envs)]
        for name in self.names:
            asset = env.scene[name]
            view = asset.root_physx_view
            nominal = {field: getattr(view, 'get_'+field)().cpu().clone()
                       for field in ('masses', 'inertias', 'coms', 'material_properties')}
            if not torch.isfinite(nominal['masses']).all() or (nominal['masses'] <= 0).any():
                raise ValueError('Compound masses must be finite and positive')
            nominal['root_state'] = asset.data.default_root_state.cpu().clone()
            nominal['bounds'] = torch.as_tensor(bounds[name], dtype=nominal['coms'].dtype)
            if settings['com_mode'] == 'geometry':
                nominal['half'] = com_half_ranges(nominal['bounds'], nominal['coms'][..., :3],
                    settings['com_size_fraction'], settings['com_max_offset_m'])
            else:
                nominal['half'] = torch.full_like(nominal['coms'][..., :3], settings['com_range_m'])
                if settings['com_range_m']:
                    # Fixed offsets must still remain inside the body's bounds.
                    nominal['half'] = torch.minimum(nominal['half'], com_half_ranges(
                        nominal['bounds'], nominal['coms'][..., :3], .5, settings['com_range_m']))
            self.nominal[name] = nominal
        env._compound_randomizer = self

    def uniform(self, key, shape, low, high):
        return torch.empty(shape).uniform_(low, high, generator=self.rng[key])

    def sample_pose(self, env_id):
        anchor = self.nominal[self.names[0]]['root_state'][env_id, :7].numpy()
        points = rotation(anchor[3:7]).apply(self.local_points)+anchor[:3]
        table_rotation = rotation(self.surface.init_state.rot)
        table_center = np.asarray(self.surface.init_state.pos)
        half_size = np.asarray(self.surface.spawn.size)[:2]/2
        span = self.settings['position_range_m']
        yaw_span = self.settings['yaw_range_deg']
        proposals = 8192 if self.pickup_constraints else 256
        for _ in range(proposals):
            shift = np.r_[self.uniform('pose', (2,), -span, span).numpy(), 0.]
            yaw = float(self.uniform('pose', (), -yaw_span, yaw_span))
            turn = Rotation.from_euler('z', yaw, degrees=True)
            moved = turn.apply(points-anchor[:3])+anchor[:3]+shift
            footprint = table_rotation.inv().apply(moved-table_center)[:, :2]
            if self.sphere_radii:
                centers = turn.apply(rotation(anchor[3:7]).apply(self.sphere_centers))+anchor[:3]+shift
                # Sphere rotation must not enlarge its enclosing box. Using a
                # rotated cube incorrectly rejected valid tennis-can placements.
                moved = np.concatenate((moved, sphere_support_points(centers, self.sphere_radii)))
                local_spheres = sphere_support_points(table_rotation.inv().apply(centers-table_center), self.sphere_radii)
                footprint = np.concatenate((footprint, local_spheres[:, :2]))
            if self.pickup_constraints:
                c = self.pickup_constraints
                relative = anchor[:2]+shift[:2]-np.asarray(c['robot_position'])[:2]
                if not (c['forward_range_m'][0] <= relative[0] <= c['forward_range_m'][1]
                        and c['lateral_range_m'][0] <= relative[1] <= c['lateral_range_m'][1]
                        and np.linalg.norm(relative) <= c['maximum_xy_radius_m']):
                    continue
                box = np.array([moved[:, :2].min(0), moved[:, :2].max(0)])
                if any(np.linalg.norm(np.maximum(0., np.maximum(box[0]-np.asarray(o)[1],
                        np.asarray(o)[0]-box[1]))) < c['minimum_gap_m'] for o in c['obstacles_xy']):
                    continue
            margin = self.pickup_constraints.get("table_margin_m", .02) if self.pickup_constraints else -.0002
            if np.all(np.abs(footprint) <= half_size - margin):
                return shift, yaw, turn, anchor[:3]
        raise ValueError(f'No supported compound placement after {proposals} samples; resample the scene layout')

    def __call__(self, env, env_ids):
        ids = torch.arange(env.num_envs) if env_ids is None else torch.as_tensor(env_ids, device='cpu').long()
        if not len(ids):
            return
        s = self.settings
        scales = (self.uniform('mass', (len(ids),), *s['mass_scale_range'])
                  if s['mass'] else torch.ones(len(ids)))
        buckets = torch.linspace(*s['friction_scale_range'], 64)
        friction = (buckets[torch.randint(64, (len(ids),), generator=self.rng['friction'])]
                    if s['friction'] else torch.ones(len(ids)))
        poses = {int(i): self.sample_pose(int(i)) for i in ids} if s['position_range_m'] or s['yaw_range_deg'] else {}
        for name, nominal in self.nominal.items():
            asset = env.scene[name]
            view = asset.root_physx_view
            expected = {}
            if s['mass']:
                for field in ('masses', 'inertias'):
                    value = getattr(view, 'get_'+field)().cpu().clone()
                    value[ids] = nominal[field][ids] * scales.reshape((len(ids),)+(1,)*(value.ndim-1))
                    getattr(view, 'set_'+field)(value, ids)
                    expected[field] = value
            if s['mass'] or s['com_mode'] == 'geometry' or s['com_range_m']:
                # Keep the principal-axis rotation PhysX chose after setting inertia.
                value = view.get_coms().cpu().clone()
                offset = self.uniform('com', nominal['coms'][ids, ..., :3].shape, -1., 1.) * nominal['half'][ids]
                value[ids, ..., :3] = nominal['coms'][ids, ..., :3]+offset
                view.set_coms(value, ids)
                expected['coms'] = value
                # PhysX setters bypass Isaac Lab's timestamped CoM cache.
                cache = getattr(asset.data, '_body_com_pose_b', None)
                if cache is not None:
                    cache.timestamp = -1.
            if s['friction']:
                value = view.get_material_properties().cpu().clone()
                value[ids] = nominal['material_properties'][ids]
                value[ids, ..., :2] *= friction.reshape((len(ids),)+(1,)*(value.ndim-1))
                view.set_material_properties(value, ids)
                expected['material_properties'] = value
            for field, value in expected.items():
                actual = getattr(view, 'get_'+field)().cpu()
                # Tablet inertias can be far smaller than 1e-7 kg m^2.
                tolerance = 1e-12 if field == 'inertias' else 1e-7
                matches = (inertia_readback_matches(actual[ids], value[ids]) if field == 'inertias'
                           else torch.allclose(actual[ids], value[ids], atol=tolerance, rtol=1e-5))
                if not matches:
                    difference = (actual[ids]-value[ids]).abs()
                    index = int(difference.reshape(len(ids), -1).amax(1).argmax())
                    raise RuntimeError(f'Compound {name} {field} randomization readback mismatch: '
                        f'env={int(ids[index])}, max_abs={float(difference.max())}, '
                        f'expected={value[ids[index]].tolist()}, actual={actual[ids[index]].tolist()}')
            states = []
            for index, (shift, yaw, turn, pivot) in poses.items():
                state = nominal['root_state'][index].clone()
                state[:3] = torch.as_tensor(turn.apply(state[:3].numpy()-pivot)+pivot+shift)
                state[:3] += env.scene.env_origins[index].cpu()
                q = (turn*rotation(state[3:7])).as_quat()
                state[3:7] = torch.as_tensor(q[[3, 0, 1, 2]])
                state[7:10] = torch.as_tensor(turn.apply(state[7:10].numpy()))
                state[10:13] = torch.as_tensor(turn.apply(state[10:13].numpy()))
                states.append(state)
            if states:
                asset.write_root_state_to_sim(torch.stack(states).to(env.device),
                    env_ids=torch.tensor(list(poses), device=env.device))
        for j, index in enumerate(ids.tolist()):
            self.samples[index] = dict(mass_scale=float(scales[j]), friction_scale=float(friction[j]),
                position_offset_m=poses[index][0].tolist() if index in poses else [0., 0., 0.],
                yaw_offset_deg=poses[index][1] if index in poses else 0.)

    def metadata(self, env, index):
        bodies = {}
        total, nominal_total = 0., 0.
        for name, nominal in self.nominal.items():
            view = env.scene[name].root_physx_view
            current = {field: getattr(view, 'get_'+field)()[index].cpu()
                       for field in ('masses', 'inertias', 'coms', 'material_properties')}
            total += float(current['masses'].sum())
            nominal_total += float(nominal['masses'][index].sum())
            bodies[name] = {field: value.tolist() for field, value in current.items()}
            bodies[name].update(nominal_masses=nominal['masses'][index].tolist(),
                nominal_coms=nominal['coms'][index].tolist(),
                com_offset_m=(current['coms'][..., :3]-nominal['coms'][index, ..., :3]).tolist(),
                com_half_ranges_m=nominal['half'][index].tolist(),
                collision_bounds_m=nominal['bounds'][index].tolist())
        return dict(schema_version=1, settings=self.settings, sampled=self.samples[index],
            actual_mass_kg=total, nominal_mass_kg=nominal_total, bodies=bodies,
            com_frame='each_body_local', inertia_scaling='same assembly-wide scale as mass',
            pose_distribution='uniform XY/yaw conditioned on counter support')


def configure_compound_randomization(cfg, config):
    """Install only the requested compound reset event, after reset_scene."""
    from isaaclab.managers import EventTermCfg, ManagerTermBase
    from isaaclab.sim import get_current_stage
    from .com_geometry import collision_bounds_m
    settings = dict(mass=config.object_mass_randomization, mass_scale_range=config.compound_mass_scale_range,
        friction=config.object_friction_randomization, friction_scale_range=config.compound_friction_scale_range,
        com_mode=config.com_mode, com_range_m=config.com_range_m,
        com_size_fraction=config.com_size_fraction, com_max_offset_m=config.com_max_offset_m,
        position_range_m=config.compound_position_range_m, yaw_range_deg=config.compound_yaw_range_deg)
    if not (settings['mass'] or settings['friction'] or config.com_mode == 'geometry'
            or config.com_range_m or config.compound_position_range_m or config.compound_yaw_range_deg):
        return

    class RandomizeCompound(ManagerTermBase):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            geometry = env.cfg.object_geometry
            # Map geometry order into PhysX articulation link order explicitly.
            bounds = {}
            stage = get_current_stage()
            for j, name in enumerate(env.cfg.payload_body_names):
                asset = env.scene[name]
                paths = ([next(p for p in geometry.paths if p.rsplit('/', 1)[-1] == body)
                          for body in asset.body_names] if env.cfg.payload_articulation else [geometry.paths[j]])
                # Replicated environments have identical body-local collision
                # geometry; environment translation does not change these bounds.
                local_bounds = [collision_bounds_m(stage.GetPrimAtPath('/World/envs/env_0'+p)) for p in paths]
                values = [local_bounds for _ in range(env.num_envs)]
                bounds[name] = values if env.cfg.payload_articulation else [v[0] for v in values]
            self.randomizer = CompoundRandomizer(env, cfg.params['settings'], bounds)

        def __call__(self, env, env_ids, settings):
            self.randomizer(env, env_ids)

    cfg.compound_randomization = settings
    cfg.events.dr_compound = EventTermCfg(func=RandomizeCompound, mode='reset', params={'settings': settings})
