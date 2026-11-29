"""Construct catalog targets before the physics scene is initialized."""
import json
import hashlib
import math
from pathlib import Path
import numpy as np
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from .....assets.objects import object_usd_path
from .destination import DESTINATION_ASSET_NAMES
from .env_cfg import DestinationBox
from .progress import ObjectSpec
from .target_fit import container_fit_options


def spawn_net_target(prim_path, cfg, translation=None, orientation=None):
    import carb
    import omni.physx.bindings._physx as bindings
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdPhysics, PhysxSchema
    SimulationManager.enable_fabric(False)
    SimulationManager.set_broadphase_type('GPU')
    SimulationManager.enable_gpu_dynamics(flag=True)
    settings = carb.settings.get_settings()
    settings.set('/physics/cudaDevice', int(cfg.cloth_device.split(':')[-1]))
    for name in ('SETTING_UPDATE_TO_USD', 'SETTING_UPDATE_PARTICLES_TO_USD', 'SETTING_UPDATE_VELOCITIES_TO_USD'):
        settings.set(getattr(bindings, name), True)
    settings.set(bindings.SETTING_SUPPRESS_READBACK, False)
    root = sim.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation)
    stage = root.GetStage()
    scenes = [p.GetPath() for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        raise RuntimeError('Net target requires exactly one active physics scene')
    from pxr import Usd
    for prim in Usd.PrimRange(root):
        if prim.IsA(PhysxSchema.PhysxParticleSystem):
            PhysxSchema.PhysxParticleSystem(prim).CreateSimulationOwnerRel().SetTargets(scenes)
    return root


def spawn_dynamic_target(prim_path, cfg, translation=None, orientation=None):
    """Spawn a catalog container as a dynamic body: dynamic PhysX bodies cannot use triangle-mesh collision."""
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    root = sim.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation)
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).GetApproximationAttr().Set('convexDecomposition')
            decomposition = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
            decomposition.CreateMaxConvexHullsAttr().Set(16)
            decomposition.CreateVoxelResolutionAttr().Set(500000)
    return root


def compatible_container_targets(cfg, pool, *, with_report=False, container_success_mode='strict', pose_sampler=None):
    """Conservative payload fit and counter support, before creating PhysX objects."""
    from ..throw_object_robocasa.scenes import require_surface_support
    catalog = json.loads((Path(__file__).parents[4]/'assets/target_catalog.json').read_text())
    position = np.array([*cfg.destination_box.center[:2], cfg.criteria.table_height+.003])
    surface = getattr(cfg.scene, 'work_surface', None) or getattr(cfg.scene, 'table', None)
    eligible = []
    report = {'method': ('counter_footprint_only_center_overlap_v1' if container_success_mode == 'center_overlap' else 'bounding_box_orientation_certificates_and_counter_footprint_v2'),
              'container_success_mode': container_success_mode,
              'source_size_m': list(cfg.object_spec.size), 'source_radius_m': cfg.object_spec.radius,
              'margin_m': .001, 'candidates': {}}
    for asset_id in sorted(set(pool)):
        target = catalog[asset_id]
        row = {'kind': target['kind'], 'half_opening_m': target.get('half_size'),
               'depth_m': target.get('depth'), 'asset_sha256': target['asset_sha256'], 'eligible': False}
        report['candidates'][asset_id] = row
        options = container_fit_options(cfg.object_spec.size, target)
        row['fitting_oriented_sizes_m'] = options
        if not options and not (container_success_mode == 'center_overlap' and target['kind'] == 'container'):
            row['reason'] = 'not_container' if target['kind'] != 'container' else 'no_certified_orientation_fits_opening_and_depth'
            continue
        bounds = np.array(target['bounds'])+position
        if pose_sampler is not None:
            try:
                row['proposed_pose'] = pose_sampler(target)
            except ValueError as exc:
                row['reason'] = str(exc)
                continue
            row.update(eligible=True, reason='fits_randomized_counter_pose')
            eligible.append(asset_id)
            continue
        if surface is not None:
            try:
                require_surface_support(surface.init_state.pos, surface.spawn.size, bounds[0], bounds[1],
                                        'Catalog target', rotation=surface.init_state.rot)
            except ValueError as exc:
                row['reason'] = str(exc)
                continue
        row.update(eligible=True, reason='fits_counter_payload_fit_not_required' if container_success_mode == 'center_overlap' else 'fits_opening_and_counter')
        eligible.append(asset_id)
    if not eligible and not with_report:
        raise ValueError('No target in the pool fits this source object and counter; choose smaller source variants or larger targets')
    return (eligible, report) if with_report else eligible


def configure_catalog_target(cfg, asset_id, *, source_sphere_diameter=None, container_success_mode='strict', yaw_rad=None):
    from .task import ThrowContext
    from ....dynamic_mass_object.static_destination.throw_compound.task import CompoundThrowContext
    compound = issubclass(cfg.rewards.task_context.func, CompoundThrowContext)
    from ...dynamic_destination.throw_moving_target.env import MovingTargetContext
    if not issubclass(cfg.rewards.task_context.func, ThrowContext):
        raise ValueError('Catalog targets require the standard static ThrowObject task context')
    catalog = json.loads((Path(__file__).parents[4]/'assets/target_catalog.json').read_text())
    if asset_id not in catalog:
        raise ValueError(f'Unknown target asset: {asset_id}')
    target = catalog[asset_id]
    if compound and (target['kind'] != 'container' or target['physics'] != 'rigid'
                     or source_sphere_diameter is not None):
        raise ValueError('Compound catalog targets require a rigid container and the original assembly')
    if cfg.scene.num_envs != 1 and (target['kind'] != 'container' or target['physics'] != 'rigid'):
        raise ValueError('Parallel catalog targets require rigid containers')
    if np.linalg.norm(np.asarray(cfg.scene.robot.init_state.rot)[1:]) > 1e-6:
        raise ValueError('Catalog target planning currently requires world-aligned robot axes')
    if source_sphere_diameter is not None:
        d = source_sphere_diameter
        if not .015 <= d <= .08:
            raise ValueError('Source sphere diameter must be in [0.015, 0.08] m')
        cfg.object_spec = ObjectSpec(shape='sphere', size=(d, d, d), mass=.02)
        cfg.object_support_vertices = ()
        old = cfg.scene.manipulated_object.init_state.pos
        cfg.scene.manipulated_object = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object',
            init_state=RigidObjectCfg.InitialStateCfg(pos=(*old[:2], cfg.criteria.table_height+d/2+.002)),
            spawn=sim.SphereCfg(radius=d/2, mass_props=sim.MassPropertiesCfg(mass=.02),
                rigid_props=sim.RigidBodyPropertiesCfg(solver_position_iteration_count=16,
                    solver_velocity_iteration_count=4, max_depenetration_velocity=1., sleep_threshold=0.),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
                activate_contact_sensors=True,
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.95,.12,.03))))
        for name in list(vars(cfg.events)):
            if name.startswith('dr_') and 'manipulated_object' in name:
                setattr(cfg.events, name, None)
    radius = cfg.object_spec.radius
    limit = target['radius'] if target['kind'] == 'hole' else min(target['half_size'])
    if (target['kind'] == 'hole' and radius+.001 >= limit) or (
            target['kind'] == 'container' and container_success_mode != 'center_overlap' and (
                (source_sphere_diameter is None and not container_fit_options(cfg.object_spec.size, target))
                or (source_sphere_diameter is not None and radius+.001 >= limit))):
        raise ValueError(f'{asset_id}: source dimensions {cfg.object_spec.size} do not have a certified fit in the destination')
    # Separate coincident thin floor meshes from the counter contact surface.
    position = np.array([*cfg.destination_box.center[:2], cfg.criteria.table_height+.003])
    yaw = (-math.pi/2 if target['kind'] == 'hole' else 0.) if yaw_rad is None else float(yaw_rad)
    rotation = np.array([[math.cos(yaw),-math.sin(yaw),0.], [math.sin(yaw),math.cos(yaw),0.], [0.,0.,1.]])
    quat = (math.cos(yaw/2),0.,0.,math.sin(yaw/2))
    bounds = np.array(target['bounds'])
    corners = np.array([[x,y,z] for x in bounds[:,0] for y in bounds[:,1] for z in bounds[:,2]]) @ rotation.T+position
    surface = getattr(cfg.scene, 'work_surface', None) or getattr(cfg.scene, 'table', None)
    if surface is not None:
        from ..throw_object_robocasa.scenes import require_surface_support
        require_surface_support(surface.init_state.pos, surface.spawn.size, corners.min(0), corners.max(0),
                                'Catalog target', rotation=surface.init_state.rot)
    usd_path = object_usd_path(asset_id, collection='objects_new')
    if hashlib.sha256(Path(usd_path).read_bytes()).hexdigest() != target['asset_sha256']:
        raise ValueError('Target asset changed since its scoring geometry was audited')
    spawn = sim.UsdFileCfg(usd_path=usd_path)
    if target['physics'] == 'particle_cloth':
        cfg.planning_device = str(cfg.sim.device)
        cfg.sim.device = 'cpu'
        cfg.sim.use_fabric = False
        cfg.scene.replicate_physics = False
        spawn.func = spawn_net_target
        spawn.cloth_device = cfg.planning_device
    if getattr(cfg, 'target_motion', {}).get('drive') == 'velocity':
        # Driven by velocity each step: gravity-free, heavy, with convex (dynamic-legal) collision.
        spawn.rigid_props = sim.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=True,
            linear_damping=0., angular_damping=0., max_depenetration_velocity=1.)
        spawn.mass_props = sim.MassPropertiesCfg(mass=200.)
        spawn.collision_props = sim.CollisionPropertiesCfg(contact_offset=.002, rest_offset=0.)
        spawn.func = spawn_dynamic_target
    for name in DESTINATION_ASSET_NAMES:
        setattr(cfg.scene, name, None)
    cfg.scene.destination = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Destination', spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(position), rot=quat))
    cfg.collision_prims = tuple(n for n in cfg.collision_prims if n not in DESTINATION_ASSET_NAMES)
    center = rotation @ np.array(target['center'])+position
    axes = np.eye(3) if target['kind'] == 'container' else np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
    cfg.target_goal = {**target, 'success_mode': container_success_mode, 'asset_id': asset_id, 'asset_center': target['center'], 'center': center.tolist(),
                       'axes': (axes @ rotation.T).tolist(), 'position': position.tolist(), 'quaternion': quat}
    depth = target.get('depth', .1)
    cfg.destination_box = DestinationBox(center=tuple(center-np.array([0.,0.,depth/2])),
                                        size=(*[2*x for x in target.get('half_size', [.035,.035])],depth))
    # Conservative solid bounds are only for the ROBOT / held payload planner.
    # Free flight uses the actual opening and PhysX's authored concave surfaces.
    cfg.target_obstacles = {'catalog_target': {'dims': (bounds[1]-bounds[0]).tolist(),
        'pose': (position+rotation@bounds.mean(0)).tolist()+list(quat)}}
    cfg.containment_center_only = False
    cfg.target_asset_id = asset_id
    return target
