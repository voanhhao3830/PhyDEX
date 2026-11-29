"""Exercise assembly randomization on rigid and articulated PhysX-shaped buffers."""
import importlib.util
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from extdex_data_collection.autonomous.config import CollectionConfig

PATH = Path(__file__).resolve().parents[3]/'ExtrinsicDexterity/ExtrinsicDexterity/envs/compound_randomization.py'
spec = importlib.util.spec_from_file_location('compound_randomization_test', PATH)
implementation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(implementation)


def test_event_initializes_with_isaaclab_keyword_contract(monkeypatch):
    """ManagerBase instantiates class terms with cfg=, env= at simulation play."""
    class Base:
        def __init__(self, cfg, env):
            self.cfg, self.env = cfg, env
    monkeypatch.setitem(sys.modules, 'isaaclab.managers', NS(EventTermCfg=NS, ManagerTermBase=Base))
    monkeypatch.setitem(sys.modules, 'isaaclab.sim', NS(get_current_stage=lambda: NS(GetPrimAtPath=lambda p: p)))
    monkeypatch.setattr(implementation, '__package__', 'compound_test_package')
    monkeypatch.setitem(sys.modules, 'compound_test_package.com_geometry',
                        NS(collision_bounds_m=lambda p: [[-.01]*3, [.01]*3]))
    env, _ = setup()
    env.cfg.object_geometry.paths = ['/Object/shell', '/Object/fill']
    env.cfg.payload_articulation = False
    env.cfg.events = NS()
    config = CollectionConfig.load(Path(__file__).resolve().parents[2] /
                                  'configs/autonomous/collection.yaml', object='dynamic/cube')
    implementation.configure_compound_randomization(env.cfg, config)
    term_cfg = env.cfg.events.dr_compound
    term = term_cfg.func(cfg=term_cfg, env=env)
    term(env, [0], **term_cfg.params)
    assert .5 <= term.randomizer.samples[0]['mass_scale'] <= 1.5


class View:
    def __init__(self, masses, articulated=False):
        self.masses = torch.tensor(masses).repeat(3, 1)
        shape = (3, len(masses)) if articulated else (3,)
        self.inertias = torch.diag(torch.tensor([.001, .002, .003])).flatten().repeat(*shape, 1)
        self.coms = torch.tensor([0., 0., 0., 0., 0., 0., 1.]).repeat(*shape, 1)
        self.material_properties = torch.tensor([[[.5, .4, .1], [.6, .3, .2]]]).repeat(3, 1, 1)

    def __getattr__(self, method):
        verb, field = method.split('_', 1)
        if verb == 'get':
            return lambda: getattr(self, field).clone()
        if verb != 'set':
            raise AttributeError(method)
        def write(value, ids):
            getattr(self, field)[ids] = value[ids]
            if field == 'inertias':
                self.coms[ids, ..., :3] += .01  # must be restored after inertia writes
        return write


class Asset:
    def __init__(self, masses, x=0., articulated=False):
        self.root_physx_view = View(masses, articulated)
        state = torch.tensor([x, 0., .05, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]).repeat(3, 1)
        self.data = NS(default_root_state=state, root_state_w=state.clone())

    def write_root_state_to_sim(self, state, env_ids):
        self.data.root_state_w[env_ids] = state


class Scene(dict):
    env_origins = torch.tensor([[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]])


def setup(articulated=False, seed=713, **overrides):
    scene = Scene(shell=Asset([.1, .02] if articulated else [.1], articulated=articulated),
                  robot=Asset([10.]), target=Asset([1.]))
    if not articulated:
        scene['fill'] = Asset([.02], .03)
    names = ('shell',) if articulated else ('shell', 'fill')
    geometry = NS(vertices=[np.array(list(product((-.01, .01), repeat=3)))]*2,
                  rotations=[(1., 0., 0., 0.)]*2, positions=[(0., 0., 0.), (.03, 0., 0.)])
    surface = NS(init_state=NS(pos=(0., 0., 0.), rot=(1., 0., 0., 0.)), spawn=NS(size=(1., 1., .1)))
    env = NS(scene=scene, num_envs=3, device='cpu', cfg=NS(seed=seed, payload_body_names=names,
             object_geometry=geometry, scene=NS(work_surface=surface)))
    bounds = {n: torch.tensor([[-.01]*3, [.01]*3]).repeat(*scene[n].root_physx_view.coms.shape[:-1], 1, 1)
              for n in names}
    settings = dict(mass=True, mass_scale_range=(.5, 1.5), friction=True, friction_scale_range=(.8, 1.2),
        com_mode='geometry', com_range_m=0., com_size_fraction=.15, com_max_offset_m=.015,
        position_range_m=.02, yaw_range_deg=15.)
    settings.update(overrides)
    return env, implementation.CompoundRandomizer(env, settings, bounds)


@pytest.mark.parametrize('articulated', [False, True])
def test_repeated_partial_resets_preserve_ratios_bounds_and_unselected_entities(articulated):
    env, randomizer = setup(articulated)
    before = {n: {f: getattr(a.root_physx_view, f).clone() for f in
                  ('masses', 'inertias', 'coms', 'material_properties')} for n, a in env.scene.items()}
    global_rng = torch.get_rng_state().clone()
    for _ in range(30):
        randomizer(env, [0, 2])
        for name in randomizer.names:
            view = env.scene[name].root_physx_view
            scale = view.masses / before[name]['masses']
            assert .5 <= float(scale.min()) <= float(scale.max()) <= 1.5
            for i in (0, 2):
                torch.testing.assert_close(scale[i], torch.full_like(scale[i], randomizer.samples[i]['mass_scale']))
                torch.testing.assert_close(view.inertias[i], before[name]['inertias'][i]*scale[i, 0])
            assert view.coms[..., :3].abs().max() <= .00300001
            assert torch.equal(view.material_properties[..., 2], before[name]['material_properties'][..., 2])
            for f, original in before[name].items():
                assert torch.equal(getattr(view, f)[1], original[1])
        for name in ('robot', 'target'):
            for f, original in before[name].items():
                assert torch.equal(getattr(env.scene[name].root_physx_view, f), original)
    assert torch.equal(global_rng, torch.get_rng_state())
    metadata = randomizer.metadata(env, 0)
    assert metadata['actual_mass_kg'] == pytest.approx(.12*metadata['sampled']['mass_scale'])
    assert metadata['nominal_mass_kg'] == pytest.approx(.12)


@pytest.mark.parametrize('span,yaw', [(.02, 15.), (.10, 180.)])
def test_pose_preserves_relative_parts_and_applies_environment_origins_without_drift(span, yaw):
    env, randomizer = setup(position_range_m=span, yaw_range_deg=yaw)
    for _ in range(10):
        randomizer(env, None)
        for i in range(3):
            shell, fill = [env.scene[n].data.root_state_w[i] for n in ('shell', 'fill')]
            relative = implementation.rotation(shell[3:7]).inv().apply((fill[:3]-shell[:3]).numpy())
            np.testing.assert_allclose(relative, [.03, 0., 0.], atol=4e-7)
            offset = shell[:3]-env.scene.env_origins[i]-env.scene['shell'].data.default_root_state[i, :3]
            assert offset[:2].abs().max() <= span+1e-6 and abs(float(offset[2])) < 1e-7
            assert abs(randomizer.samples[i]['yaw_offset_deg']) <= yaw


def test_reproducible_and_independent_groups():
    a, b = setup(), setup()
    c = setup(friction=False, position_range_m=0., yaw_range_deg=0.)
    for _ in range(3):
        for env, term in (a, b, c):
            term(env, None)
        assert a[1].samples == b[1].samples
        for name in a[1].names:
            for field in ('masses', 'inertias', 'coms'):
                assert torch.equal(getattr(a[0].scene[name].root_physx_view, field),
                                   getattr(c[0].scene[name].root_physx_view, field))


def test_rejects_unsupported_placement_and_ignored_physics_write():
    env, term = setup()
    term.surface.spawn.size = (.001, .001, .1)
    with pytest.raises(ValueError, match='supported compound placement'):
        term(env, [0])
    env, term = setup(mass_scale_range=(1.5, 1.5))
    env.scene['fill'].root_physx_view.set_masses = lambda *args: None
    with pytest.raises(RuntimeError, match='readback mismatch'):
        term(env, [0])
    env, term = setup(mass_scale_range=(1.5, 1.5))
    view = env.scene['fill'].root_physx_view
    view.inertias *= 1e-6
    term.nominal['fill']['inertias'] = view.inertias.clone()
    view.set_inertias = lambda *args: None
    with pytest.raises(RuntimeError, match='inertias randomization readback mismatch'):
        term(env, [0])


def test_geometry_limits_thin_bodies_and_near_boundary_com():
    bounds = torch.tensor([[[-.1, -.2, -.001], [.1, .2, .001]]])
    half = implementation.com_half_ranges(bounds, torch.tensor([[.099, 0., 0.]]), .15, .015)
    torch.testing.assert_close(half, torch.tensor([[.0008, .015, .0003]]))
    with pytest.raises(ValueError, match='strictly inside'):
        implementation.com_half_ranges(bounds, torch.tensor([[.2, 0., 0.]]), .15, .015)


@pytest.mark.parametrize('name', ['cube', 'tablets', 'tennis', 'scissors', 'lighter', 'stapler'])
def test_compound_configs_enable_requested_physics_without_absolute_mass_override(name):
    path = Path(__file__).resolve().parents[2]/'configs/autonomous/collection.yaml'
    cfg = CollectionConfig.load(path, object=f"dynamic/{name}")
    assert cfg.object_mass_randomization and cfg.object_friction_randomization
    assert not cfg.randomize_conditions and not cfg.lerobot_only
    assert cfg.com_mode == 'geometry'
    assert cfg.compound_mass_scale_range == [.5, 1.5]
    assert cfg.compound_position_range_m == .10 and cfg.compound_yaw_range_deg == 180.


@pytest.mark.parametrize('kwargs', [dict(compound_mass_scale_range=[0, 1]),
    dict(compound_friction_scale_range=[1.2, .8]), dict(compound_position_range_m=-1),
    dict(compound_yaw_range_deg=float('nan'))])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        CollectionConfig(**kwargs)


def test_inertia_readback_uses_each_body_scale_without_masking_tablet_errors():
    expected = torch.tensor([[1e-5, 0., 0., 0., 8e-5, 0., 0., 0., 8e-5],
                             [1e-9, 0., 0., 0., 2e-9, 0., 0., 0., 2e-9]])
    rounded = expected.clone()
    rounded[0, 1] = rounded[0, 3] = 2e-11
    assert implementation.inertia_readback_matches(rounded, expected)
    rounded[1, 0] += 1e-11
    assert not implementation.inertia_readback_matches(rounded, expected)
    rounded = expected.clone(); rounded[0] *= 1.001
    assert not implementation.inertia_readback_matches(rounded, expected)


def test_compound_pose_rejects_clutter_overlap_and_out_of_reach_positions():
    env, randomizer = setup(position_range_m=.1, yaw_range_deg=180.)
    randomizer.pickup_constraints = dict(robot_position=[-.3,0.,0.],
        forward_range_m=[.25,.35], lateral_range_m=[-.1,.1], maximum_xy_radius_m=.4,
        minimum_gap_m=.02, obstacles_xy=[[[.015,-.03],[.10,.03]]])
    for _ in range(30):
        shift, yaw, turn, pivot = randomizer.sample_pose(0)
        anchor = randomizer.nominal['shell']['root_state'][0,:3].numpy()
        points = turn.apply(randomizer.local_points)+anchor+shift
        assert .25 <= anchor[0]+shift[0]+.3 <= .35
        low,high=points[:,:2].min(0),points[:,:2].max(0)
        obstacle=np.array(randomizer.pickup_constraints['obstacles_xy'][0])
        assert np.linalg.norm(np.maximum(0,np.maximum(low-obstacle[1],obstacle[0]-high))) >= .02


def test_rotated_ball_does_not_inflate_compound_footprint():
    from scipy.spatial.transform import Rotation
    radius=.0335
    # This is the tennis asset's authored ball orientation. A rotated cube
    # overestimates its radius and can make a supported clutter layout impossible.
    rot=Rotation.from_euler('xyz',[30,25,-20],degrees=True)
    cube=np.array(list(product((-radius,radius),repeat=3)))
    assert np.abs(rot.apply(cube)).max() > radius*1.3
    centers=np.array([[.1,.2,.3]])
    points=implementation.sphere_support_points(centers,[radius])
    np.testing.assert_allclose(points.min(0),centers[0]-radius)
    np.testing.assert_allclose(points.max(0),centers[0]+radius)


def test_compound_randomizer_keeps_ball_as_sphere():
    env,settings=setup()
    env.cfg.object_geometry.sphere_radii=[None,.01]
    env.cfg.object_geometry.rotations[1]=(.5,.5,.5,.5)
    bounds={name:[[[-.1]*3,[.1]*3] for _ in range(3)] for name in env.cfg.payload_body_names}
    randomizer=implementation.CompoundRandomizer(env,settings.settings,bounds)
    assert randomizer.sphere_radii==[.01]
    np.testing.assert_allclose(randomizer.sphere_centers,[[.03,0,0]])
    assert randomizer.local_points.shape==(8,3)


def test_tennis_pose_fits_without_rotated_cube_clearance():
    """A ball inside its tube must not make that supported tube impossible to place."""
    r=object.__new__(implementation.CompoundRandomizer)
    r.names=('shell',)
    r.nominal={'shell':{'root_state':torch.tensor([[0.,0.,.04,1.,0.,0.,0.]])}}
    r.local_points=np.array(list(product((-.0795,.0795),(-.0367,.0367),(-.0367,.0367))))
    r.sphere_radii=[.0335];r.sphere_centers=np.array([[0.,0.,0.]])
    r.surface=NS(init_state=NS(pos=(0.,0.,0.),rot=(1.,0.,0.,0.)),spawn=NS(size=(.3,.12,.01)))
    r.settings={'position_range_m':0.,'yaw_range_deg':0.}
    r.pickup_constraints=dict(robot_position=[-.3,0,0],forward_range_m=[.2,.4],
        lateral_range_m=[-.1,.1],maximum_xy_radius_m=.5,obstacles_xy=[],minimum_gap_m=.1)
    r.uniform=lambda key,shape,low,high:torch.zeros(shape)
    shift,yaw,_,_=r.sample_pose(0)
    np.testing.assert_array_equal(shift,[0.,0.,0.])
    assert yaw==0.


def test_episode_pose_randomization_preserves_extra_edge_clearance():
    env, randomizer = setup(position_range_m=.1, yaw_range_deg=180.)
    randomizer.pickup_constraints = dict(robot_position=[0.,0.,0.],
        forward_range_m=[.1,.5], lateral_range_m=[-.3,.3], maximum_xy_radius_m=.6,
        minimum_gap_m=.02, obstacles_xy=[], table_margin_m=.15)
    randomizer.nominal['shell']['root_state'][0,0] = .30
    randomizer.surface.spawn.size = (1., 1., .02)
    for _ in range(30):
        shift, yaw, turn, pivot = randomizer.sample_pose(0)
        anchor = randomizer.nominal['shell']['root_state'][0,:3].numpy()
        points = turn.apply(randomizer.local_points)+anchor+shift
        local = points-np.asarray(randomizer.surface.init_state.pos)
        assert (np.abs(local[:,:2]) <= .5-.15+1e-8).all()
