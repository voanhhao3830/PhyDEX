"""Target identity, language, geometry and physical success regressions."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from extdex_data_collection.autonomous.objects.targets import select_target, target_catalog, episode_task, source_identity, readable_source
from extdex_data_collection.autonomous.objects.target_goal import HoleFlight, target_error

ROOT = Path(__file__).resolve().parents[3]/'ExtrinsicDexterity/ExtrinsicDexterity/suites/uniform_object/static_destination/throw_object'


def load(name):
    spec = importlib.util.spec_from_file_location('catalog_test_'+name, ROOT/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


progress = load('progress')
TargetGoalMonitor = load('target_goal').TargetGoalMonitor


def test_long_flat_object_fits_rectangle_but_wrong_pose_and_edge_do_not():
    xs = np.linspace(-.2, .2, 161)
    x, y = np.meshgrid(xs, xs)
    distances = np.maximum(0., np.minimum(.15-abs(x), .10-abs(y)))
    container = dict(kind='container', center=[0., 0., 0.], half_size=[.15, .1], depth=.06,
        axes=np.eye(3).tolist(), opening=dict(origin=[-.2, -.2], spacing=[.0025, .0025],
            distance_unit=.0001, distances=np.floor(distances/.0001).astype(int).tolist()))
    spec = progress.ObjectSpec(shape='cuboid', size=(.24, .12, .02))
    monitor = TargetGoalMonitor(container, 1, 'cpu')
    half = torch.tensor([[.12, .06, .01]])
    assert monitor.fits_opening(torch.zeros((1, 3)), half, spec)[0]
    assert not monitor.fits_opening(torch.zeros((1, 3)), half[:, [1, 0, 2]], spec)[0]
    assert not monitor.fits_opening(torch.tensor([[.06, 0., 0.]]), half, spec)[0]
    fit = load('target_fit').container_fit_options
    assert fit(spec.size, container)
    assert not fit((.4, .3, .2), container)


def test_full_depth_filter_rejects_upright_only_and_protruding_objects():
    fit = load('target_fit').container_fit_options
    container = dict(kind='container', half_size=[.12, .09], depth=.17)
    # Legacy selection allowed this book only upright, protruding above the rim.
    assert fit((.30, .20, .035), container, margin=.005)
    assert not fit((.30, .20, .035), container, margin=.005, mode='flat_full_depth_v2')
    shallow = dict(kind='container', half_size=[.15, .12], depth=.03)
    assert fit((.20, .15, .04), shallow, margin=.005)
    assert not fit((.20, .15, .04), shallow, margin=.005, mode='flat_full_depth_v2')
    assert fit((.20, .15, .02), shallow, margin=.005, mode='flat_full_depth_v2')


def test_catalog_full_depth_filter_excludes_large_book_and_tiny_cereal_goal():
    fit = load('target_fit').container_fit_options
    catalog = target_catalog()
    options = dict(margin=.005, mode='flat_full_depth_v2')
    assert not any(fit((.303904563, .205259606, .034827758), target, **options)
                   for target in catalog.values())
    assert fit((.161533505, .214960754, .053236205), catalog['target_object/basket/basket036'], **options)
    assert not fit((.031848427, .116179116, .16), catalog['target_object/037_box/base0'], **options)
    assert fit((.031848427, .116179116, .16), catalog['target_object/042_wooden_box/base0'], **options)


def goal(kind='hole'):
    return dict(kind=kind, center=[0.,0.,0.], axes=np.eye(3).tolist(), radius=.035,
                thickness=.008, score=50, half_size=[.10,.10], depth=.10)


def update(monitor, pos, detached=True, velocity=None):
    return monitor.update(torch.tensor([pos], dtype=torch.float32), torch.eye(3)[None],
        progress.ObjectSpec(size=(.03,.03,.03)), torch.zeros((1,6)) if velocity is None else velocity,
        torch.tensor([detached]))


def test_seeded_cycles_cover_all_targets_and_ignore_worker_order():
    pool = list(target_catalog())
    sequence = [select_target(pool, 712, i) for i in range(42)]
    assert len(pool) == 21 and set(sequence[:21]) == set(pool) == set(sequence[21:])
    assert sequence == [select_target(list(reversed(pool)), 712, i) for i in range(42)]
    assert sequence != [select_target(pool, 713, i) for i in range(42)]


def test_instructions_match_actual_source_target_and_hole():
    catalog = target_catalog()
    box = episode_task('rigid_object/can/base0', 'can', 'target_object/042_wooden_box/base0',
                       catalog['target_object/042_wooden_box/base0'])
    assert box['task_prompt'] == 'Pick up the can and throw it into the wooden box.'
    board = episode_task('primitive/red_ball','red ball','target_object/bean_bag_target_toss/base0',
                         catalog['target_object/bean_bag_target_toss/base0'])
    assert 'top hole marked 50' in board['task_prompt'] and board['required_score'] == 50


@pytest.mark.parametrize('path,shape,identity,name', [
    ('/assets/objects_new/rigid_object/can/base0/object.usd', 'cuboid', 'rigid_object/can/base0', 'can'),
    ('/assets/objects/bottle/bottle-3.usd', 'cuboid', 'objects/bottle/bottle-3', 'bottle'),
    ('/custom/toy_block.usda', 'cuboid', 'asset/toy_block', 'toy block'),
    ('', 'sphere', 'primitive/sphere', 'sphere'),
])
def test_source_identity_is_derived_from_spawned_asset(path,shape,identity,name):
    assert source_identity(path,shape) == identity
    assert readable_source(identity) == name


def test_full_fast_passage_and_not_just_center_crossing():
    m = TargetGoalMonitor(goal(), 1, 'cpu')
    update(m, [0.,0.,.1]); update(m, [0.,0.,-.005])
    assert not m.passed.item()
    update(m, [0.,0.,-.1]); assert m.passed.item()
    m.reset(); update(m, [0.,0.,.1]); update(m, [0.,0.,-.1])
    assert m.passed.item() and m.crossed_score.item() == 50


@pytest.mark.parametrize('start,end,detached', [
    ([.03,0.,.1],[.03,0.,-.1],True),  # rim clipping by the full sphere
    ([0.,-.133,.1],[0.,-.133,-.1],True),  # another hole
    ([0.,0.,-.1],[0.,0.,.1],True),  # backwards
    ([0.,0.,.1],[0.,0.,-.1],False),  # carried through
    ([0.,0.,0.],[0.,0.,-.1],True),  # starts inside the slab
])
def test_invalid_hole_events_never_pass(start,end,detached):
    m = TargetGoalMonitor(goal(),1,'cpu')
    update(m,start,detached); update(m,end,detached)
    assert not m.passed.item()


def test_container_requires_entry_full_footprint_and_quiet_retention():
    m = TargetGoalMonitor(goal('container'),1,'cpu')
    assert not update(m,[0.,0.,-.085])[0].item()  # initialized already inside
    update(m,[0.,0.,.1]); update(m,[0.,0.,-.02])
    assert update(m,[0.,0.,-.085])[0].item()
    assert not update(m,[.09,0.,-.085])[0].item()  # centre fits but sphere overhangs
    assert not update(m,[0.,0.,-.085],velocity=torch.tensor([[1.,0.,0.,0.,0.,0.]]))[0].item()


def test_measured_wooden_opening_accepts_settled_corner_but_rejects_outside():
    g = dict(target_catalog()['target_object/042_wooden_box/base0'])
    g['asset_center'] = g['center']
    g['center'] = [0.,0.,0.]
    g['axes'] = np.eye(3).tolist()
    m = TargetGoalMonitor(g,1,'cpu')
    update(m,[0.,0.,.1]); update(m,[0.,0.,-.02])
    # Actual settled point from the simulator's wooden-box corner regression.
    assert update(m,[.11324486,-.07938279,-.09761338])[0].item()
    assert not update(m,[.16,-.07938279,-.09761338])[0].item()
    assert not update(m,[.11324486,-.07938279,-.20])[0].item()


def test_opening_distance_map_rejects_corner_cutting_during_entry():
    g = dict(target_catalog()['target_object/042_wooden_box/base0'])
    g.update(asset_center=g['center'], center=[0.,0.,0.], axes=np.eye(3).tolist())
    m = TargetGoalMonitor(g,1,'cpu')
    update(m,[.15,.10,.1]); update(m,[.15,.10,-.02])
    assert not m.entered.item()


def test_rotated_opening_has_identical_scoring():
    g = goal(); g['axes']=[[0.,-1.,0.],[0.,0.,1.],[-1.,0.,0.]]; g['center']=[1.,2.,3.]
    m = TargetGoalMonitor(g,1,'cpu')
    update(m,[.9,2.,3.]); update(m,[1.1,2.,3.]); assert m.passed.item()


def test_target_error_uses_board_vertical_axis():
    state = np.zeros(13); state[:3]=[0.,0.,1.]; state[7:10]=[1.,0.,0.]
    axes=np.array([[0.,1.,0.],[0.,0.,1.],[-1.,0.,0.]])
    error=target_error(state,[.2,0.,.8],axes)
    assert np.allclose(error,[0.,.2-.5*9.81*.2**2])


def test_hole_optimizer_checks_payload_over_full_thickness():
    h=HoleFlight(torch.zeros(3,dtype=torch.float64), torch.tensor([[0.,1.,0.],[0.,0.,1.],[-1.,0.,0.]],dtype=torch.float64),.035,.008,.015)
    p=torch.tensor([-.2,0.,-.1962],dtype=torch.float64)
    v=torch.tensor([1.,0.,1.962],dtype=torch.float64)
    g=torch.tensor([0.,0.,-9.81],dtype=torch.float64)
    assert h.constraints(p,v,torch.tensor(.2),g).min() >= 0
    assert h.constraints(p+torch.tensor([0.,.03,0.]),v,torch.tensor(.2),g).min() < 0


def test_relaxed_container_accepts_oversize_without_entry_certificate():
    g = dict(goal('container'), success_mode='center_overlap')
    m = TargetGoalMonitor(g, 1, 'cpu')
    spec = progress.ObjectSpec(shape='cuboid', size=(.30,.30,.20))
    position = torch.tensor([[0.,0.,.08]])  # center above rim, body overlaps cavity
    rotation = torch.eye(3)[None]
    velocity = torch.zeros((1,6))
    inside, _ = m.update(position, rotation, spec, velocity, torch.tensor([True]))
    assert inside.item()  # first observed pose; no certified rim crossing required
    strict = TargetGoalMonitor(goal('container'),1,'cpu')
    assert not strict.update(position, rotation, spec, velocity, torch.tensor([True]))[0].item()
    p = progress.ThrowProgress(1,'cpu',1/240)
    p.lifted[:] = True
    for _ in range(p.release_steps+p.containment_steps-2):
        p.update(position, spec.half_extents(rotation), torch.zeros(3), torch.ones(3),
                 torch.zeros((1,2),dtype=torch.bool), torch.tensor([False]),
                 torch.tensor([False]), torch.tensor([False]), goal_inside=inside)
    assert not p.success.item()
    p.update(position, spec.half_extents(rotation), torch.zeros(3), torch.ones(3),
             torch.zeros((1,2),dtype=torch.bool), torch.tensor([False]),
             torch.tensor([False]), torch.tensor([False]), goal_inside=inside)
    assert p.success.item()


@pytest.mark.parametrize('position,detached,velocity', [
    ([.12,0.,0.],True,[0.]*6),  # center outside opening, despite large body overlap
    ([0.,0.,.20],True,[0.]*6),  # hovering above rim
    ([0.,0.,-.12],True,[0.]*6), # center below cavity floor
    ([0.,0.,.08],False,[0.]*6), # still carried
    ([0.,0.,.08],True,[.2,0.,0.,0.,0.,0.]), # not settled
])
def test_relaxed_container_rejects_outside_hovering_carried_and_moving(position,detached,velocity):
    m=TargetGoalMonitor(dict(goal('container'),success_mode='center_overlap'),1,'cpu')
    spec=progress.ObjectSpec(shape='cuboid',size=(.30,.30,.20))
    inside,_=m.update(torch.tensor([position]),torch.eye(3)[None],spec,
                      torch.tensor([velocity]),torch.tensor([detached]))
    assert not inside.item()


def test_relaxed_opening_map_tests_center_not_bounding_box():
    g=dict(target_catalog()['target_object/042_wooden_box/base0'])
    g.update(asset_center=g['center'],center=[0.,0.,0.],axes=np.eye(3).tolist(),success_mode='center_overlap')
    m=TargetGoalMonitor(g,1,'cpu')
    spec=progress.ObjectSpec(shape='cuboid',size=(.5,.5,.2))
    assert m.update(torch.tensor([[0.,0.,.05]]),torch.eye(3)[None],spec,torch.zeros((1,6)),torch.tensor([True]))[0].item()
    assert not m.update(torch.tensor([[.5,0.,.05]]),torch.eye(3)[None],spec,torch.zeros((1,6)),torch.tensor([True]))[0].item()
