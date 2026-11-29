"""Run the compound task's actual update with two moving-body state buffers."""
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]/'ExtrinsicDexterity/ExtrinsicDexterity/suites'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def implementation(monkeypatch):
    for name in ('_scoring_test', '_scoring_test.uniform_object', '_scoring_test.uniform_object.static_destination', '_scoring_test.uniform_object.static_destination.throw_object', '_scoring_test.dynamic_mass_object', '_scoring_test.dynamic_mass_object.static_destination', '_scoring_test.dynamic_mass_object.static_destination.throw_compound'):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, '_scoring_test.uniform_object.static_destination.throw_object.task', NS(ThrowContext=object))
    monkeypatch.setitem(sys.modules, 'isaaclab.utils.math',
                        NS(matrix_from_quat=lambda q: torch.eye(3).expand(*q.shape[:-1], 3, 3)))
    task = load('_scoring_test.dynamic_mass_object.static_destination.throw_compound.task', ROOT/'dynamic_mass_object/static_destination/throw_compound/task.py')
    progress = load('_compound_test_progress', ROOT/'uniform_object/static_destination/throw_object/progress.py')
    goal = load('_compound_test_goal', ROOT/'uniform_object/static_destination/throw_object/target_goal.py')
    return task, progress, goal


def setup(implementation, mode, *, x=0., z=.08, speed=0., lifted=True):
    task, progress, goal = implementation
    ctx = task.CompoundThrowContext.__new__(task.CompoundThrowContext)
    ctx.spec = progress.ObjectSpec(shape='cuboid', size=(.30, .30, .20))
    ctx.geometry = NS(sphere_radii=[None, None], paths=['/shell', '/content'])
    ctx.articulated = False
    ctx.cavity = None
    ctx.vertices = [torch.tensor([[a, b, c] for a in (-.075, .075)
                                 for b in (-.15, .15) for c in (-.10, .10)])]*2
    state = torch.zeros((1, 2, 13))
    state[0, :, 0] = torch.tensor([x-.075, x+.075])
    state[..., 2] = z
    state[..., 3] = 1.
    state[..., 7] = speed
    ctx.states = lambda: state
    ctx.sensors = [NS(robot_filter_count=2, data=NS(
        contact_pos_w=torch.full((1, 1, 3, 3), float('nan')),
        force_matrix_w=torch.zeros((1, 1, 3, 3))))]*2
    ctx.progress = progress.ThrowProgress(1, 'cpu', 1/240,
                                        progress.ThrowCriteria(table_height=-2.))
    ctx.progress.lifted[:] = lifted
    ctx.destination_volume = lambda: (torch.tensor([0., 0., -.05]), torch.tensor([.2, .2, .1]))
    ctx.out_of_bounds = lambda p: torch.zeros(1, dtype=torch.bool)
    ctx.goal_frame = lambda p, v: (p, v)
    ctx.last_step = -1
    ctx.target_goal = goal.TargetGoalMonitor(dict(kind='container', success_mode=mode,
        center=[0., 0., 0.], axes=torch.eye(3).tolist(), half_size=[.1, .1], depth=.1), 1, 'cpu')
    env = NS(common_step_counter=0, scene=NS(env_origins=torch.zeros((1, 3))))
    return ctx, env


@pytest.mark.parametrize('case,expected', [({}, True), ({'x': .12}, False),
    ({'z': .2}, False), ({'z': -.2}, False), ({'speed': .2}, False), ({'lifted': False}, False)])
def test_compound_center_overlap_matches_rigid_monitor(implementation, case, expected):
    ctx, env = setup(implementation, 'center_overlap', **case)
    ctx.update(env)
    position = torch.tensor([[case.get('x', 0.), 0., case.get('z', .08)]])
    velocity = torch.tensor([[case.get('speed', 0.), 0., 0., 0., 0., 0.]])
    rigid, _ = ctx.target_goal.update(position, torch.eye(3)[None], ctx.spec,
                                     velocity, torch.tensor([case.get('lifted', True)]))
    assert ctx.progress.inside.item() == rigid.item() == expected


@pytest.mark.parametrize('mode,expected', [('strict', False), ('center_overlap', True)])
def test_protruding_compound_requires_release_and_dwell(implementation, mode, expected):
    ctx, env = setup(implementation, mode)
    for step in range(130):
        env.common_step_counter = step
        ctx.update(env)
        if step < 100:
            assert not ctx.progress.success.item()
    assert ctx.progress.success.item() == expected


@pytest.mark.parametrize('relative_speed,expected', [(0., True), (.2, False)])
def test_moving_compound_scores_relative_position_and_speed(implementation, relative_speed, expected):
    ctx, env = setup(implementation, 'center_overlap', x=.3, speed=.4+relative_speed)
    shift = torch.tensor([[.3, 0., 0.]])
    velocity = torch.tensor([[.4, 0., 0., 0., 0., 0.]])
    ctx.goal_frame = lambda p, v: (p-shift, v-velocity)
    ctx.destination_volume = lambda: (torch.tensor([[.3, 0., -.05]]), torch.tensor([.2, .2, .1]))
    for step in range(130):
        env.common_step_counter = step
        ctx.update(env)
    assert ctx.progress.success.item() == expected


def test_restart_request_is_pid_scoped_and_consumed(monkeypatch, tmp_path):
    import json
    import os
    from extdex_data_collection.autonomous.runtime.lifecycle import requested_exit_code
    monkeypatch.setenv('EXTDEX_KIT_RUNTIME', str(tmp_path))
    request = tmp_path/'restart.json'
    assert requested_exit_code(0) == 0
    request.write_text(json.dumps({'pid': -1}))
    assert requested_exit_code(0) == 0 and request.exists()
    request.write_text(json.dumps({'pid': os.getpid()}))
    assert requested_exit_code(0) == 75 and not request.exists()
    assert requested_exit_code(0) == 0
