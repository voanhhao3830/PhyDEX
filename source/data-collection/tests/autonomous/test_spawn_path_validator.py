"""Exercise dense path rejection without importing Isaac Sim."""
import ast
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@dataclass
class Geometry:
    model: object
    kind: int
    pair_chunk: int = 1024

    def clearance(self, q):
        values = q.new_ones((len(q), 2))
        # The collision is between samples of the coarse rejection pass.
        values[(q[:, 0]-.07).abs() < .0001, self.kind] = -.001
        return values


@pytest.mark.parametrize('kind,reason', [(0, 'world'), (1, 'self')])
def test_dense_check_catches_collision_missed_by_coarse_samples(kind, reason):
    source = Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/grasping/spawn_gate.py'
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == 'SpawnPathValidator')
    namespace = dict(replace=replace, torch=torch, MotionFailure=RuntimeError)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    geometry = Geometry(SimpleNamespace(reference_joint_positions=torch.zeros(6)), kind)
    validator = namespace['SpawnPathValidator'](geometry, torch.tensor([[-1., 1.]]*6))
    q = torch.zeros((101, 6)); q[:, 0] = torch.linspace(0, 1, 101)
    with pytest.raises(RuntimeError, match=reason):
        validator.validate(q)
    q[:, 0] = 0
    validator.validate(q)
    q[9, 0] = float('nan')
    with pytest.raises(RuntimeError, match='nonfinite'):
        validator.validate(q)


def test_pickup_gate_does_not_replace_throw_planner_validation(tmp_path):
    """An open-finger pickup cover must not leak into post-grasp throw planning."""
    source = Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/collection/parallel.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'ParallelThrowingCollector')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'motion_planner')
    original = lambda positions: 'original throw validation'
    planner = SimpleNamespace(validate=original)
    namespace = dict(IKMotion=lambda *args: planner, HybridMotion=None)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    collector = SimpleNamespace(config=SimpleNamespace(motion_source='ik'), robot=None, ctx=None,
        directory=tmp_path, env=SimpleNamespace(step_dt=1/240),
        spawn_gate=SimpleNamespace(validator=SimpleNamespace(validate=lambda q: 'pickup cover')))
    result = namespace['motion_planner'](collector, 0, None, True)
    assert result.validate is original
