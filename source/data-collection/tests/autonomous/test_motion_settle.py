"""Check endpoint settling with a slow response and a persistently blocked joint."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('parallel', [True, False])
@pytest.mark.parametrize('timeout,converges_after,passes', [(2., 3., False), (5., 3., True), (5., 9., False)])
def test_settling_waits_for_tracking_but_still_rejects_blocked_motion(parallel, timeout, converges_after, passes):
    path = Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/collection'/('parallel.py' if parallel else 'throwing.py')
    method = next(n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n, ast.FunctionDef) and n.name == 'execute_path')
    namespace = {'AttemptFailed': RuntimeError}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    ticks = [0]
    dt = .1
    def step(action, phase):
        ticks[0] += 1
    def parallel_step(action, phase):
        step(action, phase)
        yield action, phase
    session = SimpleNamespace(
        config=SimpleNamespace(motion_settle_timeout_s=timeout, pickup_reliability=False, grasp_source="graspgenx"),
        env=SimpleNamespace(step_dt=dt),
        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(1, 6), joint_vel=torch.zeros(1, 6))),
        ids=list(range(6)),
        q=lambda: torch.zeros(6) if ticks[0]*dt >= converges_after else torch.full((6,), .1),
        joint_velocity=lambda: torch.zeros(6),
        action=lambda q, closed: q,
        step=parallel_step if parallel else step)
    def execute():
        result = namespace['execute_path'](session, torch.zeros(1, 6), False, 2)
        if parallel:
            list(result)
    if passes:
        execute()
        assert converges_after <= ticks[0]*dt < timeout
    else:
        with pytest.raises(RuntimeError, match='Motion tracking did not settle at phase 2'):
            execute()
        assert ticks[0]*dt == pytest.approx(timeout+dt)
