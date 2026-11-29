"""Intercept timing, relative arrival constraints, and release-time correction."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from extdex_data_collection.autonomous.objects.target_motion import TargetMotion, interception_state
from extdex_data_collection.autonomous.planning.trajectory import opening_error
from extdex_data_collection.autonomous.planning.throw_optimizer import ThrowPlanner
from test_throw_refinement import LinearModel


def motion(phase=.3):
    return TargetMotion(torch.tensor([0., .1, 0.], dtype=torch.float64),
                        torch.tensor(2., dtype=torch.float64), torch.tensor(phase, dtype=torch.float64))


def test_prediction_includes_arm_time_and_is_differentiable_in_both_times():
    times = torch.tensor([1., .5], dtype=torch.float64, requires_grad=True)
    m = motion()
    opening = torch.tensor([1., 0., .2], dtype=torch.float64)
    position, velocity = interception_state(opening, *times, m)
    expected_y = .1*(np.sin(3.3)-np.sin(.3))
    assert position[1].item() == pytest.approx(expected_y)
    assert abs(expected_y - m.displacement(.5)[1].item()) > .05
    jac = torch.autograd.functional.jacobian(lambda t: interception_state(opening, *t, m)[0], times)
    torch.testing.assert_close(jac, velocity[:, None].expand(3, 2))
    static, speed = interception_state(opening, *times)
    torch.testing.assert_close(static, opening)
    assert not speed.any()


def test_crossing_error_uses_release_phase_instead_of_the_box_after_landing():
    state = np.zeros(13)
    state[2] = .5*9.81*.5**2
    state[7:10] = [1., .2, 0.]
    m = motion()
    target = np.array([.5, .1, 0.]) - m.displacement(.5).numpy()
    np.testing.assert_allclose(opening_error(state, target, target_motion=m), [0., 0.], atol=1e-12)
    assert np.linalg.norm(opening_error(state, target)) > .05


@pytest.mark.parametrize("interval", [1, 10])
def test_optimizer_verifies_future_opening_and_keeps_motion_when_quantizing(interval):
    model = LinearModel()
    q = model.reference_joint_positions
    planner = ThrowPlanner(model, joint_limits=q.new_tensor([[-10., 10.]]*6),
        velocity_limits=q.new_full((6,), 10), effort_limits=q.new_full((6,), 100),
        stiffness=q.new_full((6,), 100), damping=q.new_zeros(6),
        table_height=-2., payload_radius=.02, control_dt=.01,
        action_update_interval=interval, arrival_ratio=1., timing_weight=.01)
    parameters = np.array([0.]*6 + [1., 0., 0., 0., 0., 0.] + [1., .5])
    m = motion()
    landing = q.new_tensor([.5, 0., -.5*9.81*.5**2])
    target = landing - m.displacement(1.5)
    evaluations = []

    class Capture:
        def __init__(self, evaluate, sample):
            evaluations.append((evaluate(sample), torch.func.jacfwd(evaluate)(sample)))
        def close(self): pass

    result = SimpleNamespace(x=parameters, success=True, message="Converged")
    with patch("extdex_data_collection.autonomous.planning.throw_optimizer.CudaPlanEvaluator", Capture), \
         patch("extdex_data_collection.autonomous.planning.throw_optimizer.minimize", return_value=result) as solve:
        trajectory = planner.plan(start_position=q, start_velocity=q, point_in_wrist=q[:3],
            payload_mass=.1, opening_position=target, target_motion=m,
            warm_start=parameters, release_delay=.09)
    assert solve.call_count == (1 if interval == 1 else 2)
    assert trajectory.release_step == 100
    for value, jac in evaluations:
        torch.testing.assert_close(value[1:4], torch.zeros(3, dtype=q.dtype), atol=1e-12, rtol=0)
        torch.testing.assert_close(jac[1:4, 12], -m.velocity(1.5))
        relative = q.new_tensor([1., 0., -9.81*.5]) - m.velocity(1.5)
        assert value[-1].item() == pytest.approx((relative[2]**2-relative[:2].square().sum()).item()/10)


def test_snapshot_is_immutable_and_rejects_vertical_motion():
    data = dict(amplitude=[0., .1, 0.], angular_frequency=2., phase=.3)
    ctx = SimpleNamespace(target_prediction=lambda env_id=0: data)
    m = TargetMotion.snapshot(ctx, torch.zeros(3, dtype=torch.float64))
    data["phase"] = 5.
    assert m.phase.item() == pytest.approx(.3)
    data["amplitude"][2] = .1
    with pytest.raises(ValueError, match="horizontal"):
        TargetMotion.snapshot(ctx, torch.zeros(3))
