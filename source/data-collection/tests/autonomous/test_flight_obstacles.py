"""A high apex alone is insufficient: the entire inflated wall must be cleared."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from extdex_data_collection.autonomous.objects.flight_obstacles import FlightWall
from extdex_data_collection.autonomous.planning.throw_optimizer import ThrowPlanner, PlanningFailure
from test_throw_refinement import LinearModel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_wall_constraints_work_inside_value_and_derivative_cuda_graphs():
    from extdex_data_collection.autonomous.planning.throw_optimizer import CudaPlanEvaluator
    wall = FlightWall((.6, 0., .2), (.1, 1., .4))
    state = torch.tensor([0., 0., .9, 1.2, 0., 3., .8], device="cuda", dtype=torch.float64)
    gravity = state.new_tensor([0., 0., -9.81])
    def evaluate(s):
        return torch.cat((wall.constraints(s[:3], s[3:6], s[6], .05, gravity),
                          wall.held_clearance(s[:3][None], .05)))
    expected = evaluate(state).cpu().numpy()
    jac = torch.func.jacfwd(evaluate)(state).cpu().numpy()
    evaluator = CudaPlanEvaluator(evaluate, state)
    try:
        np.testing.assert_allclose(evaluator.values(state.cpu().numpy()), expected, atol=1e-12)
        np.testing.assert_allclose(evaluator.jacobian(state.cpu().numpy()), jac, atol=1e-12)
    finally:
        evaluator.close()


def test_wall_checks_both_faces_and_covers_every_point_between():
    wall = FlightWall((.6, 0., .2), (.2, 1., .4), clearance=.04, launch_margin=.08)
    p = torch.tensor([0., 0., .6], dtype=torch.float64)
    v = torch.tensor([1., 0., 3.], dtype=torch.float64)
    g = torch.tensor([0., 0., -9.81], dtype=torch.float64)
    times, heights = wall.crossing(p, v, .05, g)
    torch.testing.assert_close(times, p.new_tensor([.41, .79]))
    samples = torch.linspace(float(times[0]), float(times[1]), 1001, dtype=p.dtype)
    curve = p[2]+v[2]*samples+.5*g[2]*samples.square()
    assert float(curve.min()) == pytest.approx(float(heights.min()))
    rows = wall.constraints(p, v, p.new_tensor(1.), .05, g)
    assert rows[-2] > 0 and rows[-1] < 0  # high front/apex, but clips the back edge
    assert rows[:-2].min() >= 0


def test_radius_and_margin_protect_a_rotating_cube_and_gradients_include_crossing_time():
    wall = FlightWall((.6, 0., .2), (.1, 1., .4), clearance=.04)
    state = torch.tensor([0., 0., .9, 1.2, 0., 3.], dtype=torch.float64)
    g = state.new_tensor([0., 0., -9.81])
    radius = np.sqrt(3)*.025
    fn = lambda s: wall.constraints(s[:3], s[3:], s.new_tensor(.8), radius, g)
    assert torch.autograd.gradcheck(fn, (state.requires_grad_(),))
    rows = fn(state)
    assert rows.min() >= 0
    assert wall.held_clearance(state[:3][None], radius).item() > 0
    later_release = state[:3].detach().clone()
    later_release[0] = .6
    assert wall.constraints(later_release, state[3:], state.new_tensor(.8), radius, g)[0] < 0
    downward = state[3:].detach().clone()
    downward[2] = -.1
    assert wall.constraints(state[:3], downward, state.new_tensor(.8), radius, g)[2] < 0


@pytest.mark.parametrize("velocity", [[0., 0., 1.], [-1., 0., 1.]])
def test_nonforward_trajectories_are_finite_and_rejected(velocity):
    wall = FlightWall((.6, 0., .2), (.1, 1., .4))
    p = torch.tensor([0., 0., 1.])
    rows = wall.constraints(p, p.new_tensor(velocity), p.new_tensor(.8), .05, p.new_tensor([0., 0., -9.81]))
    assert torch.isfinite(rows).all() and rows[1] < 0


def test_optimizer_rejects_a_landing_correct_trajectory_that_hits_the_wall():
    model = LinearModel()
    q = model.reference_joint_positions
    wall = FlightWall((.25, 0., -.6), (.04, 1., .4), minimum_upward_speed=0.)
    planner = ThrowPlanner(model, joint_limits=q.new_tensor([[-10., 10.]]*6),
        velocity_limits=q.new_full((6,), 10), effort_limits=q.new_full((6,), 100),
        stiffness=q.new_full((6,), 100), damping=q.new_zeros(6),
        table_height=-2., payload_radius=.02, control_dt=.01, flight_wall=wall)
    parameters = np.array([0.]*6 + [1., 0., 0., 0., 0., 0.] + [1., .5])
    evaluator = SimpleNamespace(close=lambda: None)
    result = SimpleNamespace(x=parameters, success=True, message="Converged")
    # The cube clips the far inflated face despite landing at the desired point.
    wall = FlightWall((.25, 0., -.1), (.04, 1., .4), minimum_upward_speed=0.)
    planner.flight_wall = wall
    planner.inverse_kinematics = lambda *args: q
    model.jacobian = lambda *args: torch.eye(6, dtype=q.dtype)
    with patch("extdex_data_collection.autonomous.planning.throw_optimizer.CudaPlanEvaluator", return_value=evaluator), \
         patch("extdex_data_collection.autonomous.planning.throw_optimizer.minimize", return_value=result):
        with pytest.raises(PlanningFailure, match="wall flight clearance"):
            planner.plan(start_position=q, start_velocity=q, point_in_wrist=q[:3],
                payload_mass=.1, opening_position=q.new_tensor([.5, 0., -.5*9.81*.5**2]),
                warm_start=parameters, fixed_duration=1.)
