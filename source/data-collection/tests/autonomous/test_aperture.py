"""Two independent clocks, finite cube passage, continuous clearance, CUDA."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import math

import numpy as np
import pytest
import torch

from extdex_data_collection.autonomous.objects.aperture import MovingAperture
from extdex_data_collection.autonomous.objects.target_motion import TargetMotion
from extdex_data_collection.autonomous.planning.throw_optimizer import ThrowPlanner, CudaPlanEvaluator
from test_throw_refinement import LinearModel


def case(device="cpu"):
    ref = torch.zeros(8, dtype=torch.float64, device=device)
    duration = 1.
    midpoint = .285
    frequency = 2*math.pi/2.2
    gate_motion = TargetMotion(ref.new_tensor([.26, 0., 0.]), ref.new_tensor(frequency),
                              ref.new_tensor(math.pi/2-frequency*(duration+midpoint)))
    box_motion = TargetMotion(ref.new_tensor([0., .1, 0.]), ref.new_tensor(2*math.pi/3),
                             ref.new_tensor(-2*math.pi/3*(duration+midpoint)))
    center = ref.new_tensor([.64+.26*math.sin(float(gate_motion.phase)), 0., .4])
    box = ref.new_tensor([.6, .1*math.sin(float(box_motion.phase)), .2])
    offsets = ref.new_zeros((1, 3))
    sizes = ref.new_tensor([[.34, .36, .02]])/2
    gate = MovingAperture(center, sizes[0, :2], box, ref.new_tensor([.16, .16]),
                         offsets, sizes, torch.linspace(0, 1, 7, device=device, dtype=ref.dtype), gate_motion, .02)
    state = ref.new_tensor([.32, 0., .8, 1., 0., 0., duration, math.sqrt(1.2/9.81)])
    return gate, box_motion, state, ref.new_tensor([0., 0., -9.81]), math.sqrt(3)*.025


def evaluate(gate, box, state, gravity, radius):
    return gate.constraints(state[:3], state[3:6], state[6], state[7], radius, gravity, box)


def test_only_the_correct_overlap_window_accepts_the_same_throw():
    gate, box, state, gravity, radius = case()
    assert evaluate(gate, box, state, gravity, radius).min() > 0
    wrong_time = state.clone()
    wrong_time[6] += .3
    assert evaluate(gate, box, wrong_time, gravity, radius)[3:10].min() < 0
    blocked = replace(gate, box_center=gate.box_center+state.new_tensor([0., .4, 0.]))
    assert evaluate(blocked, box, state, gravity, radius)[10:].min() < 0


def test_clearance_at_samples_bounds_the_entire_cube_passage():
    gate, box, state, gravity, radius = case()
    assert evaluate(gate, box, state, gravity, radius).min() > 0
    dense = replace(gate, fractions=torch.linspace(0, 1, 1001, dtype=state.dtype))
    _, samples, positions = dense.crossing(state[:3], state[3:6], radius, gravity)
    center = dense.center+dense.motion.displacement(state[6]+samples)
    gap = center[:, 0]-dense.half_size[0]-radius-dense.margin-positions[:, 0]
    assert gap.min() > 0
    assert samples[-1]-samples[0] > .035  # not merely a point crossing
    assert gate.held_clearance(state[:3][None], state[6:7], radius).min() > 0


def test_crossing_constraints_differentiate_through_timing_and_release_state():
    gate, box, state, gravity, radius = case()
    assert torch.autograd.gradcheck(lambda s: evaluate(gate, box, s, gravity, radius),
                                   (state.requires_grad_(),))
    jac = torch.func.jacfwd(lambda s: evaluate(gate, box, s, gravity, radius))(state)
    assert jac[3:17, 6].abs().max() > 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_aperture_capture_values_and_jacobians_match_eager_execution():
    gate, box, state, gravity, radius = case("cuda")
    def fn(s):
        return torch.cat((evaluate(gate, box, s, gravity, radius),
                          gate.held_clearance(s[:3][None], s[6:7], radius)))
    expected, jac = fn(state).cpu().numpy(), torch.func.jacfwd(fn)(state).cpu().numpy()
    evaluator = CudaPlanEvaluator(fn, state)
    try:
        np.testing.assert_allclose(evaluator.values(state.cpu().numpy()), expected, atol=1e-12)
        np.testing.assert_allclose(evaluator.jacobian(state.cpu().numpy()), jac, atol=1e-12)
    finally:
        evaluator.close()


def test_quantized_resolve_keeps_aperture_constraints():
    gate, box, state, gravity, radius = case()
    model = LinearModel()
    q = torch.cat((state[:3], state.new_zeros(3)))
    params = torch.cat((q, state[3:6], state.new_zeros(3), state[6:])).numpy()
    landing = state[:3]+state[3:6]*state[7]+.5*gravity*state[7]**2
    opening = landing-box.displacement(state[6]+state[7])
    planner = ThrowPlanner(model, joint_limits=q.new_tensor([[-10., 10.]]*6),
        velocity_limits=q.new_full((6,), 10), effort_limits=q.new_full((6,), 100),
        stiffness=q.new_full((6,), 100), damping=q.new_zeros(6), table_height=-2.,
        payload_radius=radius, control_dt=.01, action_update_interval=10)
    rows = []
    class Capture:
        def __init__(self, fn, sample): rows.append(fn(sample)[-24:])
        def close(self): pass
    result = SimpleNamespace(x=params, success=True, message="Converged")
    with patch("extdex_data_collection.autonomous.planning.throw_optimizer.CudaPlanEvaluator", Capture), \
         patch("extdex_data_collection.autonomous.planning.throw_optimizer.minimize", return_value=result):
        planner.plan(start_position=q, start_velocity=torch.zeros_like(q), point_in_wrist=q[:3]*0,
            payload_mass=.1, opening_position=opening, target_motion=box, aperture=gate,
            warm_start=params, release_delay=.09)
    assert len(rows) == 2
    for row in rows:
        torch.testing.assert_close(row, evaluate(gate, box, state, gravity, radius))


def test_solid_wall_center_is_blocked_and_closed_gap_is_infeasible():
    gate, box, state, gravity, radius = case()
    elapsed = state[6:7]
    wall_center = gate.center+gate.motion.displacement(elapsed)
    assert gate.held_clearance(wall_center, elapsed, radius).item() < 0
    # At the wall plane, being inside both the box and solid wall is not passage.
    blocked = replace(gate, center=gate.center-state.new_tensor([.3, 0., 0.]))
    assert evaluate(blocked, box, state, gravity, radius)[3:10].max() < 0
