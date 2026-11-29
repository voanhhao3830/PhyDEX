from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from extdex_data_collection.autonomous.planning.throw_optimizer import ThrowPlanner


class LinearModel:
    """Analytic test arm: first three joints are the release point coordinates."""
    reference_joint_positions = torch.zeros(6, dtype=torch.float64)
    gravity = torch.tensor([0., 0., -9.81], dtype=torch.float64)
    body_depths = torch.tensor([3])

    def point_state(self, q, v, point):
        return q[..., :3], v[..., :3]

    def point_acceleration(self, q, v, a, point):
        return a[..., :3]  # a linear arm has no centripetal or Coriolis term

    def body_poses(self, q):
        return q[..., None, :3], None

    def inverse_dynamics(self, q, v, a, mass, point):
        return torch.zeros_like(q)


def test_compound_support_tracks_wrist_rotation_instead_of_com_radius():
    model = LinearModel()
    q = model.reference_joint_positions
    planner = ThrowPlanner(model, joint_limits=q.new_tensor([[-10., 10.]]*6),
        velocity_limits=q.new_full((6,), 10), effort_limits=q.new_full((6,), 100),
        stiffness=q.new_full((6,), 100), damping=q.new_zeros(6),
        table_height=0., payload_radius=.02, control_dt=1/240,
        payload_vertices_in_wrist=q.new_tensor([[0., 0., -.2], [.3, 0., .1]]))
    positions = q.new_tensor([[0., 0., 1.], [0., 0., 1.]])
    # Turn the second wrist 90 degrees about Y: the long X extent points down.
    rotations = q.new_tensor([[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],
                              [[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]])
    with patch.object(model, "forward", return_value=(positions, rotations), create=True):
        torch.testing.assert_close(planner.payload_bottom(q.expand(2, -1), positions),
                                   q.new_tensor([.8, .7]))
        planner.payload_vertices_in_wrist = q.new_zeros((1, 3))
        torch.testing.assert_close(planner.payload_bottom(q.expand(2, -1), positions),
                                   q.new_tensor([.98, .98]))
    planner.payload_vertices_in_wrist = None
    torch.testing.assert_close(planner.payload_bottom(q.expand(2, -1), positions),
                               q.new_tensor([.98, .98]))


def test_coarse_solver_failure_still_refines_and_verifies_the_trajectory():
    model = LinearModel()
    q = model.reference_joint_positions
    planner = ThrowPlanner(model, joint_limits=q.new_tensor([[-10., 10.]]*6),
        velocity_limits=q.new_full((6,), 10), effort_limits=q.new_full((6,), 100),
        stiffness=q.new_full((6,), 100), damping=q.new_zeros(6),
        table_height=-2., payload_radius=.02, control_dt=.01)
    parameters = np.array([0.]*6 + [1., 0., 0., 0., 0., 0.] + [1., .5])
    # SLSQP's first solve stalls. The same feasible solution converges when
    # initialized on the next grid. No CUDA or simulator is needed to exercise
    # the refinement policy; the returned trajectory is evaluated analytically.
    results = [SimpleNamespace(x=parameters, success=False, message="Iteration limit reached"),
               SimpleNamespace(x=parameters, success=True, message="Converged")]
    evaluator = SimpleNamespace(close=lambda: None)
    with patch("extdex_data_collection.autonomous.planning.throw_optimizer.CudaPlanEvaluator", return_value=evaluator), \
         patch("extdex_data_collection.autonomous.planning.throw_optimizer.minimize", side_effect=results) as solve:
        trajectory = planner.plan(start_position=q, start_velocity=q, point_in_wrist=q[:3],
            payload_mass=.05, opening_position=q.new_tensor([.5, 0., -.5*9.81*.5**2]),
            warm_start=parameters)
    assert solve.call_count == 2
    assert trajectory.release_step == 100
    torch.testing.assert_close(trajectory.velocity[-1], q.new_tensor([1., 0., 0., 0., 0., 0.]))


def test_preparation_selects_a_stationary_start_without_changing_the_measured_input():
    model = LinearModel()
    q = model.reference_joint_positions
    planner = ThrowPlanner(model, joint_limits=q.new_tensor([[-10., 10.]]*6),
        velocity_limits=q.new_full((6,), 10), effort_limits=q.new_full((6,), 100),
        stiffness=q.new_full((6,), 100), damping=q.new_zeros(6),
        table_height=-2., payload_radius=.02, control_dt=.01)
    prepared = q.new_tensor([.1, .2, .3, 0., 0., 0.])
    parameters = np.array([0.]*6 + [1., 0., 0., 0., 0., 0.] + [1., .5] + prepared.tolist())
    evaluator = SimpleNamespace(close=lambda: None)
    result = SimpleNamespace(x=parameters, success=True, message="Converged")
    with patch("extdex_data_collection.autonomous.planning.throw_optimizer.CudaPlanEvaluator", return_value=evaluator), \
         patch("extdex_data_collection.autonomous.planning.throw_optimizer.minimize", return_value=result):
        trajectory = planner.plan(start_position=q, start_velocity=torch.ones_like(q), point_in_wrist=q[:3],
            payload_mass=.05, opening_position=q.new_tensor([.5, 0., -.5*9.81*.5**2]),
            warm_start=parameters, optimize_start=True)
    torch.testing.assert_close(trajectory.position[0], prepared)
    torch.testing.assert_close(trajectory.velocity[0], torch.zeros_like(q))
    torch.testing.assert_close(q, torch.zeros_like(q))
    assert len(trajectory.parameters) == 20


def test_fixed_duration_cannot_silently_move_the_release_off_its_solved_time():
    model = LinearModel()
    q = model.reference_joint_positions
    planner = ThrowPlanner(model, joint_limits=q.new_tensor([[-10., 10.]]*6),
        velocity_limits=q.new_full((6,), 10), effort_limits=q.new_full((6,), 100),
        stiffness=q.new_full((6,), 100), damping=q.new_zeros(6),
        table_height=-2., payload_radius=.02, control_dt=.01)
    with pytest.raises(ValueError, match="integer number of physics steps"):
        planner.plan(start_position=q, start_velocity=q, point_in_wrist=q[:3],
            payload_mass=.05, opening_position=q.new_tensor([.5, 0., .2]), fixed_duration=.995)


@pytest.mark.parametrize('scored_hole', [False, True])
def test_command_clock_refinement_preserves_scored_hole_constraints(scored_hole):
    from extdex_data_collection.autonomous.objects.target_goal import HoleFlight
    model = LinearModel()
    q = model.reference_joint_positions
    planner = ThrowPlanner(model, joint_limits=q.new_tensor([[-10.,10.]]*6),
        velocity_limits=q.new_full((6,),10), effort_limits=q.new_full((6,),100),
        stiffness=q.new_full((6,),100), damping=q.new_zeros(6),
        table_height=-2., payload_radius=.02, control_dt=.01, action_update_interval=2)
    target = q.new_tensor([.5,0.,-.5*9.81*.5**2])
    hole = HoleFlight(target, q.new_tensor([[0.,1.,0.],[0.,0.,1.],[-1.,0.,0.]]), .3,.008,.02) if scored_hole else None
    parameters = np.array([0.]*6+[1.,0.,0.,0.,0.,0.]+[1.,.5])
    evaluator = SimpleNamespace(close=lambda: None)
    result = SimpleNamespace(x=parameters, success=True, message='Converged')
    with patch('extdex_data_collection.autonomous.planning.throw_optimizer.CudaPlanEvaluator', return_value=evaluator), \
         patch('extdex_data_collection.autonomous.planning.throw_optimizer.minimize', return_value=result), \
         patch.object(planner, 'plan', wraps=planner.plan) as plan:
        trajectory = plan(start_position=q,start_velocity=q,point_in_wrist=q[:3],payload_mass=.05,
                          opening_position=target,hole=hole,warm_start=parameters)
    assert trajectory.release_step == 100
    assert len(plan.call_args_list) == 2
    refined = plan.call_args_list[1].kwargs
    assert refined['fixed_duration'] == pytest.approx(1.)
    assert (refined['hole'] is not None) == scored_hole


def _anchored_objective(start_anchor, initial):
    """Objective value the preparation solve reports for a candidate posture."""
    model = LinearModel()
    q = model.reference_joint_positions
    planner = ThrowPlanner(model, joint_limits=q.new_tensor([[-10., 10.]]*6),
        velocity_limits=q.new_full((6,), 10), effort_limits=q.new_full((6,), 100),
        stiffness=q.new_full((6,), 100), damping=q.new_zeros(6),
        table_height=-2., payload_radius=.02, control_dt=.01)
    parameters = np.array([0.]*6 + [1., 0., 0., 0., 0., 0.] + [1., .5] + list(initial))
    captured = {}

    class Capture:
        def __init__(self, evaluate, sample):
            captured["value"] = float(evaluate(sample)[0])
        def values(self, x): return np.zeros(200)
        def jacobian(self, x): return np.zeros((200, len(parameters)))
        def close(self): pass

    result = SimpleNamespace(x=parameters, success=True, message="Converged")
    with patch("extdex_data_collection.autonomous.planning.throw_optimizer.CudaPlanEvaluator", Capture), \
         patch("extdex_data_collection.autonomous.planning.throw_optimizer.minimize", return_value=result):
        planner.plan(start_position=q, start_velocity=torch.zeros_like(q), point_in_wrist=q[:3],
            payload_mass=.05, opening_position=q.new_tensor([.5, 0., -.5*9.81*.5**2]),
            warm_start=parameters, optimize_start=True, start_anchor=start_anchor)
    return captured["value"]


def test_larger_start_anchor_penalizes_a_distant_preparation_posture():
    """The retry path depends on this: a bigger anchor must cost a far posture more."""
    far = [.6, -.5, .4, .3, -.2, .1]
    weak, strong = _anchored_objective(0.005, far), _anchored_objective(0.25, far)
    assert strong > weak
    displacement = sum(v*v for v in far)
    assert strong - weak == pytest.approx((0.25 - 0.005) * displacement, rel=1e-6)


def test_start_anchor_does_not_affect_a_posture_already_at_the_lifted_pose():
    here = [0.]*6
    assert _anchored_objective(0.005, here) == pytest.approx(_anchored_objective(0.25, here))


def _planner_with(collision):
    model = LinearModel()
    q = model.reference_joint_positions
    return ThrowPlanner(model, joint_limits=q.new_tensor([[-10., 10.]]*6),
        velocity_limits=q.new_full((6,), 10), effort_limits=q.new_full((6,), 100),
        stiffness=q.new_full((6,), 100), damping=q.new_zeros(6),
        table_height=-2., payload_radius=.02, control_dt=.01,
        collision_geometry=collision)


def test_violated_constraint_names_the_block_holding_the_minimum():
    planner = _planner_with(None)
    # Eight per-sample blocks of one row each, then the two scalar rows.
    planner._row_spec = [("joint lower", 1), ("joint upper", 1), ("command lower", 1),
                         ("command upper", 1), ("joint velocity", 1), ("joint torque", 1),
                         ("payload table clearance", 1), ("link table clearance", 1),
                         ("descent at target", 1), ("arrival slope", 1)]
    values = torch.ones(10, dtype=torch.float64)
    values[5] = -0.25
    assert planner._violated_constraint(values) == "worst row: joint torque"
    values[5] = 1.0
    values[9] = -0.4
    assert planner._violated_constraint(values) == "worst row: arrival slope"


def test_violated_constraint_reports_unknown_rather_than_guessing_on_a_mismatch():
    """A stale layout must not silently mislabel a row."""
    planner = _planner_with(None)
    planner._row_spec = [("joint lower", 3)]
    assert planner._violated_constraint(torch.zeros(7, dtype=torch.float64)) == "constraint block unknown"
    planner._row_spec = None
    assert planner._violated_constraint(torch.zeros(7, dtype=torch.float64)) == "constraint block unknown"
