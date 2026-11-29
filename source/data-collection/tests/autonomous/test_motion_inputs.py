"""cuRobo's cached goal buffers must never own a caller's trajectory storage."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from extdex_data_collection.autonomous.planning.motion import MotionPlanner


def test_cradle_lift_frees_world_z_instead_of_the_tilted_gripper_axis(monkeypatch):
    monkeypatch.setitem(sys.modules, "curobo.types.math", SimpleNamespace(Pose=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "curobo.types.state", SimpleNamespace(
        JointState=SimpleNamespace(from_position=lambda value, **kw: SimpleNamespace(position=value))))
    monkeypatch.setitem(sys.modules, "curobo.wrap.reacher.motion_gen", SimpleNamespace(
        MotionGenPlanConfig=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "curobo.rollout.cost.pose_cost", SimpleNamespace(
        PoseCostMetric=lambda **kw: SimpleNamespace(**kw)))
    seen = {}
    def solve(start, goal, config):
        seen.update(config)
        trajectory = SimpleNamespace(position=start.position.repeat(2, 1))
        return SimpleNamespace(success=torch.tensor([True]), get_interpolated_plan=lambda:
            SimpleNamespace(get_ordered_joint_state=lambda names: trajectory))
    planner = MotionPlanner.__new__(MotionPlanner)
    planner.names = [f"joint_{i}" for i in range(6)]
    planner.tensor = SimpleNamespace(device="cpu", to_device=torch.as_tensor)
    planner.generator = SimpleNamespace(plan_single=solve)
    planner.validate = lambda values: None
    # Gripper local Z is horizontal, so constraining in the goal frame would
    # permit a sideways withdrawal into the cradle instead of lifting out.
    tilted = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    planner.plan(torch.zeros(6), np.array([.5, 0., .3]), tilted, vertical_only=True)
    metric = seen["pose_cost_metric"]
    assert metric.hold_partial_pose and metric.project_to_goal_frame is False
    torch.testing.assert_close(metric.hold_vec_weight,
                               torch.tensor([1., 1., 1., 1., 1., 0.]))


@pytest.mark.parametrize("joint_goal", [False, True])
def test_cached_solver_cannot_overwrite_previous_start_or_trajectory(monkeypatch, joint_goal):
    monkeypatch.setitem(sys.modules, "curobo.types.math", SimpleNamespace(Pose=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "curobo.types.state", SimpleNamespace(
        JointState=SimpleNamespace(from_position=lambda value, **kw: SimpleNamespace(position=value))))
    monkeypatch.setitem(sys.modules, "curobo.wrap.reacher.motion_gen", SimpleNamespace(
        MotionGenPlanConfig=lambda **kw: kw))

    class BorrowingSolver:
        buffer = None
        goal_buffer = None

        def plan_single(self, start, goal, config):
            # Match cuRobo create_goal_buffer + update_goal_buffer: retain the
            # first retract tensor, then copy the next query into that buffer.
            if self.buffer is None:
                self.buffer = start.position
            else:
                self.buffer.copy_(start.position)
            positions = start.position.clone().repeat(2, 1)
            result = SimpleNamespace(position=positions)
            return SimpleNamespace(success=torch.tensor([True]),
                get_interpolated_plan=lambda: SimpleNamespace(get_ordered_joint_state=lambda names: result))

        def plan_single_js(self, start, goal, config):
            if self.goal_buffer is None:
                self.goal_buffer = goal.position
            else:
                self.goal_buffer.copy_(goal.position)
            return self.plan_single(start, goal, config)

    planner = MotionPlanner.__new__(MotionPlanner)
    planner.names = [f"joint_{i}" for i in range(6)]
    planner.tensor = SimpleNamespace(device="cpu", to_device=torch.as_tensor)
    planner.generator = BorrowingSolver()
    planner.validate = lambda value: None
    previous_path = torch.arange(18, dtype=torch.float32).reshape(3, 6)
    expected = previous_path.clone()
    if joint_goal:
        planner.plan_joints(previous_path[0], previous_path[-1])
        planner.plan_joints(torch.zeros(6), torch.ones(6))
    else:
        planner.plan(previous_path[-1], np.zeros(3), np.eye(3))
        planner.plan(torch.zeros(6), np.zeros(3), np.eye(3))
    torch.testing.assert_close(previous_path, expected)


@pytest.mark.parametrize('joint_goal', [False, True])
def test_invalid_start_rejected_without_calling_solver(monkeypatch, joint_goal):
    from extdex_data_collection.autonomous.planning.motion import MotionFailure
    monkeypatch.setitem(sys.modules, 'curobo.types.math', SimpleNamespace(Pose=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, 'curobo.types.state', SimpleNamespace(
        JointState=SimpleNamespace(from_position=lambda value, **kw: SimpleNamespace(position=value))))
    monkeypatch.setitem(sys.modules, 'curobo.wrap.reacher.motion_gen', SimpleNamespace(MotionGenPlanConfig=lambda **kw: kw))
    planner = MotionPlanner.__new__(MotionPlanner)
    planner.precheck_start = True
    planner.names = ['joint']*6
    planner.tensor = SimpleNamespace(device='cpu')
    planner.generator = SimpleNamespace()  # Any solver invocation would fail this test.
    def reject(positions):
        assert positions.shape == (1, 6)
        raise MotionFailure('world collision')
    planner.validate = reject
    with pytest.raises(MotionFailure, match='world collision'):
        if joint_goal:
            planner.plan_joints(torch.zeros(6), torch.ones(6))
        else:
            planner.plan(torch.zeros(6), np.zeros(3), np.eye(3))
