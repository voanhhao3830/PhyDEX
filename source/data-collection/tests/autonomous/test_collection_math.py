from types import SimpleNamespace
import numpy as np
import pytest
import torch
from extdex_data_collection.autonomous.config import CollectionConfig, command_interval
from extdex_data_collection.autonomous.grasping.perception import depth_cloud, grasp_wrist_pose, Grasp, AnyGraspDetector, object_mask
from extdex_data_collection.autonomous.planning.trajectory import opening_error
from extdex_data_collection.autonomous.planning.throw_optimizer import quintic_segment


def test_depth_projection_and_invalid_pixels():
    points = depth_cloud(np.array([[1., np.inf], [0., 2.]]), np.array([[2., 0., 0.], [0., 2., 0.], [0., 0., 1.]]))
    np.testing.assert_allclose(points, [[0, 0, 1], [1, 1, 2]])


def test_grasp_conversion_respects_insertion_and_tcp_offset():
    grasp = Grasp(np.zeros(3), np.eye(3), .04, .02, .9)
    mapping = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    position, rotation = grasp_wrist_pose(grasp, np.eye(3), np.zeros(3), mapping, [0, 0, .14])
    np.testing.assert_allclose(position, [-.12, 0, 0])
    np.testing.assert_allclose(rotation[:, 2], [1, 0, 0])


def test_empty_target_does_not_disable_steering_and_grasp_background():
    detector = AnyGraspDetector.__new__(AnyGraspDetector)
    detector.detector = SimpleNamespace(get_grasp=lambda *args: pytest.fail("SDK must not run for an empty mask"))
    assert detector.predict(np.ones((30, 3)), np.zeros(30, bool)) == []


def test_target_mask_is_geometry_aware():
    mask = object_mask(np.array([[0, 0, 0], [.06, 0, 0]]), np.zeros(3), np.eye(3), [.04]*3, "cuboid")
    assert mask.tolist() == [True, False]


def test_command_clock_rejects_silent_resampling():
    assert command_interval(1/240, 10) == 24
    with pytest.raises(ValueError):
        command_interval(1/240, 17)


def test_ballistic_residual_and_missing_intersection():
    state = np.array([0, 0, 1, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0], float)
    target = np.array([2*np.sqrt(2/9.81), 0, 0])
    np.testing.assert_allclose(opening_error(state, target), [0, 0], atol=1e-12)
    assert opening_error(state, [1, 0, 2]) is None


def test_quintic_preserves_nonzero_release_velocity():
    start, end = torch.zeros(6, dtype=torch.float64), torch.ones(6, dtype=torch.float64)
    velocity = torch.full_like(start, .8)
    q, v, a = quintic_segment(start, start, end, velocity, start.new_tensor(1.3), start.new_tensor([0, 1]))
    torch.testing.assert_close(q[0], start)
    torch.testing.assert_close(q[-1], end)
    torch.testing.assert_close(v[-1], velocity)
    torch.testing.assert_close(a, torch.zeros_like(a), atol=1e-12, rtol=0)


def test_configuration_rejects_unknown_fields(tmp_path):
    path = tmp_path/"config.yaml"
    path.write_text("action_hzz: 10")
    with pytest.raises(ValueError, match="Unknown"):
        CollectionConfig.load(path)


@pytest.mark.parametrize("values", [{"num_episodes": 2.5}, {"seed": -1}, {"max_attempts": True}])
def test_invalid_counts_and_seed(values):
    with pytest.raises(ValueError):
        CollectionConfig(**values)


@pytest.mark.parametrize("height", [0., -.1, float("nan"), float("inf")])
def test_lift_height_must_be_positive_and_finite(height):
    with pytest.raises(ValueError):
        CollectionConfig(lift_height=height)


def test_backtracked_offsets_without_a_previous_offset_tries_only_the_proposal():
    from extdex_data_collection.autonomous.planning.trajectory import backtracked_offsets
    candidates = backtracked_offsets(np.array([0.2, -0.1]), None)
    assert len(candidates) == 1
    np.testing.assert_allclose(candidates[0], [0.2, -0.1])


def test_backtracked_offsets_shrinks_toward_the_last_offset_that_planned():
    from extdex_data_collection.autonomous.planning.trajectory import backtracked_offsets
    previous = np.array([0.1, 0.0])
    candidates = backtracked_offsets(np.array([0.3, -0.2]), previous)
    assert len(candidates) == 4
    np.testing.assert_allclose(candidates[0], [0.3, -0.2])   # the full proposal first
    np.testing.assert_allclose(candidates[1], [0.2, -0.1])   # half of the correction
    np.testing.assert_allclose(candidates[2], [0.15, -0.05])
    np.testing.assert_allclose(candidates[3], previous)      # fall back to what worked
    distances = [np.linalg.norm(c - previous) for c in candidates]
    assert distances == sorted(distances, reverse=True)
