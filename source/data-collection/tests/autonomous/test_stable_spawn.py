"""Geometry checks for pose resampling; independent of Isaac Sim."""
import itertools
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extdex_data_collection.autonomous.grasping.stable_spawn import (
    stable_rotations, propose_pose, supported_pose)
from extdex_data_collection.autonomous.config import CollectionConfig


VERTICES = np.asarray(list(itertools.product([-.05, .05], [-.03, .03], [-.01, .01])))
SURFACE = ([.5, 0, .9], [1.1, 1.4, .04], [1, 0, 0, 0])
CONSTRAINTS = dict(robot_position=[0, 0, .92], forward_range_m=[.25, .65],
    lateral_range_m=[-.55, .55], maximum_xy_radius_m=.7, minimum_gap_m=.1,
    obstacles_xy=[[[.3, -.1], [.4, .1]]])


def test_thin_box_can_rest_on_all_six_faces():
    rotations = stable_rotations(VERTICES, [0, 0, 0])
    assert len(rotations) == 6
    heights = sorted(np.ptp(VERTICES @ r.T, axis=0)[2] for r in rotations)
    assert heights == pytest.approx([.02, .02, .06, .06, .1, .1])
    assert all(np.linalg.det(r) == pytest.approx(1) for r in rotations)


def test_actual_com_changes_which_faces_are_stable():
    centered = stable_rotations(VERTICES, [0, 0, 0])
    near_edge = stable_rotations(VERTICES, [.0495, 0, 0])
    assert len(centered) == 6
    assert len(near_edge) == 2


def test_proposals_are_reproducible_supported_and_keep_clutter_gaps():
    rotations = stable_rotations(VERTICES, [0, 0, 0])
    poses = []
    for seed in range(30):
        args = (VERTICES, rotations[seed % 6], *SURFACE, CONSTRAINTS)
        pose = propose_pose(np.random.default_rng(seed), *args)
        assert pose is not None
        assert pose == pytest.approx(propose_pose(np.random.default_rng(seed), *args))
        assert supported_pose(pose, VERTICES, *SURFACE, CONSTRAINTS)
        poses.append(pose)
    assert np.ptp(np.asarray(poses)[:, 1]) > .5


def test_no_pose_when_clutter_occupies_workspace_and_no_relaxed_fallback():
    blocked = dict(CONSTRAINTS, obstacles_xy=[[[-1, -1], [1, 1]]])
    assert propose_pose(np.random.default_rng(7), VERTICES, np.eye(3), *SURFACE, blocked) is None


def test_settled_pose_rechecks_support_height_and_clearance():
    pose = propose_pose(np.random.default_rng(1), VERTICES, np.eye(3), *SURFACE, CONSTRAINTS)
    assert supported_pose(pose, VERTICES, *SURFACE, CONSTRAINTS)
    floating = pose.copy(); floating[2] += .02
    assert not supported_pose(floating, VERTICES, *SURFACE, CONSTRAINTS)
    colliding = pose.copy(); colliding[:2] = [.35, 0]
    assert not supported_pose(colliding, VERTICES, *SURFACE, CONSTRAINTS)
    outside = pose.copy(); outside[0] = .8
    assert not supported_pose(outside, VERTICES, *SURFACE, CONSTRAINTS)


@pytest.mark.parametrize('field,value', [('grasp_spawn_max_poses', 0),
    ('grasp_spawn_max_candidates', -1), ('grasp_spawn_settle_s', .1)])
def test_invalid_sampling_budget_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        CollectionConfig(**{field: value})
