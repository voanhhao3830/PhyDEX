"""Check ranking, frame conventions, and retry behavior without a simulator."""
from dataclasses import asdict, replace
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extdex_data_collection.autonomous.config import CollectionConfig, GraspRankingConfig
from extdex_data_collection.autonomous.grasping.grasp_selection import grasp_candidate_indices, discard_pickup
from extdex_data_collection.autonomous.grasping.perception import Grasp
from extdex_data_collection.autonomous.grasping.success_ranking import (
    angle_distances, load_reference_bank, rank_candidates)
from extdex_data_collection.autonomous.visualization.grasp_visualization import candidate_poses_in_env


def reference(position=(0, 0, 0), rotation=None, seed=1, object_id='can'):
    return dict(object=object_id, position=list(position),
                rotation=(np.eye(3) if rotation is None else rotation).tolist(), seed=seed)


def test_near_success_promotes_candidate_without_removing_or_mutating_any():
    positions = np.array([[.1, 0, 0], [0, 0, 0], [.2, 0, 0]])
    rotations = np.repeat(np.eye(3)[None], 3, axis=0)
    scores = np.array([.9, .89, .2])
    refs = [reference(seed=i) for i in range(5)]
    order, detail = rank_candidates(positions, rotations, scores, 'can', refs, GraspRankingConfig())
    assert order == [1, 0, 2]
    assert detail['support_seeds'][1] == 5
    assert scores.tolist() == [.9, .89, .2]
    assert detail['success_prior'][1] > detail['success_prior'][0]


def test_jaw_swap_is_equivalent_but_reversed_approach_is_not():
    rotations = np.array([np.eye(3), np.diag([1, -1, -1]), np.diag([-1, 1, -1])])
    assert np.allclose(angle_distances(rotations, np.eye(3)[None]).ravel(), [0, 0, 180])


def test_support_counts_independent_seeds_not_duplicate_episodes():
    args = (np.zeros((1, 3)), np.eye(3)[None], [1], 'can')
    _, first = rank_candidates(*args, [reference()], GraspRankingConfig())
    _, repeated = rank_candidates(*args, [reference()] * 10, GraspRankingConfig())
    assert first['success_prior'] == repeated['success_prior']
    _, independent = rank_candidates(*args, [reference(seed=i) for i in range(10)], GraspRankingConfig())
    assert independent['success_prior'][0] > repeated['success_prior'][0]


@pytest.mark.parametrize('reason', ['zero_weight', 'no_references', 'same_seed'])
def test_no_prior_preserves_baseline_policy(reason):
    settings = GraspRankingConfig(weight=0 if reason == 'zero_weight' else .5)
    object_id = 'missing' if reason == 'no_references' else 'can'
    order, _ = rank_candidates(np.zeros((3, 3)), np.repeat(np.eye(3)[None], 3, axis=0),
        [1, .9, .2], object_id, [reference()], settings, exclude_seed=1 if reason == 'same_seed' else 7)
    assert order is None
    assert list(grasp_candidate_indices({'grasp_order': order}, 3, 7)) == list(grasp_candidate_indices({}, 3, 7))


def test_ranked_retries_continue_without_replacement_after_discard():
    cache = dict(grasp_order=[2, 0, 1], pickup_prefix='prefix')
    indices = grasp_candidate_indices(cache, 3, 99)
    assert next(indices) == 2
    discard_pickup(cache)
    assert list(grasp_candidate_indices(cache, 3, 99)) == [0, 1]
    assert list(grasp_candidate_indices(cache, 3, 99)) == []
    with pytest.raises(ValueError, match='every candidate'):
        list(grasp_candidate_indices({'grasp_order': [0, 0, 1]}, 3, 0))


def test_score_ties_stable_and_empty_pool_supported():
    order, _ = rank_candidates(np.zeros((3, 3)), np.repeat(np.eye(3)[None], 3, axis=0),
                               [1, 1, 1], 'can', [reference()], GraspRankingConfig())
    assert order == [0, 1, 2]
    order, detail = rank_candidates(np.empty((0, 3)), np.empty((0, 3, 3)), [],
                                    'can', [reference()], GraspRankingConfig())
    assert order is None and detail['status'] == 'empty_candidates'


def test_object_local_tip_invariant_to_world_and_source_frames():
    # A camera-local candidate with nonzero insertion depth, arbitrary robot and object rotations.
    local_rotation = Rotation.from_euler('xyz', [.3, -.6, .4]).as_matrix()
    grasp = Grasp(np.array([.2, -.1, .4]), local_rotation, .05, .015, .9)
    root = Rotation.from_euler('xyz', [.1, .2, -.7]).as_matrix()
    source = Rotation.from_euler('xyz', [-.2, .5, 1.2]).as_matrix()
    root_p, source_p = np.array([2., 3., 1.]), np.array([.3, .4, -.2])
    obj_r = Rotation.from_euler('xyz', [.5, -.1, .8]).as_matrix()
    obj_p = np.array([2.1, 3.5, 1.2])
    pose = candidate_poses_in_env([grasp], source, source_p, root, root_p)[0]
    expected_p = obj_r.T @ (pose[:3, 3] - obj_p)
    expected_r = obj_r.T @ pose[:3, :3]
    world_r = Rotation.from_euler('xyz', [1., .6, -.9]).as_matrix()
    world_p = np.array([-5., 1., 2.])
    moved = candidate_poses_in_env([grasp], source, source_p, world_r @ root, world_r @ root_p + world_p)[0]
    assert np.allclose((moved[:3, 3] - (world_r @ obj_p + world_p)) @ (world_r @ obj_r), expected_p)
    assert np.allclose((world_r @ obj_r).T @ moved[:3, :3], expected_r)
    # The depth contributes along approach, not along a world axis.
    without_depth = candidate_poses_in_env([replace(grasp, depth=0)], source, source_p, root, root_p)[0]
    assert np.allclose(pose[:3, 3] - without_depth[:3, 3], .015 * pose[:3, 0])


def test_configuration_roundtrip_and_validation(tmp_path):
    assert not CollectionConfig().grasp_ranking.reference_bank
    cfg = CollectionConfig(grasp_ranking=GraspRankingConfig(reference_bank='references.json'))
    assert CollectionConfig.from_dict(asdict(cfg)) == cfg
    for values in ({'weight': -1}, {'position_scale_m': 0}, {'angle_scale_deg': float('nan')}, {'support_prior': 0}):
        with pytest.raises(ValueError):
            GraspRankingConfig(**values)
    with pytest.raises(ValueError, match='unknown grasp_ranking'):
        CollectionConfig.from_dict({'grasp_ranking': {'typo': True}})
    path = tmp_path / 'bank.json'
    path.write_text(json.dumps([reference()]))
    rows, digest = load_reference_bank(str(path))
    assert len(rows) == 1 and len(digest) == 64
    invalid = tmp_path / 'invalid.json'
    invalid.write_text(json.dumps([reference(rotation=np.zeros((3, 3)))]))
    with pytest.raises(ValueError, match='Invalid success-reference'):
        load_reference_bank(str(invalid))
