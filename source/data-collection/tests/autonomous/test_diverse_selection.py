"""Confidence/diversity ordering must retain fallbacks and retry state."""
from types import SimpleNamespace

import numpy as np
import pytest

from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.grasping.diverse_selection import (
    confidence_diverse_order, configure_diverse_selection)
from extdex_data_collection.autonomous.grasping.grasp_selection import grasp_candidate_indices


def grasp(x, score, rotation=None):
    return SimpleNamespace(position=np.array([x, 0., 0.]), score=score,
                           rotation=np.eye(3) if rotation is None else rotation)


def test_representatives_precede_near_duplicates_and_keep_all_candidates():
    grasps = [grasp(.002, .94), grasp(0., .95), grasp(.10, .8), grasp(.101, .7)]
    order, groups = confidence_diverse_order(grasps)
    assert order == [1, 2, 0, 3]
    assert groups == [0, 0, 1, 1]
    assert sorted(order) == list(range(4))


def test_finger_swap_is_same_grasp_but_different_approach_is_distinct():
    swap = np.diag([1., -1., -1.])
    side = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    order, groups = confidence_diverse_order([grasp(0, .9), grasp(0, .8, swap), grasp(0, .7, side)])
    assert order == [0, 2, 1]
    assert groups == [0, 0, 1]


def test_neighbour_chain_does_not_merge_distant_poses():
    order, groups = confidence_diverse_order([grasp(0, .9), grasp(.009, .8), grasp(.018, .7)])
    assert order == [0, 2, 1]
    assert groups == [0, 0, 1]


def test_configured_order_survives_physical_retries_without_refilling():
    config = CollectionConfig(grasp_selection='confidence_diverse')
    cache = {}
    configure_diverse_selection(config, ([grasp(0, .9), grasp(.001, .8), grasp(.1, .7)], None, None), cache)
    assert next(grasp_candidate_indices(cache, 3, 7)) == 0
    assert next(grasp_candidate_indices(cache, 3, 7)) == 2
    assert list(grasp_candidate_indices(cache, 3, 7)) == [1]
    assert list(grasp_candidate_indices(cache, 3, 7)) == []


def test_seeded_policy_preserves_existing_cache_and_random_order():
    cache = {'grasp_remaining': [3, 1]}
    configure_diverse_selection(CollectionConfig(), ([], None, None), cache)
    assert cache == {'grasp_remaining': [3, 1]}
    assert list(grasp_candidate_indices(cache, 4, 7)) == [1, 3]


def test_empty_ties_and_new_observation():
    assert confidence_diverse_order([]) == ([], [])
    assert confidence_diverse_order([grasp(0, .9), grasp(.1, .9)])[0] == [0, 1]
    cache = {'grasp_remaining': [], 'grasp_order': [9]}
    configure_diverse_selection(CollectionConfig(grasp_selection='confidence_diverse'),
                                ([grasp(0, .9)], None, None), cache)
    assert list(grasp_candidate_indices(cache, 1, 7)) == [0]


def test_empty_detection_retires_condition_instead_of_retrying_same_cached_scene():
    from extdex_data_collection.autonomous.grasping.grasp_selection import grasp_pool_exhausted
    from extdex_data_collection.autonomous.collection.scheduling import ConditionQueue
    config=CollectionConfig(num_episodes=2,max_attempts=5,grasp_selection='confidence_diverse')
    cache={}
    assert not grasp_pool_exhausted(cache)  # No observation yet.
    cache['grasps']=([],None,None)
    configure_diverse_selection(config,cache['grasps'],cache)
    assert 'grasp_remaining' not in cache
    assert grasp_pool_exhausted(cache)
    queue=ConditionQueue(config,[.5,0,.92]);item=queue.take()
    result=dict(success=False,grasp_pool_exhausted=grasp_pool_exhausted(cache),
        target_offset=[0.,0.],opening_error_xy=None,measured_release_delay=None)
    queue.retire(item,result)
    assert queue.take(condition_id=item['condition_id']) is None
    assert queue.take()['condition_id']==1
    cache['grasps']=([grasp(0,.9)],None,None)
    configure_diverse_selection(config,cache['grasps'],cache)
    assert not grasp_pool_exhausted(cache)
    cache.update(grasps=([],None,None),pickup_prefix=object())
    assert not grasp_pool_exhausted(cache)  # A validated pickup remains reusable.


@pytest.mark.parametrize('values', [dict(grasp_selection='bad'),
    dict(grasp_diversity_position_m=0), dict(grasp_diversity_position_m=float('nan')),
    dict(grasp_diversity_angle_deg=181), dict(grasp_diversity_angle_deg=0),
    dict(grasp_selection='confidence_diverse', grasp_ranking={'reference_bank':'bank.json'})])
def test_invalid_selection_settings(values):
    with pytest.raises(ValueError):
        CollectionConfig.from_dict(values)
