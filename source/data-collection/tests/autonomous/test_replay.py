import numpy as np
import pytest
import torch
from extdex_data_collection.autonomous.recording.replay import state_error


def test_empty_isaac_scene_categories_are_not_required_in_hdf5():
    actual = {"deformable_object": {}, "rigid_object": {"object": {"root_pose": torch.ones(1, 7)}}}
    recorded = {"rigid_object": {"object": {"root_pose": np.ones((2, 7))}}}
    assert state_error(actual, recorded, 0) == 0.0
    actual["rigid_object"]["object"]["root_pose"][0, 0] += .25
    assert state_error(actual, recorded, 1) == .25


def test_missing_populated_state_is_still_an_error():
    with pytest.raises(KeyError):
        state_error({"articulation": {"robot": {"joint_position": torch.zeros(1, 6)}}}, {}, 0)


def test_replay_records_live_observations_before_action_and_state_after():
    from types import SimpleNamespace
    from extdex_data_collection.autonomous.recording.replay import execute_episode
    state = [10]
    events = []
    def step(action):
        events.append(("step", float(action[0, 0])))
        state[0] += 1
    recorder = SimpleNamespace(before=lambda action, phase: events.append(("before", state[0], phase)),
                               after=lambda: events.append(("after", state[0])),
                               reset_wrench_history=lambda: events.append(("reset",)))
    episode = {"actions": np.array([[1.], [2.]]), "autonomous": {"phase": [3, 4]}}
    checkpoint = SimpleNamespace(restore=lambda *args: events.append(("restore",)))
    execute_episode(SimpleNamespace(device="cpu", step=step), None, episode, recorder=recorder,
                    checkpoint=checkpoint, checkpoint_step=1)
    assert events == [("before", 10, 3), ("step", 1.), ("after", 11),
                      ("restore",), ("reset",), ("before", 11, 4), ("step", 2.), ("after", 12)]


def test_replay_allows_explicit_scoring_change_but_not_geometry_change():
    from extdex_data_collection.autonomous.recording.replay import same_target_geometry
    original = {'kind': 'container', 'depth': .1}
    assert same_target_geometry(dict(original, success_mode='center_overlap'), original)
    assert not same_target_geometry(dict(original, depth=.2), original)


def test_replay_geometry_accepts_json_serialized_tuples():
    from extdex_data_collection.autonomous.recording.replay import same_target_geometry
    assert same_target_geometry({'center': (1., 2., 3.)}, {'center': [1., 2., 3.]})
