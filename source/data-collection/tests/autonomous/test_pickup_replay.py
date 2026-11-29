"""Correction re-executes the complete pickup without reusing recorded imagery."""
from types import SimpleNamespace

import pytest
import torch

from extdex_data_collection.autonomous.recording.checkpoint import ThrowCheckpoint
from extdex_data_collection.autonomous.recording.pickup_replay import PickupPrefix


def episode(phases=(0, 0, 1, 2, 3, 4, 8)):
    actions = [torch.full((8,), float(index)) for index in range(len(phases))]
    return SimpleNamespace(data={"actions": actions, "autonomous": {
        "phase": [torch.tensor(phase) for phase in phases]},
        "states": {"dummy": torch.ones(100)}, "sensors": {"rgb": torch.ones(10, 4, 4, 3)}})


def test_replay_preserves_every_command_phase_and_optional_preparation():
    original = episode()
    prefix = PickupPrefix.capture(original, source_attempt=2)
    commands = list(prefix.commands("cpu"))
    assert prefix.source_attempt == 2
    assert [phase for _, phase in commands] == [0, 0, 1, 2, 3, 4, 8]
    assert torch.equal(torch.stack([action for action, _ in commands]), torch.stack(original.data["actions"]))
    assert set(vars(prefix)) == {"actions", "phases", "source_attempt"}


def test_saved_prefix_is_independent_of_recorder_and_replayed_commands():
    original = episode()
    expected = torch.stack(original.data["actions"])
    prefix = PickupPrefix.capture(original, source_attempt=0)
    original.data["actions"][0].fill_(100)
    original.data["autonomous"]["phase"][0].fill_(5)
    for action, _ in prefix.commands("cpu"):
        action.fill_(200)
    assert torch.equal(prefix.actions, expected)
    assert int(prefix.phases[0]) == 0
    assert torch.equal(torch.stack([a for a, _ in prefix.commands("cpu")]), expected)


@pytest.mark.parametrize("phases", [(4, 4), (0, 1, 2, 3, 4, 5), (0, 6), (0, 7)])
def test_cannot_cache_a_mid_episode_or_throw_as_pickup(phases):
    with pytest.raises(ValueError, match="timestep zero"):
        PickupPrefix.capture(episode(phases), source_attempt=0)


def test_nonfinite_command_cannot_be_replayed():
    original = episode()
    original.data["actions"][2][0] = float("nan")
    with pytest.raises(ValueError):
        PickupPrefix.capture(original, source_attempt=0)


def test_initial_state_recording_rejects_mid_episode_restart():
    checkpoint = ThrowCheckpoint({})
    with pytest.raises(ValueError, match="timestep zero"):
        checkpoint.record_initial(SimpleNamespace(step=10), 0.0)


def test_recorded_provenance_identifies_full_pickup_length_and_source():
    values = {}
    recorder = SimpleNamespace(episode=SimpleNamespace(add=values.__setitem__))
    prefix = PickupPrefix.capture(episode(), source_attempt=3)
    prefix.record(recorder, replayed=True)
    assert bool(values["autonomous/pickup_replayed"])
    assert int(values["autonomous/pickup_source_attempt"]) == 3
    assert int(values["autonomous/pickup_prefix_steps"]) == 7
