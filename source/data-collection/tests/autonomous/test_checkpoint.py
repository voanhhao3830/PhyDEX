"""Correction restores physical state and controls without rerandomizing a scene."""
from types import SimpleNamespace

import pytest
import torch

from extdex_data_collection.autonomous.recording.checkpoint import (
    ThrowCheckpoint, clone_tree, max_error, mismatch_details,
)


class PhysicsView:
    def __init__(self, count):
        self.fields = {name: torch.ones(count, width) for name, width in (
            ("masses", 1), ("inertias", 9), ("coms", 7), ("material_properties", 3))}

    def __getattr__(self, name):
        operation, field = name.split("_", 1)
        if operation == "get":
            return lambda: self.fields[field].clone()
        def write(value, ids):
            self.fields[field][ids.long()] = value[ids.long()]
        return write


class Articulation:
    fields = {"write_joint_stiffness_to_sim": "joint_stiffness",
              "write_joint_damping_to_sim": "joint_damping",
              "write_joint_effort_limit_to_sim": "joint_effort_limits",
              "write_joint_velocity_limit_to_sim": "joint_vel_limits",
              "set_joint_position_target": "joint_pos_target",
              "set_joint_velocity_target": "joint_vel_target",
              "set_joint_effort_target": "joint_effort_target"}

    def __init__(self, count):
        self.root_physx_view = PhysicsView(count)
        self.data = SimpleNamespace(**{field: torch.full((count, 3), float(i))
                                     for i, field in enumerate(self.fields.values())})

    def __getattr__(self, name):
        def write(value, env_ids):
            getattr(self.data, self.fields[name])[env_ids] = value
        return write


class Scene:
    def __init__(self):
        self.articulations = {"robot": Articulation(2)}
        self.rigid_objects = {"object": SimpleNamespace(root_physx_view=PhysicsView(2))}
        self.state = {"articulation": {"robot": {
            "root_pose": torch.ones(2, 7), "root_velocity": torch.zeros(2, 6),
            "joint_position": torch.ones(2, 3), "joint_velocity": torch.full((2, 3), 0.13)}},
            "rigid_object": {"object": {"root_pose": torch.ones(2, 7),
                                        "root_velocity": torch.zeros(2, 6)}},
            "deformable_object": {}, "gripper": {}}
        self.reset_calls = []

    def __getitem__(self, name):
        return {**self.articulations, **self.rigid_objects}[name]

    def get_state(self, is_relative):
        assert is_relative
        return self.state

    def reset(self, ids):
        self.reset_calls.append(ids.tolist())

    def reset_to(self, state, ids, is_relative):
        for category, assets in state.items():
            for name, fields in assets.items():
                for field, value in fields.items():
                    self.state[category][name][field][ids] = value
        # Isaac Lab reset_to changes both PD targets. The checkpoint must undo it.
        self["robot"].data.joint_vel_target[ids] = state["articulation"]["robot"]["joint_velocity"]

    def write_data_to_sim(self):
        pass

    def update(self, dt):
        assert dt == 0.0


def environment():
    scene = Scene()
    context = SimpleNamespace(progress=SimpleNamespace(lifted=torch.tensor([True, False]),
        elapsed=torch.tensor([1400, 100])), last_step=2)
    action = SimpleNamespace(action=torch.arange(16, dtype=torch.float32).reshape(2, 8),
                             prev_action=torch.full((2, 8), -3.0))
    def reset(ids):
        action.action[ids] = 0
        action.prev_action[ids] = 0
    def process(value):
        action.prev_action.copy_(action.action)
        action.action.copy_(value)
    action.reset, action.process_action, action.apply_action = reset, process, lambda: None
    manager = SimpleNamespace(reset=lambda ids: None)
    env = SimpleNamespace(scene=scene, action_manager=action, device="cpu",
        observation_manager=SimpleNamespace(reset=lambda ids: None, compute=lambda: {}),
        reward_manager=manager, command_manager=manager, termination_manager=manager,
        episode_length_buf=torch.tensor([1400, 100]), common_step_counter=2000,
        sim=SimpleNamespace(forward=lambda: None, has_rtx_sensors=lambda: False))
    return env, context


def test_restore_repeats_state_controls_properties_and_task_progress():
    env, context = environment()
    checkpoint = ThrowCheckpoint.capture(env, context)
    original = clone_tree(checkpoint.data)
    for _ in range(2):
        env.scene.state["rigid_object"]["object"]["root_velocity"][0] = 12
        env.scene["robot"].data.joint_pos_target[0] = 99
        env.scene["object"].root_physx_view.fields["masses"][0] = 9
        env.action_manager.action[0] = 42
        env.action_manager.prev_action[0] = 41
        context.progress.lifted[0] = False
        context.progress.elapsed[0] = 7000
        env.episode_length_buf[0] = 7000
        assert checkpoint.restore(env, context) == 0
        assert max_error(ThrowCheckpoint.capture(env, context).data, original) == 0
        assert max_error(checkpoint.data, original) == 0


def test_compound_randomization_labels_restore_with_physical_checkpoint():
    env, context = environment()
    sample = dict(mass_scale=.75, friction_scale=1.1, position_offset_m=[.01, -.02, 0.], yaw_offset_deg=10.)
    env._compound_randomizer = SimpleNamespace(samples=[dict(sample), {}])
    checkpoint = ThrowCheckpoint.capture(env, context)
    env._compound_randomizer.samples[0] = dict(sample, mass_scale=1.4, yaw_offset_deg=-15.)
    assert checkpoint.restore(env, context) == 0
    assert env._compound_randomizer.samples[0] == sample
    del env._compound_randomizer  # replay creates a task without reset randomization
    assert checkpoint.restore(env, context) == 0
    assert env._compound_randomization_samples[0] == sample


def test_target_crossing_and_net_state_restore_before_retry():
    env, context = environment()
    context.target_goal = SimpleNamespace(previous=torch.ones(2, 3),
        initialized=torch.ones(2, dtype=torch.bool), entered=torch.zeros(2, dtype=torch.bool),
        passing=torch.ones(2, dtype=torch.bool), passed=torch.zeros(2, dtype=torch.bool),
        crossed_score=torch.zeros(2, dtype=torch.long))
    cloth = {'net50': {'positions': torch.ones(4, 3), 'velocities': torch.zeros(4, 3)}}
    def restore(state):
        cloth.clear()
        cloth.update(clone_tree(state))
    env.target_cloth = SimpleNamespace(state=lambda: clone_tree(cloth), restore=restore)
    checkpoint = ThrowCheckpoint.capture(env, context)
    cloth['net50']['positions'].add_(3)
    context.target_goal.passed[0] = True
    context.target_goal.crossed_score[0] = 50
    context.target_goal.previous[0] = -4
    assert checkpoint.restore(env, context) == 0
    assert not context.target_goal.passed[0]
    assert context.target_goal.crossed_score[0] == 0
    assert torch.equal(cloth['net50']['positions'], torch.ones(4, 3))
    assert context.last_step == env.common_step_counter


def test_restore_one_slot_preserves_other_slots():
    env, context = environment()
    checkpoint = ThrowCheckpoint.capture(env, context, 0)
    neighbour = ThrowCheckpoint.capture(env, context, 1)
    checkpoint.restore(env, context, 0)
    assert max_error(ThrowCheckpoint.capture(env, context, 1).data, neighbour.data) == 0
    assert env.scene.reset_calls == [[0]]


def test_batch_restores_each_conditions_own_state_in_one_reset():
    env, context = environment()
    checkpoints = {i: ThrowCheckpoint.capture(env, context, i) for i in (0, 1)}
    context.progress.lifted[:] = False
    env.action_manager.action[:] = 90
    assert ThrowCheckpoint.restore_batch(env, context, checkpoints) == {0: 0.0, 1: 0.0}
    assert env.scene.reset_calls == [[0, 1]]
    assert context.progress.lifted.tolist() == [True, False]


def test_nonfinite_or_missing_state_is_rejected():
    with pytest.raises(RuntimeError, match="Invalid"):
        max_error(torch.tensor(float("nan")), torch.tensor(0.0))
    with pytest.raises(RuntimeError, match="fields changed"):
        max_error({}, {"velocity": torch.zeros(3)})


def test_empty_categories_omitted_by_hdf5_do_not_break_replay():
    assert max_error({"gripper": {}, "pose": torch.ones(7)}, {"pose": torch.ones(7)}) == 0


@pytest.mark.parametrize("serialized", [False, True])
def test_inertia_write_cannot_overwrite_restored_com_frame(serialized, tmp_path):
    env, context = environment()
    checkpoint = ThrowCheckpoint.capture(env, context)
    if serialized:
        import h5py
        # Exercise the key ordering used by the real HDF5 replay loader.
        with h5py.File(tmp_path / "properties.hdf5", "w") as file:
            for name, fields in checkpoint.data["properties"].items():
                for field, value in fields.items():
                    file.create_dataset(f"{name}/{field}", data=value.numpy())
        with h5py.File(tmp_path / "properties.hdf5", "r") as file:
            checkpoint.data["properties"] = {
                name: {field: torch.tensor(value[:]) for field, value in group.items()}
                for name, group in file.items()}
    view = env.scene["object"].root_physx_view
    write_inertias = view.set_inertias

    def refactor_inertia(value, ids):
        write_inertias(value, ids)
        # PhysX inertia writes can also change the COM frame orientation.
        view.fields["coms"][ids.long(), 5] += 0.000116

    view.set_inertias = refactor_inertia
    view.fields["inertias"][0] *= 2
    neighbour = ThrowCheckpoint.capture(env, context, 1)
    assert checkpoint.restore(env, context) == 0
    assert max_error(ThrowCheckpoint.capture(env, context, 1).data, neighbour.data) == 0


def test_mismatch_diagnostic_identifies_property_and_values():
    expected = {"properties": {"object": {"coms": torch.zeros(7)}}}
    actual = clone_tree(expected)
    actual["properties"]["object"]["coms"][5] = 0.000116
    details = mismatch_details(actual, expected)
    assert list(details) == ["properties/object/coms"]
    assert details["properties/object/coms"] == {
        "max_error": pytest.approx(0.000116), "flat_index": 5,
        "recorded": 0.0, "restored": pytest.approx(0.000116)}
    assert mismatch_details(expected, expected) == {}


def test_checkpoint_restores_fluid_positions_and_velocities():
    env, context = environment()
    water = {'positions': torch.tensor([[.1,.2,.3],[.1,.2,.31]],dtype=torch.float64),
             'velocities': torch.tensor([[1.,2.,3.],[0.,1.,2.]],dtype=torch.float64)}
    def restore(state):
        water.update(clone_tree(state))
    env.fluid_payload = SimpleNamespace(state=lambda: clone_tree(water), restore=restore)
    checkpoint = ThrowCheckpoint.capture(env, context)
    water['positions'] += 10
    water['velocities'].zero_()
    assert checkpoint.restore(env, context) == 0.
    assert max_error(water, checkpoint.data['fluid']) == 0.
