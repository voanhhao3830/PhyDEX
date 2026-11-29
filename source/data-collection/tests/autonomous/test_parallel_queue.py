"""Condition scheduling for parallel collection; no simulator required."""
import numpy as np
import pytest

from extdex_data_collection.autonomous.config import CollectionConfig, ManualGraspConfig
from extdex_data_collection.autonomous.runtime.profiling import measure


def config(**overrides):
    values = dict(task="ExtDex-Inertial-ThrowObject-Sphere-v0", grasp_source="manual",
                  manual_grasp=ManualGraspConfig(), num_episodes=3, max_attempts=3,
                  position_jitter=0.0, mass_range=(0.03, 0.03), motion_source="ik",
                  use_preparation=False, use_collision_constraint=False)
    values.update(overrides)
    return CollectionConfig(**values)


def queue(**overrides):
    from extdex_data_collection.autonomous.collection.scheduling import ConditionQueue
    return ConditionQueue(config(**overrides), (0.46, 0.0, 0.021))


def outcome(item, *, success=False, residual=None, delay=None, offset=None):
    return {"success": success, "opening_error_xy": residual,
            "measured_release_delay": delay,
            "target_offset": (item["offset"] if offset is None else offset)}


def test_every_condition_is_queued_once_up_front():
    q = queue(num_episodes=4)
    taken = [q.take() for _ in range(4)]
    assert [t["condition_id"] for t in taken] == [0, 1, 2, 3]
    assert all(t["attempt_id"] == 0 and t["previous_offset"] is None for t in taken)
    assert q.take() is None


@pytest.mark.parametrize('quota', [None, 1])
def test_finished_slot_is_saved_before_its_neighbour_finishes(tmp_path, quota):
    """Exercise the collection driver without importing Isaac Sim or planning."""
    import ast
    from dataclasses import asdict
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import time
    import torch
    from extdex_data_collection.autonomous.collection.parallel_timing import BatchTiming

    source = Path(__file__).resolve().parents[2]/"extdex_data_collection/autonomous/collection/parallel.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ParallelThrowingCollector")
    run = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    clock, saved = [0], []

    class Queue:
        def __init__(self, *args):
            self.pending = [{"condition_id": 0, "attempt_id": 0}, {"condition_id": 1, "attempt_id": 0}]
            self.succeeded = set()

        def take(self, condition_id=None):
            return self.pending.pop(0) if self.pending else None

        def retire(self, item, result):
            self.succeeded.add(item["condition_id"])

    class Session:
        def __init__(self, index, end):
            self.finished = self.saved = False
            self.index, self.end = index, end
            self.recorder = SimpleNamespace(before=lambda *args: None, after=lambda **kwargs: None,
                                             finish=lambda success: index)

        def advance(self):
            return None if self.finished else (torch.zeros(8), 0)

        def observe(self, phase):
            self.finished = clock[0] >= self.end

        def result(self):
            return {"success": True}

    def step(action):
        clock[0] += 1

    writer = SimpleNamespace(write_episode=lambda ep: saved.append((ep, clock[0])),
                             flush=lambda: None, close=lambda: None)
    namespace = dict(asdict=asdict, json=json, time=time, ConditionQueue=Queue, measure=measure,
                     BatchTiming=lambda ids: BatchTiming(ids, clock=lambda: clock[0]),
                     env_slice=lambda state, index: {},
                     create_writer=lambda *args: writer)
    exec(compile(ast.Module(body=[run], type_ignores=[]), str(source), "exec"), namespace)
    env = SimpleNamespace(num_envs=2, action_manager=SimpleNamespace(action=torch.zeros(2, 8)), step=step,
                          scene=SimpleNamespace(get_state=lambda **kwargs: {}),
                          cfg=SimpleNamespace(scene=SimpleNamespace(
                              manipulated_object=SimpleNamespace(init_state=SimpleNamespace(pos=(0, 0, 0))))))
    collector = SimpleNamespace(directory=tmp_path/"run", config=config(num_episodes=2, success_target=quota), env=env, ctx=None,
                                stop_requested=lambda: False,
                                condition_cache={}, _summary=lambda *args: None, prepare_grasps=lambda sessions: None,
                                start_batch=lambda items: {0: Session(0, 1), 1: Session(1, 3)})
    assert namespace["run"](collector)
    if quota:
        assert saved == [(0, 1)] and clock == [1]
        return
    assert saved == [(0, 1), (1, 3)]
    waits = [json.loads(line) for line in (tmp_path/'run/parallel_waits.jsonl').read_text().splitlines()]
    assert [row['peer_wait_s'] for row in waits] == [2, 0]
    assert [row['attempt_wall_s'] for row in waits] == [1, 3]


def test_rejected_spawn_batches_do_not_export_or_skip_pending_conditions(tmp_path):
    import ast
    from dataclasses import asdict
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import time
    from extdex_data_collection.autonomous.collection.scheduling import ConditionQueue
    from extdex_data_collection.autonomous.collection.parallel_timing import BatchTiming

    source = Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/collection/parallel.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'ParallelThrowingCollector')
    run = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    batches, saved, closed = [], [], []
    writer = SimpleNamespace(write_episode=lambda ep: saved.append(ep),
                             close=lambda: closed.append(True))
    namespace = dict(asdict=asdict, json=json, time=time, ConditionQueue=ConditionQueue,
        BatchTiming=BatchTiming, create_writer=lambda *args: writer)
    exec(compile(ast.Module(body=[run], type_ignores=[]), str(source), 'exec'), namespace)

    def reject(items):
        batches.append([item['condition_id'] for item in items.values()])
        items.clear()
        return {}

    env = SimpleNamespace(num_envs=2, cfg=SimpleNamespace(scene=SimpleNamespace(
        manipulated_object=SimpleNamespace(init_state=SimpleNamespace(pos=(0, 0, 0))))))
    collector = SimpleNamespace(directory=tmp_path/'run', config=config(num_episodes=5), env=env,
        ctx=None, stop_requested=lambda: False, start_batch=reject, _summary=lambda *args: None)
    assert not namespace['run'](collector)
    assert batches == [[0, 1], [2, 3], [4]]
    assert saved == [] and closed == [True]


def test_a_success_retires_the_condition_and_frees_the_slot():
    q = queue()
    item = q.take()
    q.retire(item, outcome(item, success=True))
    assert q.succeeded == {item["condition_id"]}
    assert all(p["condition_id"] != item["condition_id"] for p in q.pending)


def test_a_failure_corrects_offset_but_keeps_release_delay_fixed():
    q = queue()
    item = q.take()
    q.retire(item, outcome(item, residual=[0.2, -0.4], delay=0.037))
    requeued = next(p for p in q.pending if p["condition_id"] == item["condition_id"])
    assert requeued["attempt_id"] == 1
    # Proportional correction from the offset that actually planned.
    np.testing.assert_allclose(requeued["offset"], [-0.1, 0.2])
    np.testing.assert_allclose(requeued["previous_offset"], [0.0, 0.0])
    assert requeued["release_delay"] == pytest.approx(item["release_delay"])


def test_the_correction_is_clipped_to_the_offset_bound():
    q = queue()
    item = q.take()
    q.retire(item, outcome(item, residual=[-5.0, 5.0]))
    requeued = next(p for p in q.pending if p["condition_id"] == item["condition_id"])
    np.testing.assert_allclose(requeued["offset"], [0.35, -0.35])


def test_a_planning_failure_without_a_throw_keeps_the_offset_unchanged():
    """No residual means no correction signal; only the attempt counter moves."""
    q = queue()
    item = q.take()
    q.retire(item, outcome(item, residual=None))
    requeued = next(p for p in q.pending if p["condition_id"] == item["condition_id"])
    np.testing.assert_allclose(requeued["offset"], item["offset"])
    assert requeued["previous_offset"] is None and requeued["attempt_id"] == 1


def test_a_condition_stops_being_requeued_once_its_attempts_are_spent():
    q = queue(num_episodes=1, max_attempts=2)
    item = q.take()
    for expected in (1, None):
        q.retire(item, outcome(item, residual=[0.1, 0.1]))
        item = q.take()
        assert (None if item is None else item["attempt_id"]) == expected
    assert q.succeeded == set()


def test_a_retry_can_be_taken_for_its_original_environment_slot():
    q = queue(num_episodes=3)
    item = q.take()
    q.retire(item, outcome(item, residual=[0.1, 0.1]))
    retry = q.take(condition_id=item["condition_id"])
    assert retry["condition_id"] == item["condition_id"] and retry["attempt_id"] == 1
    assert retry["condition"] == item["condition"]
    assert [q.take()["condition_id"], q.take()["condition_id"]] == [1, 2]
    assert q.take(condition_id=item["condition_id"]) is None


def test_delay_stays_fixed_after_multiple_measured_releases():
    q = queue(num_episodes=1, max_attempts=4)
    item = q.take()
    for measured in (0.08, 0.11, None):
        q.retire(item, outcome(item, residual=[0.1, 0.1], delay=measured))
        item = q.take()
        assert item["release_delay"] == q.config.release_delay


def test_randomization_off_leaves_mass_unset_and_keeps_the_nominal_pose():
    """The collector must impose nothing; domain randomization owns both."""
    from extdex_data_collection.autonomous.collection.scheduling import sample_condition
    nominal = (0.46, 0.0, 0.0185)
    c = sample_condition(config(randomize_conditions=False, mass_range=(0.01, 0.25),
                                position_jitter=0.05), 3, nominal)
    assert c["mass"] is None
    np.testing.assert_allclose(c["position"], nominal)


def test_randomization_off_is_independent_of_the_condition_index():
    from extdex_data_collection.autonomous.collection.scheduling import sample_condition
    cfg = config(randomize_conditions=False, position_jitter=0.05)
    first = sample_condition(cfg, 0, (0.46, 0.0, 0.0185))
    second = sample_condition(cfg, 7, (0.46, 0.0, 0.0185))
    assert first == second


def test_randomization_on_still_samples_mass_and_jitters_position():
    from extdex_data_collection.autonomous.collection.scheduling import sample_condition
    cfg = config(randomize_conditions=True, mass_range=(0.01, 0.25), position_jitter=0.05)
    c = sample_condition(cfg, 0, (0.46, 0.0, 0.0185))
    assert 0.01 <= c["mass"] <= 0.25
    assert c["position"] != [0.46, 0.0, 0.0185]
    assert abs(c["position"][0] - 0.46) <= 0.05 and abs(c["position"][1]) <= 0.05
    assert c["position"][2] == 0.0185   # height is never jittered
