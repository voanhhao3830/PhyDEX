"""Measured timing changes must not reuse an aim residual from the old delay."""
from types import SimpleNamespace

import numpy as np
import pytest

from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.collection.release_timing import calibrate_release
from extdex_data_collection.autonomous.collection.scheduling import ConditionQueue


def test_default_preserves_fixed_delay_and_opt_in_is_validated():
    assert calibrate_release(CollectionConfig(), .05, False, .2) == (.05, False, False, 'disabled')
    for options in ({'adaptive_release_timing': 1}, {'correction_method': 'dfols'},
                    {'release_delay': float('nan')}, {'release_delay': .4}):
        with pytest.raises(ValueError, match='adaptive_release_timing'):
            CollectionConfig(**{'adaptive_release_timing': True, **options})


@pytest.mark.parametrize('measured', [None, float('nan'), float('inf'), 0., -.1, .301])
def test_invalid_measurement_does_not_consume_calibration(measured):
    result = calibrate_release(CollectionConfig(adaptive_release_timing=True), .05, False, measured)
    assert result == (.05, False, False, 'no_usable_measurement')


def test_bounded_once_per_grasp_and_reset():
    config = CollectionConfig(adaptive_release_timing=True)
    assert calibrate_release(config, .05, False, .25) == (.1, True, True, 'calibrated')
    assert calibrate_release(config, .1, True, .25) == (.1, True, False, 'frozen_after_calibration')
    assert calibrate_release(config, .1, True, .25, reselect=True) == (.05, False, False, 'new_grasp')
    assert calibrate_release(config, .05, False, .055) == (.05, True, False, 'within_deadband')
    assert calibrate_release(config, .19, False, .3)[0] == .2
    assert calibrate_release(config, .05, False, .01)[0] == pytest.approx(.03)
    assert calibrate_release(config, .05, False, .2, success=True)[0] == .05


def test_queue_calibrates_then_corrects_aim_then_resets_for_new_grasp():
    queue = ConditionQueue(CollectionConfig(num_episodes=1, max_attempts=5,
                                            adaptive_release_timing=True), (0, 0, 0))
    item = queue.take()
    result = dict(success=False, target_offset=[.1, .2], opening_error_xy=[.2, .1],
                  measured_release_delay=.15)
    queue.retire(item, result)
    retry = queue.take()
    assert retry['release_delay'] == pytest.approx(.1)
    np.testing.assert_allclose(retry['offset'], [.1, .2])
    assert retry['previous_offset'] is None
    queue.retire(retry, result.copy())
    aim_retry = queue.take()
    assert aim_retry['release_delay'] == pytest.approx(.1)
    np.testing.assert_allclose(aim_retry['offset'], [0, .15])
    queue.retire(aim_retry, {**result, 'reselect_grasp': True})
    new_grasp = queue.take()
    assert new_grasp['release_delay'] == .05 and not new_grasp['timing_calibrated']
    np.testing.assert_array_equal(new_grasp['offset'], [0, 0])


def test_real_single_retry_loop_uses_new_delay_and_resets_on_reselection(tmp_path):
    from test_loaded_pickup_retry import (compile_method, method, Path, json, time,
        sample_condition, make_correction, Evaluation, InvalidPickup, discard_pickup,
        MotionFailure, PlanningFailure)
    config = CollectionConfig(output_dir=str(tmp_path / 'run'), num_episodes=1,
                              max_attempts=5, adaptive_release_timing=True)
    import torch
    calls, results = [], []
    collector = SimpleNamespace(config=config,
        env=SimpleNamespace(cfg=SimpleNamespace(scene=SimpleNamespace(
            manipulated_object=SimpleNamespace(init_state=SimpleNamespace(pos=(0, 0, 0)))))),
        ctx=SimpleNamespace(success=[False]), measured_release_delay=None, release_state=None,
        _summary=lambda directory, rows, *args: results.extend(rows[-1:]))
    collector.env.cfg.target_goal = {'axes': np.eye(3)}
    collector.release_state = torch.tensor([.2, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    collector.release_target = torch.zeros(3)
    collector.release_target_motion = None
    def attempt(condition, index, attempt_id, offset, previous, delay, directory):
        calls.append((delay, previous, offset.copy()))
        collector.measured_release_delay = .15
        collector.recorder = SimpleNamespace(finish=lambda success: success,
                                             episode=SimpleNamespace(add=lambda *args: None))
        if attempt_id == 2:
            raise InvalidPickup('reselect')
        if attempt_id == 4:
            collector.ctx.success[0] = True
    collector.attempt = attempt
    writer = SimpleNamespace(count=0, flush=lambda: None, close=lambda: None)
    def save(value):
        writer.count += 1
    writer.write_episode = save
    run = compile_method(method('throwing.py', 'ThrowingCollector', 'run'),
        Path=Path, json=json, time=time, np=np, sample_condition=sample_condition,
        make_correction=make_correction, Evaluation=Evaluation, InvalidPickup=InvalidPickup,
        discard_pickup=discard_pickup, AttemptFailed=RuntimeError, MotionFailure=MotionFailure,
        PlanningFailure=PlanningFailure, create_writer=lambda *args: writer)
    assert run(collector)
    assert [v[0] for v in calls] == pytest.approx([.05, .1, .1, .05, .1])
    assert all(calls[i][1] is None for i in (0, 1, 3, 4))
    np.testing.assert_allclose([v[2] for v in calls], [[0, 0], [0, 0], [-.1, 0], [0, 0], [0, 0]])
    assert results[-1]['release_timing_update'] == 'success'
