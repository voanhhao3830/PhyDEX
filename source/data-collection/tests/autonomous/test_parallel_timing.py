"""Analytical wall-clock cases for shared-reset waiting."""
import pytest

from extdex_data_collection.autonomous.collection.parallel_timing import BatchTiming


def test_own_export_is_excluded_from_peer_wait():
    now = [10.]
    timer = BatchTiming([0, 1], clock=lambda: now[0])
    now[0] = 20.; timer.finish(0)
    timer.begin_save(0)
    now[0] = 23.; timer.save(0)
    now[0] = 35.; timer.finish(1)
    timer.begin_save(1)
    now[0] = 39.; timer.save(1)
    rows = timer.report()
    assert rows[0] == dict(attempt_wall_s=10., completion_gap_s=15., result_save_s=3.,
                           peer_wait_s=12., batch_wall_s=25., batch_slots=2)
    assert rows[1]['peer_wait_s'] == 0.
    assert rows[1]['result_save_s'] == 4.


@pytest.mark.parametrize('slots', [[0], [0, 1, 2, 3]])
def test_simultaneous_finish_has_no_peer_wait_even_with_serial_exports(slots):
    now = [0.]
    timer = BatchTiming(slots, clock=lambda: now[0])
    now[0] = 10.
    for slot in slots:
        timer.finish(slot)
    for slot in slots:
        timer.begin_save(slot)
        now[0] += 2.
        timer.save(slot)
        timer.finish(slot)  # revisiting a finished slot preserves its original time
    assert all(row['peer_wait_s'] == row['completion_gap_s'] == 0. for row in timer.report().values())


def test_unfinished_batch_cannot_be_reported_as_zero_wait():
    timer = BatchTiming([0, 1])
    timer.finish(0)
    timer.begin_save(0)
    timer.save(0)
    with pytest.raises(RuntimeError, match='every participating slot'):
        timer.report()
