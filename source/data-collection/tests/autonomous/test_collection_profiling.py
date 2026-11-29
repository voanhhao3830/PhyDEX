"""Nested stage timings retain failures and avoid double counting elapsed time."""
import pytest

from extdex_data_collection.autonomous.runtime.profiling import StageTimings, measure, stage, timing_report


def test_nested_timings_partition_wall_time_and_reset_context_after_failure():
    clock = iter([0., 1., 4., 6.])
    profile = StageTimings(clock=lambda: next(clock))

    @stage("inner")
    def fail():
        raise ValueError("test failure")

    with pytest.raises(ValueError, match="test failure"):
        with profile.activate(), measure("outer"):
            fail()
    assert profile.report() == {
        "inner": {"calls": 1, "inclusive_s": 3., "exclusive_s": 3.},
        "outer": {"calls": 1, "inclusive_s": 6., "exclusive_s": 3.},
    }
    assert timing_report() == {}


def test_report_is_a_snapshot():
    clock = iter([0., 2., 2., 5.])
    profile = StageTimings(clock=lambda: next(clock))
    with profile.activate():
        with measure("work"):
            pass
        first = timing_report()
        with measure("work"):
            pass
    assert first["work"]["inclusive_s"] == 2.
    assert profile.report()["work"] == {"calls": 2, "inclusive_s": 5., "exclusive_s": 5.}
