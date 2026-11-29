"""Landing termination must preserve bounces, motion, and task success dwell."""
import pytest

from extdex_data_collection.autonomous.collection.completion import LandingRest


def quiet(rest, *, phase=7, released=True, linear=0., angular=0., joint=0.):
    return rest.update(phase, released, linear, angular, joint)


def test_rest_requires_a_full_second_after_braking_and_release():
    rest = LandingRest(1 / 240)
    for _ in range(300):
        assert not quiet(rest, phase=6)
        assert not quiet(rest, released=False)
    for _ in range(239):
        assert not quiet(rest)
    assert quiet(rest)


@pytest.mark.parametrize("movement", [{"linear": .02}, {"angular": .2}, {"joint": .1},
                                     {"linear": float("nan")}])
def test_a_bounce_spin_or_robot_motion_restarts_the_rest_window(movement):
    rest = LandingRest(.1)
    for _ in range(9):
        assert not quiet(rest)
    assert not quiet(rest, **movement)
    for _ in range(9):
        assert not quiet(rest)
    assert quiet(rest)


def test_longer_task_containment_dwell_is_allowed_to_finish_first():
    rest = LandingRest(.1, containment_s=2.0)
    for _ in range(20):
        assert not quiet(rest)
    assert quiet(rest)
