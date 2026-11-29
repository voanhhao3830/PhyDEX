"""Aim-correction methods. Pure NumPy plus a solver thread; no simulator."""
import numpy as np
import pytest

from extdex_data_collection.autonomous.collection.correction import (
    DfolsCorrection, Evaluation, PhysicalSuccess, ProportionalCorrection, clip_offset)


def drive(correction, respond, limit=40):
    """Run the caller side of the loop, answering each request with `respond`."""
    offsets = []
    for _ in range(limit):
        offset = correction.next_offset()
        if offset is None:
            break
        offsets.append(offset.copy())
        correction.submit(respond(offset), offset)
    correction.close()
    return offsets


# -- proportional ------------------------------------------------------------

def test_proportional_applies_half_the_measured_error():
    c = ProportionalCorrection(np.zeros(2))
    np.testing.assert_allclose(c.next_offset(), [0.0, 0.0])
    c.submit(Evaluation(False, np.array([0.2, -0.4])), np.zeros(2))
    np.testing.assert_allclose(c.next_offset(), [-0.1, 0.2])
    np.testing.assert_allclose(c.previous_offset(), [0.0, 0.0])


def test_proportional_clips_to_the_offset_bound():
    c = ProportionalCorrection(np.zeros(2))
    c.submit(Evaluation(False, np.array([-5.0, 5.0])), np.zeros(2))
    np.testing.assert_allclose(c.next_offset(), [0.35, -0.35])


def test_proportional_keeps_its_offset_when_a_throw_yields_no_residual():
    c = ProportionalCorrection(np.array([0.1, 0.1]))
    c.submit(Evaluation(False, None), np.array([0.1, 0.1]))
    np.testing.assert_allclose(c.next_offset(), [0.1, 0.1])
    assert c.previous_offset() is None


def test_proportional_stops_on_a_physical_success():
    c = ProportionalCorrection(np.zeros(2))
    c.submit(Evaluation(True, None), np.zeros(2))
    assert c.next_offset() is None and c.outcome()["success"] is True


def test_proportional_permits_offset_backtracking_but_freezes_plan_inputs():
    assert ProportionalCorrection(np.zeros(2)).allows_backtracking is True
    assert ProportionalCorrection(np.zeros(2)).freezes_plan_inputs is True


# -- dfols -------------------------------------------------------------------

def linear_response(bias):
    """A throw whose opening error is the offset minus the bias that cancels it."""
    def respond(offset):
        error = np.asarray(offset, dtype=float) - bias
        return Evaluation(bool(np.linalg.norm(error) < 0.02), error)
    return respond


def test_dfols_converges_onto_the_offset_that_cancels_the_error():
    bias = np.array([0.12, -0.08])
    c = DfolsCorrection(np.zeros(2), budget=25, points=5)
    offsets = drive(c, linear_response(bias))
    assert c.outcome()["success"] is True, c.outcome()
    np.testing.assert_allclose(offsets[-1], bias, atol=0.02)


def test_dfols_spends_its_first_evaluations_building_the_model():
    c = DfolsCorrection(np.zeros(2), budget=20, points=5)
    offsets = drive(c, lambda o: Evaluation(False, np.asarray(o) - np.array([9.0, 9.0])))
    # Never solvable inside the bound, so the whole budget is spent.
    assert len(offsets) >= 5
    assert c.outcome()["success"] is False


def test_dfols_never_requests_an_offset_outside_the_bound():
    c = DfolsCorrection(np.zeros(2), budget=25, points=5)
    offsets = drive(c, lambda o: Evaluation(False, np.asarray(o) - np.array([9.0, 9.0])))
    assert offsets, "expected at least one requested offset"
    for offset in offsets:
        assert np.all(np.abs(offset) <= 0.35 + 1e-9)


def test_dfols_refuses_a_budget_smaller_than_its_model():
    with pytest.raises(ValueError, match="at least 5 attempts"):
        DfolsCorrection(np.zeros(2), budget=4, points=5)


def test_dfols_rejects_an_unsupported_model_size():
    with pytest.raises(ValueError, match="three-point|five-point"):
        DfolsCorrection(np.zeros(2), budget=20, points=4)


def test_dfols_freezes_plan_inputs_and_forbids_backtracking():
    c = DfolsCorrection(np.zeros(2), budget=20, points=5)
    try:
        assert c.freezes_plan_inputs is True
        assert c.allows_backtracking is False
        assert c.previous_offset() is None
    finally:
        c.close()


def test_dfols_reports_a_missing_residual_instead_of_inventing_one():
    """A fabricated residual would be attributed to a real offset."""
    c = DfolsCorrection(np.zeros(2), budget=20, points=5)
    drive(c, lambda o: Evaluation(False, None))
    assert "finite opening error" in c.outcome()["message"]
    assert c.outcome()["success"] is False


def test_closing_a_dfols_solve_releases_its_worker_thread():
    c = DfolsCorrection(np.zeros(2), budget=20, points=5)
    assert c.next_offset() is not None
    c.close()
    assert not c._worker.is_alive()


def test_clip_offset_is_symmetric_and_elementwise():
    np.testing.assert_allclose(clip_offset([1.0, -1.0]), [0.35, -0.35])
    np.testing.assert_allclose(clip_offset([0.1, -0.2]), [0.1, -0.2])
