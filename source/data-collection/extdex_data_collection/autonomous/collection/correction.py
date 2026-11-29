"""Aim correction driven by measured physical throws.

Two methods over the same two-component target offset, both bounded to +/-0.35 m:

``proportional``
    Applies half the measured opening error. Initial scene, pickup commands,
    optimizer initialization, and release delay stay fixed within a correction.
    Optional timing calibration starts a fresh correction at the adopted offset.
    A proposed
    offset that cannot be planned is retried at half and a quarter of the change
    from the last offset that did plan. Exhaustion selects a new grasp instead
    of executing the previous known miss again.

``dfols``
    Derivative-free least squares over the two offset components, one physical
    throw per objective evaluation. The local model is only valid if every
    residual belongs to the exact offset requested, so for the duration of a
    solve the warm start and release delay are frozen and the planner does not
    backtrack. The solver runs on its own thread and blocks on each evaluation;
    the caller keeps ownership of the simulator and answers with a measurement.

Numerical convergence is never success on its own: a solve ends successfully
only when the task's own criterion passes for a physically executed throw.
"""
from dataclasses import dataclass
from threading import Condition, Thread

import numpy as np

OFFSET_BOUND = 0.35
PROPORTIONAL_GAIN = 0.5
TRUST_REGION_BEGIN = 0.04
TRUST_REGION_END = 0.002


class PhysicalSuccess(Exception):
    """Raised inside a DFO-LS evaluation to stop the solve on a real success."""


class CorrectionClosed(Exception):
    """Raised inside a DFO-LS evaluation when the caller abandons the solve."""


@dataclass(frozen=True)
class Evaluation:
    """One physical throw's outcome at a requested offset."""
    success: bool
    error: np.ndarray | None


def clip_offset(offset):
    return np.clip(np.asarray(offset, dtype=float), -OFFSET_BOUND, OFFSET_BOUND)


class ProportionalCorrection:
    """Half the measured opening error, fed back as a target offset."""

    freezes_plan_inputs = True
    allows_backtracking = True

    def __init__(self, initial_offset, budget=None, points=5, restarts=False):
        self.offset = clip_offset(initial_offset)
        self.previous = None
        self.finished = False
        self.message = "Proportional correction pending"

    def next_offset(self):
        return None if self.finished else self.offset.copy()

    def submit(self, evaluation, adopted_offset):
        if evaluation.success:
            self.finished = True
            self.message = "Physical throw succeeded"
            return
        if evaluation.error is None:
            # A throw that produced no usable release state carries no correction
            # signal; keep the offset and spend another attempt.
            return
        self.previous = clip_offset(adopted_offset)
        self.offset = clip_offset(self.previous - PROPORTIONAL_GAIN * np.asarray(evaluation.error, dtype=float))

    def previous_offset(self):
        return None if self.previous is None else self.previous.copy()

    def close(self):
        self.finished = True

    def outcome(self):
        return {"method": "proportional", "success": self.message == "Physical throw succeeded",
                "message": self.message}


class DfolsCorrection:
    """DFO-LS over the two offset components, one physical throw per evaluation.

    The solver thread only ever touches NumPy; the caller's thread keeps the
    simulator to itself and hands back a measurement per request.
    """

    freezes_plan_inputs = True
    allows_backtracking = False

    def __init__(self, initial_offset, budget, points=5, restarts=False):
        if points not in (3, 5):
            raise ValueError("DFO-LS supports three-point interpolation or five-point regression")
        if budget < points:
            raise ValueError(f"DFO-LS needs at least {points} attempts to build its initial model")
        self.initial = clip_offset(initial_offset)
        self.budget = int(budget)
        self.points = int(points)
        self.restarts = bool(restarts)
        self._state = Condition()
        self._request = None
        self._response = None
        self._done = False
        self._closed = False
        self._succeeded = False
        self._evaluations = 0
        self.message = "DFO-LS pending"
        self._worker = Thread(target=self._solve, name="throw-dfols", daemon=True)
        self._worker.start()

    # -- solver thread --------------------------------------------------------

    def _evaluate(self, offset):
        with self._state:
            if self._closed:
                raise CorrectionClosed
            self._request = clip_offset(offset)
            self._state.notify_all()
            while self._response is None and not self._closed:
                self._state.wait()
            if self._response is None:
                raise CorrectionClosed
            evaluation, self._response = self._response, None
            self._evaluations += 1
        if evaluation.success:
            raise PhysicalSuccess
        if evaluation.error is None:
            # DFO-LS cannot interpolate a missing residual, and substituting one
            # would attribute a fabricated value to a real offset.
            raise ValueError("A failed throw produced no finite opening error for correction")
        return np.asarray(evaluation.error, dtype=float)

    def _solve(self):
        try:
            import dfols
            bounds = (np.full(2, -OFFSET_BOUND), np.full(2, OFFSET_BOUND))
            result = dfols.solve(
                self._evaluate, self.initial, bounds=bounds, npt=self.points,
                rhobeg=TRUST_REGION_BEGIN, rhoend=TRUST_REGION_END, maxfun=self.budget,
                user_params={"init.random_initial_directions": False,
                             "restarts.use_restarts": self.restarts,
                             "restarts.use_soft_restarts": False,
                             "restarts.increase_npt": False,
                             "restarts.hard.use_old_rk": True},
                do_logging=False)
            self.message = str(result.msg)
        except PhysicalSuccess:
            self._succeeded = True
            self.message = "Physical throw succeeded"
        except CorrectionClosed:
            self.message = "Correction closed"
        except BaseException as error:  # noqa: BLE001 - surfaced to the owning thread
            self.message = f"{type(error).__name__}: {error}"
        finally:
            with self._state:
                self._done = True
                self._state.notify_all()

    # -- caller thread --------------------------------------------------------

    def next_offset(self):
        """Block until the solver asks for an offset, or it has finished."""
        with self._state:
            while self._request is None and not self._done:
                self._state.wait()
            if self._request is None:
                return None
            offset, self._request = self._request, None
            return offset

    def submit(self, evaluation, adopted_offset=None):
        with self._state:
            self._response = evaluation
            self._state.notify_all()

    def previous_offset(self):
        return None  # the solver owns the offset sequence; never backtrack under it

    def close(self):
        with self._state:
            self._closed = True
            self._response = None
            self._state.notify_all()
        self._worker.join(timeout=5.0)

    def outcome(self):
        return {"method": "dfols", "success": self._succeeded, "message": self.message,
                "evaluations": self._evaluations, "points": self.points,
                "restarts": self.restarts}


def make_correction(config, initial_offset, budget):
    if config.correction_method == "dfols":
        return DfolsCorrection(initial_offset, budget, points=config.correction_points,
                               restarts=config.correction_restarts)
    return ProportionalCorrection(initial_offset, budget)
