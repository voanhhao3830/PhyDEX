"""Conservative, one-time release calibration for each retained grasp.

This compensates measured detachment latency, not a Coulomb contact model.
Timing changes invalidate the old aim residual: retry the adopted aim first,
then freeze timing while proportional aim correction uses fresh measurements.
"""
import math


def calibrate_release(config, delay, calibrated, measured, *, reselect=False, success=False):
    """Return (next delay, calibrated, timing changed, diagnostic reason)."""
    if not getattr(config, 'adaptive_release_timing', False):
        return delay, calibrated, False, 'disabled'
    if reselect:
        return config.release_delay, False, False, 'new_grasp'
    if success:
        return delay, calibrated, False, 'success'
    if calibrated:
        return delay, True, False, 'frozen_after_calibration'
    if measured is None or not math.isfinite(measured) or not 0 < measured <= .3:
        return delay, False, False, 'no_usable_measurement'
    # Ignore <=10 ms discrepancies; smooth by 1/2 and move at most 50 ms.
    # The planner receives this delay and re-solves its 10 Hz opening clock.
    if abs(measured - delay) <= .01:
        return delay, True, False, 'within_deadband'
    update = max(-.05, min(.05, .5 * (measured - delay)))
    next_delay = max(.005, min(.2, delay + update))
    changed = not math.isclose(next_delay, delay, abs_tol=1e-12)
    return next_delay, True, changed, 'calibrated' if changed else 'at_bound'
