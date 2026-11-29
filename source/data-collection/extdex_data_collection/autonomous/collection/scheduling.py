"""Condition sampling and attempt scheduling. Pure NumPy, no simulator imports."""
import numpy as np

from .release_timing import calibrate_release


def collection_finished(config, conditions, successes):
    """Stop at the requested success quota, or at the legacy condition budget."""
    if config.success_target is not None:
        return successes >= config.success_target
    return conditions >= config.num_episodes


def sample_condition(config, index, default_position):
    """One condition's mass and resting pose.

    With ``randomize_conditions`` off the collector imposes neither: the scene's
    own configuration and its domain randomization decide, and the caller refreshes
    these values from the simulator once the episode has been reset.
    """
    if not config.randomize_conditions:
        return {"mass": None, "position": list(default_position)}
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, index]))
    mass = float(rng.uniform(*config.mass_range))
    position = np.array(default_position, dtype=float).copy()
    position[:2] += rng.uniform(-config.position_jitter, config.position_jitter, 2)
    return {"mass": mass, "position": position.tolist()}


class ConditionQueue:
    """Per-condition attempt budget and the aim correction carried between attempts."""

    def __init__(self, config, default_position):
        self.config = config
        self.pending = []
        for index in range(config.num_episodes):
            self.pending.append({
                "condition_id": index,
                "condition": sample_condition(config, index, default_position),
                "attempt_id": 0, "offset": np.zeros(2), "previous_offset": None,
                "release_delay": config.release_delay})
        self.succeeded = set()

    def take(self, condition_id=None):
        if condition_id is None:
            return self.pending.pop(0) if self.pending else None
        for index, item in enumerate(self.pending):
            if item["condition_id"] == condition_id:
                return self.pending.pop(index)
        return None

    def retire(self, item, result):
        """Record an outcome and requeue the condition if it has attempts left."""
        delay, calibrated, changed, reason = calibrate_release(
            self.config, item['release_delay'], item.get('timing_calibrated', False),
            result.get('measured_release_delay'), reselect=result.get('reselect_grasp', False),
            success=result['success'])
        result.update(next_release_delay=delay, release_timing_update=reason)
        if result["success"]:
            self.succeeded.add(item["condition_id"])
            return
        if result.get("grasp_pool_exhausted", False):
            return
        attempt = item["attempt_id"] + 1
        if attempt >= self.config.max_attempts:
            return
        offset = np.asarray(result["target_offset"], dtype=float)
        previous = item["previous_offset"]
        residual = result["opening_error_xy"]
        if result.get("reselect_grasp", False):
            offset = np.zeros(2)
            previous = None
        elif changed:
            previous = None  # Re-plan the adopted aim with the newly calibrated delay.
        elif residual is not None:
            previous = offset.copy()
            offset = np.clip(offset - 0.5*np.asarray(residual, dtype=float), -0.35, 0.35)
        self.pending.append({**item, "attempt_id": attempt, "offset": offset,
                             "previous_offset": previous, "release_delay": delay,
                             "timing_calibrated": calibrated})
