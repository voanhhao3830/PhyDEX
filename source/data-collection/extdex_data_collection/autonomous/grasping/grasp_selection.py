"""Consume success-ranked candidates, or use the original seeded retry order."""
import numpy as np


def motion_candidates(indices, source):
    """Try direct paths across the candidate pool before obstacle avoidance.

    Consume the original iterator lazily so a successful grasp leaves untried
    candidates available for later physical retries.
    """
    rejected = []
    for index in indices:
        yield index, source != "hybrid"
        rejected.append(index)
    if source == "hybrid":
        for index in rejected:
            yield index, True


def discard_pickup(cache):
    """Keep the initial scene and candidate pool, but stop replaying this grasp."""
    for key in ("pickup_prefix", "grasp_metadata", "warm_start"):
        cache.pop(key, None)


def grasp_pool_exhausted(cache):
    """No untried grasp remains and no validated pickup is available to replay."""
    if "pickup_prefix" in cache:
        return False
    # Empty detections fail before candidate iteration initializes grasp_remaining.
    # Retrying that same cached observation cannot produce a new grasp.
    if "grasps" in cache and not cache["grasps"][0]:
        return True
    return cache.get("grasp_remaining") == []


def grasp_candidate_indices(cache, count, seed):
    """Consume an optional ranked permutation, otherwise use seeded exploration.

    Keep this state outside simulator checkpoints so restoring a failed pickup
    continues with the next candidate. Only a fresh observation/condition may
    initialize another pool; an exhausted pool must never refill itself.
    """
    if count < 1:
        return
    rng = cache.setdefault("grasp_rng", np.random.default_rng(seed))
    remaining = cache.get("grasp_remaining")
    if remaining is None:
        order = cache.get("grasp_order")
        if order is not None:
            if sorted(order) != list(range(count)):
                raise ValueError("Grasp ranking must contain every candidate exactly once")
            remaining = list(reversed(order))
        else:
            remaining = rng.permutation(count).tolist()
            if not cache.get("grasp_started", False):
                remaining.remove(0)
                remaining.append(0)  # Detectors return grasps in descending score order.
                cache["grasp_started"] = True
        cache["grasp_remaining"] = remaining
    for _ in range(len(remaining)):
        yield remaining.pop()
