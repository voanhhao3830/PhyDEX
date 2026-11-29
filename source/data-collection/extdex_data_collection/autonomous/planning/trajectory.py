"""Physics residuals used for correction, never for task success scoring."""
import numpy as np


# Fractions of a proposed aim correction to retry when the throw solve fails, ending at
# the previous offset. Matches the reference oracle's planning backtrack.
OFFSET_BACKTRACK = (1.0, 0.5, 0.25, 0.0)


def backtracked_offsets(target_offset, previous_offset):
    """Aim corrections to try, from the full proposal down to the last one that planned.

    A correction large enough to break the throw solve is worth retrying smaller
    rather than losing the attempt. With no previous offset there is nothing to
    back off toward, so the proposal is the only candidate.
    """
    proposed = np.asarray(target_offset, dtype=float)
    if previous_offset is None:
        return [proposed]
    previous = np.asarray(previous_offset, dtype=float)
    return [proposed if fraction == 1.0 else previous + fraction*(proposed-previous)
            for fraction in OFFSET_BACKTRACK]


def opening_error(root_state, target, gravity=9.81, *, target_motion=None):
    """Ballistic miss against the opening at crossing; motion is stamped at release."""
    state, target = np.asarray(root_state), np.asarray(target)
    if not np.isfinite(state).all() or not np.isfinite(target).all() or gravity <= 0:
        return None
    p, v = state[:3], state[7:10]
    discriminant = v[2]**2 + 2*gravity*(p[2]-target[2])
    if discriminant < 0:
        return None
    t = (v[2]+np.sqrt(discriminant))/gravity
    if t <= 0:
        return None
    displacement = (0.0 if target_motion is None else
                    target_motion.displacement(t).detach().cpu().numpy()[:2])
    return p[:2] + t*v[:2] - target[:2] - displacement
