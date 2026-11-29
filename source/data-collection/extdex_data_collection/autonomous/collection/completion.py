"""End landing evaluation after sustained rest, without changing task scoring."""
from dataclasses import dataclass
import math


@dataclass
class LandingRest:
    step_dt: float
    containment_s: float = 0.5
    quiet_steps: int = 0

    def update(self, phase, released, linear_speed, angular_speed, joint_speed):
        # Wait until follow-through has finished. A brief pause at the apex or
        # between bounces must not count as a completed landing. Allow the task
        # more than its full containment dwell before declaring an unsuccessful rest.
        quiet = (phase == 7 and released and linear_speed < 0.01
                 and angular_speed < 0.1 and joint_speed < 0.05)
        self.quiet_steps = self.quiet_steps + 1 if quiet else 0
        dwell = max(1.0, self.containment_s + self.step_dt)
        return self.quiet_steps >= math.ceil(dwell / self.step_dt - 1e-9)


def recorded_end_step(episode, step_dt, containment_s=0.5):
    """Exclusive terminal action index for existing recordings, or None.

    A recorded success always takes precedence over inferred rest. Older files
    lacking the necessary state streams retain their full duration.
    """
    import numpy as np
    if "autonomous/success" in episode:
        success = np.flatnonzero(episode["autonomous/success"][:])
        if len(success):
            return int(success[0]) + 1
    fields = ("autonomous/phase", "autonomous/released",
              "states/rigid_object/manipulated_object/root_velocity",
              "states/articulation/robot/joint_velocity")
    if not all(field in episode for field in fields):
        return None
    phases, released, velocity, joints = [episode[field][:] for field in fields]
    if len({len(value) for value in (phases, released, velocity, joints)}) != 1:
        raise ValueError("Landing state streams must have matching lengths")
    linear = np.linalg.norm(velocity[:, :3], axis=-1)
    angular = np.linalg.norm(velocity[:, 3:], axis=-1)
    joint = np.max(np.abs(joints), axis=-1)
    rest = LandingRest(step_dt, containment_s)
    for step in range(len(phases)):
        if rest.update(int(phases[step]), bool(released[step]),
                       linear[step], angular[step], joint[step]):
            return step + 1
    return None
