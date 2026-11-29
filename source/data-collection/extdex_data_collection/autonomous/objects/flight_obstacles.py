"""Continuous ballistic clearance over a wall perpendicular to world X."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class FlightWall:
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    clearance: float = .04
    launch_margin: float = .08
    minimum_upward_speed: float = .5

    def __post_init__(self):
        if (len(self.center) != 3 or len(self.size) != 3
                or not all(math.isfinite(v) for v in (*self.center, *self.size,
                    self.clearance, self.launch_margin, self.minimum_upward_speed))
                or min(self.size) <= 0 or min(self.clearance, self.launch_margin,
                                             self.minimum_upward_speed) < 0):
            raise ValueError("Wall dimensions must be positive; margins and upward speed must be nonnegative")

    def faces(self, radius, reference):
        pad = radius + self.clearance
        # new_full initializes on-device: new_tensor(Python list) performs a
        # host copy, which is forbidden inside the optimizer's CUDA graphs.
        return torch.stack((reference.new_full((), self.center[0]-self.size[0]/2-pad),
                            reference.new_full((), self.center[0]+self.size[0]/2+pad)))

    def crossing(self, position, velocity, radius, gravity):
        # A positive-speed constraint makes clamp inactive in every valid plan.
        times = (self.faces(radius, position)-position[0]) / velocity[0].clamp_min(.05)
        heights = position[2] + velocity[2]*times + .5*gravity[2]*times.square()
        return times, heights

    def constraints(self, position, velocity, flight_time, radius, gravity):
        """Scaled >=0 rows. Checking both slab faces covers the whole parabola.

        Horizontal gravity must be zero and vertical gravity negative. Height
        is concave in time, so its minimum in this interval is at an endpoint.
        Expanding the slab and top by the bounding radius covers cube rotation.
        """
        times, heights = self.crossing(position, velocity, radius, gravity)
        near = self.faces(radius, position)[0]
        top = self.center[2]+self.size[2]/2+radius+self.clearance
        return torch.cat((
            ((near-self.launch_margin-position[0])/.1).reshape(1),
            ((velocity[0]-.05)/2).reshape(1),
            ((velocity[2]-self.minimum_upward_speed)/2).reshape(1),
            (flight_time-times[-1]).reshape(1),
            (heights-top)/.1))

    def held_clearance(self, positions, radius):
        """Keep the held cube on the launch side throughout the arm motion."""
        return self.faces(radius, positions)[0] - self.launch_margin - positions[..., 0]


def task_flight_wall(context, robot_root):
    settings = getattr(context.env.cfg, "throw_wall", None)
    if settings is None:
        return None
    cfg = getattr(context.env.cfg.scene, settings["asset_name"])
    # These throwing tasks calibrate the arm in world-aligned root axes.
    root_quat = context.env.scene["robot"].data.root_quat_w[0]
    if float(root_quat[1:].abs().max()) > 1e-6:
        raise ValueError("Wall throwing currently requires a world-aligned robot root")
    center = (robot_root.new_tensor(cfg.init_state.pos)-robot_root).tolist()
    return FlightWall(tuple(center), tuple(cfg.spawn.size), settings["clearance"],
                      settings["launch_margin"], settings["minimum_upward_speed"])
