"""Predict passage through the exposed gap beside a solid sliding wall."""
from dataclasses import dataclass, replace

import torch

from extdex_data_collection.autonomous.objects.target_motion import TargetMotion


@dataclass(frozen=True)
class MovingAperture:
    center: torch.Tensor
    half_size: torch.Tensor  # solid wall XY half dimensions; there is no cutout
    box_center: torch.Tensor
    box_half_size: torch.Tensor
    panel_offsets: torch.Tensor
    panel_half_sizes: torch.Tensor
    fractions: torch.Tensor
    motion: TargetMotion
    thickness: float
    margin: float = .004

    def to(self, reference):
        names = ("center", "half_size", "box_center", "box_half_size", "panel_offsets",
                 "panel_half_sizes", "fractions")
        return replace(self, **{name: getattr(self, name).to(reference) for name in names},
                       motion=self.motion.to(reference))

    def crossing(self, position, velocity, radius, gravity):
        pad = self.thickness/2 + radius + self.margin
        levels = torch.stack((self.center[2]+pad, self.center[2]-pad))
        g = -gravity[2]
        discriminant = velocity[2].square()+2*g*(position[2]-levels)
        times = (velocity[2]+discriminant.clamp_min(1e-8).sqrt())/g
        sample_times = times[0] + (times[1]-times[0])*self.fractions
        positions = (position + sample_times[:, None]*velocity
                     + .5*gravity*sample_times[:, None].square())
        return times, sample_times, positions

    def constraints(self, position, velocity, duration, flight_time, radius, gravity, box_motion):
        times, samples, points = self.crossing(position, velocity, radius, gravity)
        arrival = duration + samples
        wall = self.center + self.motion.displacement(arrival)
        box = self.box_center if box_motion is None else self.box_center + box_motion.displacement(arrival)
        # Relative XY acceleration is bounded by |A|*omega^2. Linear interpolation
        # differs from the continuous curve by at most a*dt^2/8 on each interval.
        # Inflating every sample by this bound proves clearance between samples.
        interval = (times[1]-times[0])/(self.fractions.numel()-1)
        wall_bound = self.motion.amplitude[:2].abs()*self.motion.angular_frequency.square()*interval.square()/8
        box_bound = (0. if box_motion is None else box_motion.amplitude[:2].abs()
                     *box_motion.angular_frequency.square()*interval.square()/8)
        # Choose the exposed strip on the robot-facing (-X) side. Requiring
        # both this wall-edge clearance and box containment describes the gap
        # created by their relative motion, including when it closes completely.
        wall_gap = wall[:, 0]-self.half_size[0]-radius-self.margin-wall_bound[0]-points[:, 0]
        box_gap = self.box_half_size - radius - self.margin - box_bound - (points[:, :2]-box[..., :2]).abs()
        top = self.center[2]+self.thickness/2+radius+self.margin
        rows = torch.cat((((position[2]-top-.02)/.1).reshape(1),
                          times[:1], (flight_time-times[-1]).reshape(1),
                          (wall_gap/.05).flatten(), (box_gap/.1).flatten()))
        return rows

    def held_clearance(self, positions, elapsed, radius):
        centers = self.center + self.motion.displacement(elapsed)
        delta = ((positions[:, None, :]-centers[:, None, :]-self.panel_offsets).abs()
                 -self.panel_half_sizes)
        point_distance = delta.clamp_min(0).norm(dim=-1) + delta.amax(-1).clamp_max(0)
        return (point_distance-radius-self.margin).amin(-1)


def task_aperture(context, robot_root, reference):
    cfg = getattr(context.env.cfg, "aperture", None)
    if cfg is None:
        return None
    if float(context.env.scene["robot"].data.root_quat_w[0, 1:].abs().max()) > 1e-6:
        raise ValueError("Aperture throwing requires world-aligned robot-root axes")
    center, size = context.aperture_volume()
    box, box_size = context.destination_volume()
    panels = [getattr(context.env.cfg.scene, name) for name in cfg["body_names"]]
    nominal = reference.new_tensor(cfg["center"])
    return MovingAperture((center-robot_root).to(reference), size[:2].to(reference)/2,
        (box-robot_root).to(reference), box_size[:2].to(reference)/2,
        reference.new_tensor([p.init_state.pos for p in panels])-nominal,
        reference.new_tensor([p.spawn.size for p in panels])/2,
        torch.linspace(0, 1, 7, device=reference.device, dtype=reference.dtype),
        TargetMotion.from_prediction(context.aperture_prediction(), reference),
        cfg["thickness"], cfg["margin"])
