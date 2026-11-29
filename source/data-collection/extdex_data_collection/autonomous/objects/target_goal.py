"""Target-frame aiming, flight clearance and measured release residuals."""
from dataclasses import dataclass, replace
import numpy as np
import torch


@dataclass(frozen=True)
class HoleFlight:
    center: torch.Tensor
    axes: torch.Tensor
    radius: float
    thickness: float
    payload_radius: float
    margin: float = .001

    def to(self, reference):
        return replace(self, center=self.center.to(reference), axes=self.axes.to(reference))

    def constraints(self, position, velocity, flight_time, gravity):
        p = self.axes @ (position-self.center)
        v = self.axes @ velocity
        g = self.axes @ gravity
        # Upright board: its normal is horizontal. Validated before CUDA capture.
        pad = self.thickness/2+self.payload_radius+self.margin
        speed = v[2].clamp(max=-1e-5)
        front = (pad-p[2])/speed
        back = (-pad-p[2])/speed
        fractions = torch.linspace(0, 1, 9, device=p.device, dtype=p.dtype)
        times = front+(back-front)*fractions
        points = p+times[:, None]*v+.5*times[:, None].square()*g
        # Conservative interpolation error between adjacent ballistic samples.
        curve_pad = g[:2].norm()*((back-front)/8).square()/8
        clearance = self.radius-self.payload_radius-self.margin-curve_pad-points[:, :2].norm(dim=-1)
        return torch.cat(((p[2]-pad-.02).reshape(1)/.1,
                          (-v[2]-.2).reshape(1), front.reshape(1),
                          (flight_time-front).reshape(1), (back-flight_time).reshape(1), clearance/.05))


def target_point(context, root, offset, env_id=0):
    goal = context.env.cfg.target_goal
    center = root.new_tensor(goal['center'])
    if hasattr(context, 'destination_shift'):  # a moving target is aimed at where it is now
        center = center+context.destination_shift()[env_id].to(root)
    axes = root.new_tensor(goal['axes'])
    if goal['kind'] == 'container':
        center = center+axes[2]*context.spec.radius
    return center-root + root.new_tensor(np.asarray(offset, dtype=float)) @ axes[:2]


def task_hole(context, root, reference):
    goal = getattr(context.env.cfg, 'target_goal', None)
    if goal is None or goal['kind'] != 'hole':
        return None
    axes = reference.new_tensor(goal['axes'])
    if abs(float(axes[2, 2])) > 1e-6:
        raise ValueError('Scored-hole flight currently requires an upright board')
    if context.spec.radius + .001 >= goal['radius']:
        raise ValueError('Payload bounding sphere does not fit the selected hole')
    return HoleFlight(reference.new_tensor(goal['center'])-root.to(reference), axes,
                      goal['radius'], goal['thickness'], context.spec.radius)


def target_error(state, target, axes, gravity=9.81):
    """Ballistic tangent-plane miss; the physical opening never moves with correction."""
    state, target, axes = np.asarray(state), np.asarray(target), np.asarray(axes)
    if not np.isfinite(state).all() or not np.isfinite(target).all():
        return None
    p, v, g = state[:3]-target, state[7:10], np.array([0., 0., -gravity])
    a, b, c = .5*float(axes[2] @ g), float(axes[2] @ v), float(axes[2] @ p)
    if abs(a) < 1e-10:
        roots = [] if abs(b) < 1e-10 else [-c/b]
    else:
        roots = np.roots([a, b, c])
    for t in sorted(float(x.real) for x in roots if abs(complex(x).imag) < 1e-8 and x.real > 0):
        if axes[2] @ (v+t*g) < 0:
            return axes[:2] @ (p+t*v+.5*t*t*g)
    return None
