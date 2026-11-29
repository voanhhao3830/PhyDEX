"""Task-owned geometry and ordered throw criteria; no simulator imports."""
from dataclasses import dataclass
import math
import torch


def grasp_contact_columns(paths, mode="inner_fingers"):
    """Resolve explicit left/right grasp surfaces; arm/table contact never qualifies."""
    if mode == "inner_fingers":
        return ([0], [1])
    if mode != "fingers_or_inner_knuckles":
        raise ValueError(f"Unknown grasp contact mode: {mode}")
    names = [p.rsplit('/', 1)[-1] for p in paths]
    groups = []
    for side in ('left', 'right'):
        allowed = {f'{side}_inner_finger', f'{side}_inner_knuckle'}
        indices = [i for i, name in enumerate(names) if name in allowed]
        if not indices:
            raise ValueError(f"Missing {side} grasp contact filters")
        groups.append(indices)
    return tuple(groups)


def grasp_side_contacts(loaded, columns):
    """Both groups must subsequently pass the existing sustained-lift predicate."""
    return torch.stack([loaded[..., ids].any(dim=-1) for ids in columns], dim=-1)


@dataclass(frozen=True)
class ObjectSpec:
    shape: str = "sphere"
    size: tuple[float, float, float] = (0.04, 0.04, 0.04)
    mass: float = 0.03

    def __post_init__(self):
        if self.shape not in ("sphere", "cuboid", "cylinder"):
            raise ValueError("Supported initial object shapes: sphere, cuboid, cylinder")
        if len(self.size) != 3 or any(not math.isfinite(x) or x <= 0 for x in self.size):
            raise ValueError("Object dimensions must be three positive finite lengths")
        if not math.isfinite(self.mass) or self.mass <= 0:
            raise ValueError("Object mass must be finite and positive")
        if self.shape == "sphere" and len(set(self.size)) != 1:
            raise ValueError("A sphere requires equal diameters")

        if self.shape == "cylinder" and self.size[0] != self.size[1]:
            raise ValueError("A cylinder requires equal X/Y diameters")

    @property
    def radius(self):
        if self.shape == "cylinder":
            return math.hypot(self.size[0], self.size[2]) / 2
        return self.size[0] / 2 if self.shape == "sphere" else math.sqrt(sum(x*x for x in self.size)) / 2

    def half_extents(self, rotation: torch.Tensor):
        half = rotation.new_tensor(self.size) / 2
        if self.shape == "cylinder":
            return rotation[..., :, :2].norm(dim=-1) * half[0] + rotation[..., :, 2].abs() * half[2]
        return half.expand(*rotation.shape[:-2], 3) if self.shape == "sphere" else (rotation.abs() @ half)


@dataclass(frozen=True)
class ThrowCriteria:
    table_height: float = 0.0
    lift_clearance: float = 0.02
    grasp_s: float = 0.1
    release_s: float = 0.0125
    containment_s: float = 0.5
    timeout_s: float = 30.0
    # Out-of-bounds is measured around the robot root and below the work surface,
    # not around the environment origin: a scene-provided workcell can sit metres
    # away from that origin, where an origin-relative radius triggers immediately.
    bounds_radius: float = 3.0
    bounds_drop: float = 1.05


class ThrowProgress:
    """Success requires lifted bilateral contact, detachment, then a landing dwell."""
    def __init__(self, n, device, dt, criteria=ThrowCriteria()):
        if dt <= 0:
            raise ValueError("Physics dt must be positive")
        self.criteria, self.dt = criteria, dt
        self.grasp_steps = math.ceil(criteria.grasp_s / dt - 1e-9)
        self.release_steps = math.ceil(criteria.release_s / dt - 1e-9)
        self.containment_steps = math.ceil(criteria.containment_s / dt - 1e-9)
        for name in ("grasp_count", "release_count", "containment_count", "elapsed"):
            setattr(self, name, torch.zeros(n, dtype=torch.long, device=device))
        for name in ("lifted", "detached", "released", "success", "failed", "inside"):
            setattr(self, name, torch.zeros(n, dtype=torch.bool, device=device))

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):
                value[ids] = 0

    def update(self, position, half_extents, box_center, box_half_size,
               finger_contact, robot_contact, forbidden_contact, out_of_bounds,
               *, containment_center_only=False, goal_inside=None, goal_event=None):
        c = self.criteria
        active = ~self.success & ~self.failed
        self.elapsed += active.long()
        grasp = (finger_contact.all(-1) & ~forbidden_contact & ~self.detached & active
                 & (position[:, 2] - half_extents[:, 2] >= c.table_height + c.lift_clearance))
        self.grasp_count = torch.where(grasp, self.grasp_count + 1, 0)
        self.lifted |= self.grasp_count >= self.grasp_steps
        self.lifted &= ~(~self.detached & robot_contact & forbidden_contact)
        separated = self.lifted & ~robot_contact & active
        self.detached |= separated
        self.release_count = torch.where(separated, self.release_count + 1, 0)
        self.released |= self.release_count >= self.release_steps
        self.failed |= active & (out_of_bounds | (self.detached & forbidden_contact)
                                | (self.elapsed * self.dt >= c.timeout_s))
        delta = position - box_center
        # Use the body origin (geometric centre for this bottle), not the
        # randomized centre of mass. Lift verification still uses full extents.
        low, high = (delta, delta) if containment_center_only else (delta - half_extents, delta + half_extents)
        tolerance = position.new_tensor([1e-6, 1e-6, 1e-6 if containment_center_only else 0.001])
        self.inside = ((low >= -box_half_size - tolerance).all(-1)
                       & (high <= box_half_size + 1e-6).all(-1))
        if goal_inside is not None:
            self.inside = goal_inside
        contained = self.released & self.inside & ~robot_contact & ~self.failed & active
        self.containment_count = torch.where(contained, self.containment_count + 1, 0)
        self.success |= self.containment_count >= self.containment_steps
        if goal_event is not None:
            self.success |= self.released & goal_event & ~robot_contact & ~self.failed & active
