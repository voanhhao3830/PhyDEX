"""Physical target scoring in an oriented opening frame; no simulator imports."""
import torch


class TargetGoalMonitor:
    def __init__(self, goal, n, device):
        self.goal = goal
        self.center = torch.tensor(goal['center'], device=device)
        self.axes = torch.tensor(goal['axes'], device=device)  # rows: tangent U, V, outward normal
        self.previous = torch.zeros((n, 3), device=device)
        self.initialized = torch.zeros(n, dtype=torch.bool, device=device)
        for name in ('entered', 'passing', 'passed'):
            setattr(self, name, torch.zeros(n, dtype=torch.bool, device=device))
        self.crossed_score = torch.zeros(n, dtype=torch.long, device=device)
        opening = goal.get('opening')
        self.opening = None
        if opening is not None:
            self.opening = torch.tensor(opening['distances'], device=device)*opening['distance_unit']
            self.grid_origin = torch.tensor(opening['origin'], device=device)
            self.grid_spacing = torch.tensor(opening['spacing'], device=device)

    def fits_opening(self, local, extents, spec, *, resting=False, center_only=False):
        if self.opening is None:
            half = local.new_tensor(self.goal['half_size'])
            return (local[:, :2].abs()+(0 if center_only else extents[:, :2]) <= half+1e-6).all(-1)
        # Grid coordinates are asset-relative; local coordinates are aim-relative.
        asset_xy = local[:, :2]+local.new_tensor(self.goal.get('asset_center', [0.,0.,0.])[:2])
        if spec.shape != 'sphere' and not center_only:
            # Cover the complete projected AABB with 16x16 disks. Checking every
            # disk against the distance map is conservative even for concave rims.
            axis = (torch.arange(16, device=local.device, dtype=local.dtype)+.5)/8-1
            grid = torch.stack(torch.meshgrid(axis, axis, indexing='ij'), -1).reshape(-1, 2)
            asset_xy = asset_xy[:, None, :]+grid[None]*extents[:, None, :2]
        indices = ((asset_xy-self.grid_origin)/self.grid_spacing).round().long()
        height, width = self.opening.shape
        valid = ((indices >= 0) & (indices < indices.new_tensor([width,height]))).all(-1)
        clamped = torch.minimum(torch.maximum(indices, torch.zeros_like(indices)), indices.new_tensor([width-1,height-1]))
        node = self.grid_origin+clamped*self.grid_spacing
        clearance = self.opening[clamped[..., 1], clamped[..., 0]]-(asset_xy-node).norm(dim=-1)
        radius = (torch.zeros_like(extents[:, 0]) if center_only else extents[:, 0]) if (spec.shape == 'sphere' or center_only) else (extents[:, :2]/16).norm(dim=-1)[:, None]
        # A settled payload may contact an actual wall. Account for one grid
        # cell's spatial uncertainty there; entry remains strictly conservative.
        # This tolerance is tied to measured resolution, never throw error.
        tolerance = self.grid_spacing.norm() if resting else 0.
        fits = valid & (clearance+tolerance >= radius)
        return fits if spec.shape == 'sphere' or center_only else fits.all(-1)

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        for name in ('previous', 'initialized', 'entered', 'passing', 'passed', 'crossed_score'):
            getattr(self, name)[ids] = 0

    def center_overlap(self, local, extents, spec, velocity, detached):
        """Shared rigid/compound landing rule; extents are in the opening frame."""
        center_fits = self.fits_opening(local, extents, spec, resting=True, center_only=True)
        overlaps = ((local[:, 2] >= -self.goal['depth']-.002)
                    & (local[:, 2]-extents[:, 2] <= .002))
        settled = (velocity[:, :3].norm(dim=-1) < .1) & (velocity[:, 3:].norm(dim=-1) < 1.)
        self.entered |= detached & center_fits & overlaps
        return detached & center_fits & overlaps & settled

    def update(self, position, rotation, spec, velocity, detached):
        local = (position-self.center) @ self.axes.T
        previous = self.previous
        delta = local-previous
        if self.goal['kind'] == 'hole':
            radius = spec.radius
            pad = self.goal['thickness']/2 + radius
            margin = self.goal.get('margin', .001)
            inward = delta[:, 2] < -1e-9
            begin = (self.initialized & detached & inward & (previous[:, 2] >= pad)
                     & (local[:, 2] < pad))
            self.passing |= begin
            # Evaluate the segment clipped to the full-body crossing slab. This
            # catches a fast object traversing both faces in one physics step.
            denominator = delta[:, 2].clamp(max=-1e-9)
            a = ((pad-previous[:, 2])/denominator).clamp(0, 1)
            b = ((-pad-previous[:, 2])/denominator).clamp(0, 1)
            start = previous + a[:, None]*delta
            end = previous + b[:, None]*delta
            clear = (torch.maximum(start[:, :2].norm(dim=-1), end[:, :2].norm(dim=-1))
                     + radius + margin <= self.goal['radius'])
            self.passing &= clear & detached & inward
            complete = self.passing & (local[:, 2] <= -pad)
            self.passed |= complete
            self.crossed_score = torch.where(complete, self.goal['score'], self.crossed_score)
            self.passing &= ~complete
            inside = torch.zeros_like(self.passed)
        else:
            extents = spec.half_extents(self.axes[None] @ rotation)
            crossing = self.initialized & detached & (previous[:, 2] > 0) & (local[:, 2] <= 0)
            fraction = (-previous[:, 2]/delta[:, 2].clamp(max=-1e-9)).clamp(0, 1)
            at = previous + fraction[:, None]*delta
            fits = self.fits_opening(at, extents, spec)
            self.entered |= crossing & fits
            self.entered &= local[:, 2] <= extents[:, 2]  # reset after escaping above the rim
            depth = self.goal['depth']
            # Tall payloads may protrude above the rim; their entire horizontal
            # footprint must fit, their base must be above the cavity floor, and
            # the body centre must be below the rim. A quiet dwell rejects flybys.
            inside = (self.entered & self.fits_opening(local, extents, spec, resting=True)
                      & (local[:, 2] <= 0) & (local[:, 2]-extents[:, 2] >= -depth-.002)
                      & (velocity[:, :3].norm(dim=-1) < .1) & (velocity[:, 3:].norm(dim=-1) < 1.))
        if self.goal['kind'] == 'container' and self.goal.get('success_mode') == 'center_overlap':
            # Permit protrusion and rim-supported oversized objects. The center
            # must project into the actual opening and the body reach the cavity.
            inside = self.center_overlap(local, extents, spec, velocity, detached)
        self.previous.copy_(local)
        self.initialized[:] = True
        return inside, self.passed
