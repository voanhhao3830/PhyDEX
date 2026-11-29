"""GPU-batched wrist IK; every resulting pickup path still needs collision validation."""
import torch


def solve_batch(model, starts, positions, rotations, limits, iterations=80):
    q = starts.to(model.reference_joint_positions).clone()
    positions, rotations, limits = (v.to(q) for v in (positions, rotations, limits))
    low, high = limits[:, 0]+.01, limits[:, 1]-.01
    q = q.clamp(low, high)
    eye = torch.eye(6, device=q.device, dtype=q.dtype)
    for _ in range(iterations):
        p, r = model.forward(q)
        angular = .5*torch.linalg.cross(r, rotations, dim=-2).sum(-1)
        error = torch.cat((positions-p, angular), -1)
        jac = model.jacobian(q, q.new_zeros(3))
        delta = (jac.transpose(-1, -2) @ torch.linalg.solve(
            jac @ jac.transpose(-1, -2)+.02**2*eye, error[..., None])).squeeze(-1)
        q = (q+delta.clamp(-.2, .2)).clamp(low, high)
    p, r = model.forward(q)
    angle = torch.acos(((r.transpose(-1, -2) @ rotations).diagonal(dim1=-2, dim2=-1).sum(-1)-1).div(2).clamp(-1, 1))
    valid = torch.isfinite(q).all(-1) & ((p-positions).norm(dim=-1)<.003) & (angle<.03)
    return q.detach(), valid


def checked_joint_path(planner, start, goal, dt, max_speed=.8):
    """Rest-to-rest quintic with bounded peak speed and dense collision checks."""
    from .throw_optimizer import quintic_segment
    start, goal = start.to(goal), goal.detach()
    seconds = max(.8, 1.875*float((goal-start).abs().max())/max_speed)
    steps = max(1, round(seconds/dt))
    phase = torch.linspace(0, 1, steps+1, device=goal.device, dtype=goal.dtype)
    path, _, _ = quintic_segment(start, torch.zeros_like(start), goal,
                                torch.zeros_like(goal), start.new_tensor(seconds), phase)
    planner.validate(path)
    return path[1:].clone()
