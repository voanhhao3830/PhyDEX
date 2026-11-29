"""Slow pickup paths without changing their joint-space geometry or endpoints."""
import math
import torch


def slow_pickup_path(positions, speed_scale):
    if not 0 < speed_scale <= 1:
        raise ValueError('Pickup speed scale must be in (0, 1]')
    if speed_scale == 1 or len(positions) < 2:
        return positions
    count = math.ceil((len(positions)-1)/speed_scale)+1
    indices = torch.linspace(0, len(positions)-1, count, device=positions.device, dtype=positions.dtype)
    low = indices.floor().long()
    high = (low+1).clamp(max=len(positions)-1)
    return torch.lerp(positions[low], positions[high], (indices-low).unsqueeze(-1))
