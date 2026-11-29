"""Differentiable clearance for the same conservative geometry used by cuRobo."""
from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def joint_frames(axes):
    """Root-frame orientations used by the calibrated URDF's six joints."""
    frames = []
    for axis in np.asarray(axes):
        helper = np.eye(3)[np.argmin(np.abs(axis))]
        x = np.cross(helper, axis)
        x /= np.linalg.norm(x)
        frames.append(np.column_stack((x, np.cross(axis, x), axis)))
    return np.asarray(frames)


def sphere_box_clearance(centers, radii, box_centers, box_rotations, box_half_sizes):
    """Signed surface distance, shaped (..., spheres, boxes); positive is free."""
    local = torch.einsum("...nbi,bij->...nbj", centers[..., :, None, :] - box_centers, box_rotations)
    delta = local.abs() - box_half_sizes
    point_distance = torch.linalg.vector_norm(delta.clamp_min(0), dim=-1) + delta.amax(-1).clamp_max(0)
    return point_distance - radii[:, None]


def collision_pairs(links, ignores):
    """Match cuRobo's same-link and configured adjacent-link exclusions."""
    first, second = np.triu_indices(len(links), 1)
    keep = [links[i] != links[j] and links[j] not in ignores.get(links[i], ())
            and links[i] not in ignores.get(links[j], ()) for i, j in zip(first, second)]
    return np.stack((first[keep], second[keep]))


@dataclass(frozen=True)
class CollisionGeometry:
    model: object
    centers: torch.Tensor
    radii: torch.Tensor
    depths: torch.Tensor
    links: tuple[str, ...]
    ignores: dict
    pairs: torch.Tensor
    box_centers: torch.Tensor
    box_rotations: torch.Tensor
    box_half_sizes: torch.Tensor
    pair_chunk: int = 1024

    @classmethod
    def from_config(cls, model, config, world):
        """Convert exported link-local spheres back to the model's reference frame."""
        kin = config["kinematics"]
        frames = joint_frames(model.joint_axes.cpu().numpy())
        anchors = model.joint_origins.cpu().numpy()
        centers, radii, depths, links = [], [], [], []
        for link, spheres in kin["collision_spheres"].items():
            for sphere in spheres:
                if sphere["radius"] <= 0:
                    continue  # unoccupied payload slot
                depth = int(link.removeprefix("link"))
                centers.append(frames[depth-1] @ sphere["center"] + anchors[depth-1])
                radii.append(sphere["radius"])
                depths.append(depth)
                links.append(link)
        q = model.reference_joint_positions
        boxes = list(world["cuboid"].values())
        rotations = [Rotation.from_quat(np.asarray(box["pose"])[[4, 5, 6, 3]]).as_matrix() for box in boxes]
        ignores = kin["self_collision_ignore"]
        return cls(model, q.new_tensor(np.asarray(centers)), q.new_tensor(radii),
            torch.tensor(depths, device=q.device), tuple(links), ignores,
            torch.as_tensor(collision_pairs(links, ignores), device=q.device),
            q.new_tensor([box["pose"][:3] for box in boxes]).reshape(-1, 3),
            q.new_tensor(np.asarray(rotations)).reshape(-1, 3, 3),
            q.new_tensor([box["dims"] for box in boxes]).reshape(-1, 3)/2)

    def __post_init__(self):
        if self.pair_chunk < 1:
            raise ValueError("Collision pair chunks must hold at least one sphere pair")

    def with_payload(self, center_in_wrist, radius):
        q = self.model.reference_joint_positions
        center = self.model.wrist_position + self.model.wrist_rotation @ q.new_tensor(center_in_wrist)
        links = (*self.links, "payload")
        return replace(self, centers=torch.cat((self.centers, center[None])),
            radii=torch.cat((self.radii, q.new_tensor([radius]))),
            depths=torch.cat((self.depths, self.depths.new_tensor([6]))), links=links,
            pairs=torch.as_tensor(collision_pairs(links, self.ignores), device=q.device))

    def positions(self, q):
        chain = self.model._chain(q)
        rotations = chain.rotations[..., self.depths, :, :]
        return (rotations @ self.centers[..., None]).squeeze(-1) + chain.translations[..., self.depths, :]

    def worst_self_pair(self, q):
        """Return (link_a, link_b, clearance_m) for the closest self-collision pair.

        Diagnostic only. A rejection a millimetre or two inside the conservative
        bounding-sphere cover means something different from a deep overlap, and
        the plain feasibility flag cannot tell them apart.
        """
        if q.ndim != 1:
            raise ValueError("worst_self_pair inspects one configuration at a time")
        centers = self.positions(q)
        best = None
        for begin in range(0, self.pairs.shape[1], self.pair_chunk):
            i, j = self.pairs[:, begin:begin+self.pair_chunk]
            distances = (torch.linalg.vector_norm(centers[i] - centers[j], dim=-1)
                         - self.radii[i] - self.radii[j])
            index = int(distances.argmin())
            value = float(distances[index])
            if best is None or value < best[2]:
                best = (self.links[int(i[index])], self.links[int(j[index])], value)
        return best

    def clearance(self, q, beta=None):
        """Minimum world and self clearance at each configuration, in metres.

        ``beta`` replaces the exact minimum with a softmin of the same values, in
        inverse metres. An exact minimum is not differentiable where the closest
        pair changes, which is constantly true for a moving arm, and an SQP line
        search cannot cope with a constraint whose gradient jumps between trial
        points. The softmin is smooth and never exceeds the true minimum, so a
        plan satisfying it also satisfies the exact clearance; its conservatism is
        at most log(pairs near the minimum)/beta. Leave ``beta`` unset for
        verification, which must use the exact value.
        """
        centers = self.positions(q)
        free = q.new_ones(q.shape[:-1])
        if len(self.box_centers):
            boxes = sphere_box_clearance(centers, self.radii, self.box_centers,
                                         self.box_rotations, self.box_half_sizes).flatten(-2)
            world = -torch.logsumexp(-beta * boxes, dim=-1) / beta if beta else boxes.amin(-1)
        else:
            world = free
        own = torch.full_like(free, float("inf")) if self.pairs.shape[1] else free
        accumulated = None
        # Forward-mode differentiation carries one tangent per trajectory
        # parameter. Materializing every pair at every physics sample can exceed
        # GPU memory, and adding waypoints widens each tangent block. Reduce
        # bounded chunks instead; this is the same exact minimum. logaddexp
        # combines the softmin chunks without ever forming the full pair axis.
        for begin in range(0, self.pairs.shape[1], self.pair_chunk):
            i, j = self.pairs[:, begin:begin+self.pair_chunk]
            distances = (torch.linalg.vector_norm(centers[..., i, :] - centers[..., j, :], dim=-1)
                         - self.radii[i] - self.radii[j])
            if beta:
                term = torch.logsumexp(-beta * distances, dim=-1)
                accumulated = term if accumulated is None else torch.logaddexp(accumulated, term)
            else:
                own = torch.minimum(own, distances.amin(-1))
        if beta and accumulated is not None:
            own = -accumulated / beta
        return torch.stack((world, own), dim=-1)
