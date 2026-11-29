# Cavity geometry adapted from IsaacLab-Extrinsic-Dexterity commit 4a37f57.
# See ../throw_object/REFERENCE_LICENSE.txt.
"""Track all bodies of a thrown assembly, including free contents and hinge links."""
import math
import torch
from isaaclab.utils.math import matrix_from_quat
from ....uniform_object.static_destination.throw_object.task import ThrowContext


class CompoundThrowContext(ThrowContext):
    # Imported grasp positions reference the fingertip region of this same hand.
    tcp_offset = (0.0, 0.0018, 0.175)

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.geometry = env.cfg.object_geometry
        self.articulated = env.cfg.payload_articulation
        self.bodies = [env.scene[name] for name in env.cfg.payload_body_names]
        self.ids = ([self.object.body_names.index(p.rsplit("/", 1)[-1]) for p in self.geometry.paths]
                    if self.articulated else list(range(len(self.bodies))))
        self.vertices = [torch.tensor(v, device=env.device, dtype=torch.float32) for v in self.geometry.vertices]
        self.sensors = [env.scene["object_contact" if i == 0 else f"content_contact_{i}"]
                        for i in range(len(self.geometry.paths))]
        profile = self.geometry.cavity_profile
        self.cavity = None if profile is None else torch.tensor(profile, device=env.device, dtype=torch.float32)
        angle = (torch.arange(64, device=env.device) + .5) * (2 * torch.pi / 64)
        self.normals = torch.stack((angle.cos(), angle.sin()))
        self.minimum_clearance = torch.full((env.num_envs,), torch.inf, device=env.device)
        self.bounds = torch.zeros((env.num_envs, 2, 3), device=env.device)
        self.finger_contact = torch.zeros((env.num_envs, 2), dtype=torch.bool, device=env.device)
        self.robot_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.forbidden_contact = torch.zeros_like(self.robot_contact)

    def states(self):
        if self.articulated:
            return self.object.data.body_state_w[:, self.ids]
        return torch.stack([body.data.root_state_w for body in self.bodies], dim=1)

    def update(self, env):
        if self.last_step == env.common_step_counter:
            return
        self.last_step = env.common_step_counter
        state = self.states()
        if not torch.isfinite(state).all():
            raise RuntimeError("Non-finite compound-object state")
        rotations = matrix_from_quat(state[..., 3:7])
        worlds = [v @ r.transpose(-2, -1) + p[:, None]
                  for v, r, p in zip(self.vertices, rotations.unbind(1), state[..., :3].unbind(1))]
        if self.cavity is not None:
            clearances = []
            for index, world in enumerate(worlds[1:], start=1):
                radius = self.geometry.sphere_radii[index]
                points = world if radius is None else state[:, index:index+1, :3]
                local = (points - state[:, 0, None, :3]) @ rotations[:, 0]
                z = local[..., 2].contiguous()
                interval = torch.searchsorted(self.cavity[:, 0].contiguous(), z).clamp(1, len(self.cavity)-1)
                lower, upper = self.cavity[interval-1], self.cavity[interval]
                slope = (upper[..., 1]-lower[..., 1]) / (upper[..., 0]-lower[..., 0])
                radial = lower[..., 1] + slope*(z-lower[..., 0])
                wall = (radial*math.cos(math.pi/64)-(local[..., :2] @ self.normals).amax(-1)) / (1+slope.square()).sqrt()
                clearance = torch.minimum(wall, torch.minimum(z-self.cavity[0, 0], self.cavity[-1, 0]-z))
                clearances.append((clearance-(radius or 0)).amin(-1))
            self.minimum_clearance = torch.stack(clearances).amin(0)
            if (self.minimum_clearance < -.001).any():
                if env.num_envs == 1:
                    raise RuntimeError(f"Contents exceeded 1 mm cavity penetration: {self.minimum_clearance.tolist()}")
                # Reject only the invalid condition in a shared physics batch.
                # Keep its failed flag latched until the next checkpoint/reset.
                invalid = self.minimum_clearance < -.001
                self.progress.failed |= invalid
                self.progress.success &= ~invalid
        lowers, uppers = [], []
        for index, (world, radius) in enumerate(zip(worlds, self.geometry.sphere_radii)):
            lowers.append(world.amin(1) if radius is None else state[:, index, :3]-radius)
            uppers.append(world.amax(1) if radius is None else state[:, index, :3]+radius)
        self.bounds = torch.stack((torch.stack(lowers).amin(0), torch.stack(uppers).amax(0)), dim=1)
        self.bounds -= env.scene.env_origins[:, None]
        contact, loaded = [], []
        for sensor in self.sensors:
            points, forces = sensor.data.contact_pos_w, sensor.data.force_matrix_w
            present = torch.isfinite(points[:, 0]).all(-1)
            contact.append(present)
            loaded.append(present & (forces[:, 0].norm(dim=-1) > .01))
        contact, loaded = torch.stack(contact).any(0), torch.stack(loaded).any(0)
        n = self.sensors[0].robot_filter_count
        self.finger_contact = loaded[:, :2]
        self.robot_contact = contact[:, :n].any(-1)
        self.forbidden_contact = loaded[:, n:].any(-1)
        center, size = self.destination_volume()
        lower, upper = (self.bounds-(center[:, None] if center.ndim > 1 else center)).unbind(1)
        support = (next(i for i, path in enumerate(self.geometry.paths)
                        if path.rsplit('/', 1)[-1].lower() == 'base') if self.articulated else 0)
        position, extent = self.bounds.mean(1), (self.bounds[:, 1]-self.bounds[:, 0])/2
        goal_position, goal_velocity = self.goal_frame(position, state[:, support, 7:13])
        settled = ((lower[:, 2]+size[2]/2 <= .01)
                   & (goal_velocity[:, :3].norm(dim=-1) < .1)
                   & (goal_velocity[:, 3:].norm(dim=-1) < 1.0))
        inside = ((lower[:, :2] >= -size[:2]/2-.001).all(-1)
                  & (upper[:, :2] <= size[:2]/2+.001).all(-1)
                  & (lower[:, 2] >= -size[2]/2-.001)
                  & ((upper[:, 2] <= size[2]/2+.001) | settled))
        if self.target_goal is not None:
            local = (goal_position-self.target_goal.center) @ self.target_goal.axes.T
            if self.target_goal.goal.get('success_mode') == 'center_overlap':
                # Use the assembly's live geometric bounds, not its randomized
                # CoM or a fixed root-link size. Retain the usual grasp/dwell gates.
                projected = extent @ self.target_goal.axes.abs().T
                inside = self.target_goal.center_overlap(local, projected, self.spec,
                    goal_velocity, self.progress.lifted & ~self.robot_contact)
            else:
                inside &= self.target_goal.fits_opening(local, extent, self.spec, resting=True)
        self.progress.update(position, extent, center, size/2, self.finger_contact,
            self.robot_contact, self.forbidden_contact, self.out_of_bounds(position), goal_inside=inside)
