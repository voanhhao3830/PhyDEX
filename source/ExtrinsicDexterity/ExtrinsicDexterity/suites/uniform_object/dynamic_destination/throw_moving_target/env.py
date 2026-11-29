"""A physically translating bin driven by the episode's simulation clock."""
import math
import torch
from isaaclab.envs import ManagerBasedRLEnv
from ...static_destination.throw_object.task import ThrowContext

TARGET_BODIES = ("destination", "box_left", "box_right", "box_front", "box_back")


def target_bodies(scene):
    """The destination and, for the legacy open box, its walls; catalog targets have no walls."""
    return tuple(name for name in TARGET_BODIES if name in scene.keys() and scene[name] is not None)


class MovingTargetEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        motion = cfg.target_motion
        if motion.get("drive") != "velocity" and (cfg.scene.num_envs != 1 or cfg.decimation != 1):
            raise ValueError("Kinematic-target moving bins require one environment and decimation=1; "
                             "use drive='velocity' for batched GPU collection")
        amplitude = motion["amplitude"]
        if (len(amplitude) != 3 or amplitude[2] != 0
                or not all(math.isfinite(a) for a in amplitude)
                or not math.isfinite(motion["period"]) or motion["period"] <= 0
                or not math.isfinite(motion["phase"])):
            raise ValueError("Target motion requires finite horizontal amplitude, positive period, and finite phase")
        # Isaac Sim 5.1's GPU rigid-body view does not implement kinematic
        # targets. CPU PhysX provides real contact velocities for the bin;
        # the autonomous optimizer still runs on the requested CUDA device.
        if motion.get("drive") != "velocity" and str(cfg.sim.device).startswith("cuda"):
            cfg.planning_device = str(cfg.sim.device)
            torch.cuda.set_device(cfg.planning_device)
            cfg.sim.device = "cpu"
        super().__init__(cfg, **kwargs)

    def target_offset(self, time):
        motion = self.cfg.target_motion
        amplitude = time.new_tensor(motion["amplitude"])
        return torch.sin(time[..., None]*(2*math.pi/motion["period"]) + motion["phase"]) * amplitude

    @property
    def velocity_driven(self):
        return self.cfg.target_motion.get("drive") == "velocity"

    def target_velocity(self, time):
        motion = self.cfg.target_motion
        frequency = 2*math.pi/motion["period"]
        amplitude = time.new_tensor(motion["amplitude"])
        return torch.cos(time[..., None]*frequency + motion["phase"]) * amplitude * frequency

    def drive_targets(self, ids=None):
        """Set every selected environment's destination pose and velocity from its own clock.

        The destination is a gravity-free dynamic body: the GPU tensor view cannot
        take kinematic targets, and a teleported kinematic body exerts no contact velocity.
        """
        ids = torch.arange(self.num_envs, device=self.device) if ids is None else ids
        time = self.episode_length_buf[ids].double() * self.step_dt
        offset, velocity = self.target_offset(time).float(), self.target_velocity(time).float()
        state = torch.cat((velocity, torch.zeros_like(velocity)), dim=-1)
        for name in target_bodies(self.scene):
            asset = self.scene[name]
            pose = asset.data.default_root_state[ids, :7].clone()
            pose[:, :3] += self.scene.env_origins[ids] + offset
            asset.write_root_pose_to_sim(pose, env_ids=ids)
            asset.write_root_velocity_to_sim(state, env_ids=ids)

    def step(self, action):
        if self.velocity_driven:
            self.drive_targets()
            return super().step(action)
        # A kinematic target produces contact velocity and pushes the cube;
        # writing poses each frame would teleport the collider instead.
        import omni.physx
        # Flush reset pose edits before setting the first target; otherwise
        # USD synchronization can overwrite that target on the first step.
        omni.physx.get_physx_simulation_interface().flush_changes()
        time = (self.episode_length_buf.double() + 1) * self.step_dt
        offset = self.target_offset(time).float()
        ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
        for name in target_bodies(self.scene):
            asset = self.scene[name]
            pose = asset.data.default_root_state[:, :7].clone()
            pose[:, :3] += self.scene.env_origins + offset
            asset.root_physx_view.set_kinematic_targets(pose[:, [0, 1, 2, 4, 5, 6, 3]].contiguous(), ids)
        return super().step(action)


def reset_target(env, env_ids):
    if env.velocity_driven:
        env.drive_targets(None if env_ids is None else torch.as_tensor(env_ids, device=env.device))
        return
    ids = (torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids)
    offset = env.target_offset(torch.zeros(len(ids), device=env.device))
    for name in target_bodies(env.scene):
        asset = env.scene[name]
        pose = asset.data.default_root_state[ids, :7].clone()
        pose[:, :3] += env.scene.env_origins[ids] + offset
        asset.write_root_pose_to_sim(pose, env_ids=ids)
        targets = asset.root_physx_view.get_transforms().clone()
        targets[ids] = pose[:, [0, 1, 2, 4, 5, 6, 3]]
        asset.root_physx_view.set_kinematic_targets(targets, ids.to(torch.int32))


class MovingTargetContext(ThrowContext):
    def destination_volume(self):
        floor = self.env.scene[self.destination_name]
        base = floor.data.root_pos_w[0] - self.env.scene.env_origins[0]
        cavity = base.new_tensor(self.env.cfg.destination_box.center)
        cavity -= base.new_tensor(floor.cfg.init_state.pos)
        return base + cavity, base.new_tensor(self.env.cfg.destination_box.size)

    def destination_shift(self):
        """Live displacement (N, 3) of each destination from the pose its static goal geometry was authored at."""
        floor = self.env.scene[self.destination_name]
        return (floor.data.root_pos_w - self.env.scene.env_origins) - floor.data.default_root_state[:, :3]

    def clock(self):
        return self.env.episode_length_buf.double()*self.env.step_dt

    def destination_velocity(self):
        return self.env.target_velocity(self.clock()).float() if self.env.velocity_driven else \
            self.env.target_velocity(self.clock()[:1]).float().expand(self.env.num_envs, 3)

    def goal_frame(self, position, velocity):
        # Express the payload relative to the moving destination, including its velocity,
        # so the settled-speed and opening checks match the static-target rule.
        relative = velocity.clone()
        relative[:, :3] -= self.destination_velocity()
        return position - self.destination_shift(), relative

    def target_prediction(self, env_id=0):
        motion = self.env.cfg.target_motion
        frequency = 2*math.pi/motion["period"]
        return {"amplitude": motion["amplitude"], "angular_frequency": frequency,
                "phase": motion["phase"] + frequency*float(self.clock()[env_id])}

    def collision_world(self):
        # Static planners must avoid the entire region swept by the bin.
        # Landing into it is handled by the time-dependent ballistic constraint.
        world = super().collision_world()
        amplitude = self.env.cfg.target_motion["amplitude"]
        for name in (*TARGET_BODIES, "catalog_target"):
            if name not in world["cuboid"]:
                continue
            cuboid = world["cuboid"][name]
            cuboid["dims"] = [d + 2*abs(a) for d, a in zip(cuboid["dims"], amplitude)]
        return world
