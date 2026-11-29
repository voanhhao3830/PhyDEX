"""Independent motion of one solid sliding wall above a moving bin."""
import math
import torch
from isaaclab.utils.math import matrix_from_quat
from ..throw_moving_target.env import MovingTargetEnv, MovingTargetContext


class ApertureThrowEnv(MovingTargetEnv):
    def __init__(self, cfg, **kwargs):
        settings = cfg.aperture
        motion = settings["motion"]
        if (len(motion["amplitude"]) != 3 or motion["amplitude"][2] != 0
                or not all(math.isfinite(v) for v in (*motion["amplitude"], motion["period"], motion["phase"]))
                or motion["period"] <= 0 or min(settings["wall_size"]) <= 0
                or settings["thickness"] <= 0 or settings["margin"] < 0):
            raise ValueError("Sliding wall needs finite horizontal motion and positive dimensions/period")
        super().__init__(cfg, **kwargs)

    def aperture_offset(self, time):
        motion = self.cfg.aperture["motion"]
        return time.new_tensor(motion["amplitude"])*torch.sin(
            time[..., None]*(2*math.pi/motion["period"])+motion["phase"])

    def step(self, action):
        import omni.physx
        omni.physx.get_physx_simulation_interface().flush_changes()
        offset = self.aperture_offset((self.episode_length_buf.double()+1)*self.step_dt).float()
        ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
        for name in self.cfg.aperture["body_names"]:
            asset = self.scene[name]
            pose = asset.data.default_root_state[:, :7].clone()
            pose[:, :3] += self.scene.env_origins+offset
            asset.root_physx_view.set_kinematic_targets(pose[:, [0, 1, 2, 4, 5, 6, 3]].contiguous(), ids)
        return super().step(action)


def reset_aperture(env, env_ids):
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    offset = env.aperture_offset(torch.zeros(len(ids), device=env.device))
    for name in env.cfg.aperture["body_names"]:
        asset = env.scene[name]
        pose = asset.data.default_root_state[ids, :7].clone()
        pose[:, :3] += env.scene.env_origins[ids]+offset
        asset.write_root_pose_to_sim(pose, env_ids=ids)
        targets = asset.root_physx_view.get_transforms().clone()
        targets[ids] = pose[:, [0, 1, 2, 4, 5, 6, 3]]
        asset.root_physx_view.set_kinematic_targets(targets, ids.to(torch.int32))


class ApertureThrowContext(MovingTargetContext):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        for name in ("gate_seen", "gate_passed", "gate_hit", "gate_launch_checked", "gate_invalid_launch"):
            setattr(self.progress, name, torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))

    def aperture_volume(self):
        cfg = self.env.cfg.aperture
        panel = self.env.scene[cfg["body_names"][0]]
        position = panel.data.root_pos_w[0]-self.env.scene.env_origins[0]
        offset = position-position.new_tensor(panel.cfg.init_state.pos)
        return (position.new_tensor(cfg["center"])+offset,
                position.new_tensor([*cfg["wall_size"], cfg["thickness"]]))

    def gap_bounds(self):
        """Robot-side exposed rectangle, before shrinking for the cube size.

        A reversed X interval means this passage is closed. Other exposed edges
        can exist; the planner deliberately chooses this one continuous passage.
        """
        wall, wall_size = self.aperture_volume()
        box, box_size = self.destination_volume()
        low, high = box[:2]-box_size[:2]/2, box[:2]+box_size[:2]/2
        high = high.clone()
        high[0] = torch.minimum(high[0], wall[0]-wall_size[0]/2)
        return low, high

    def aperture_prediction(self):
        motion = self.env.cfg.aperture["motion"]
        frequency = 2*math.pi/motion["period"]
        return {"amplitude": motion["amplitude"], "angular_frequency": frequency,
                "phase": motion["phase"]+frequency*float(self.env.episode_length_buf[0])*self.env.step_dt}

    def update(self, env):
        if self.last_step == env.common_step_counter:
            return
        super().update(env)
        p = self.progress
        center, size = self.aperture_volume()
        box, box_size = self.destination_volume()
        pos = self.object.data.root_pos_w-env.scene.env_origins
        extent = self.spec.half_extents(matrix_from_quat(self.object.data.root_quat_w))
        bottom, top = center[2]-size[2]/2, center[2]+size[2]/2
        first_release = p.detached & ~p.gate_launch_checked
        p.gate_invalid_launch |= first_release & (pos[:, 2]-extent[:, 2] <= top)
        p.gate_launch_checked |= p.detached
        in_slab = (pos[:, 2]-extent[:, 2] <= top) & (pos[:, 2]+extent[:, 2] >= bottom)
        # A solid slab has no hole. A valid gap is inside the box projection
        # and wholly outside the wall footprint, on any exposed side.
        clears_wall = ((pos[:, :2]-center[:2]).abs()-extent[:, :2] >= size[:2]/2-1e-6).any(-1)
        fits_box = ((pos[:, :2]-box[:2]).abs()+extent[:, :2] <= box_size[:2]/2+1e-6).all(-1)
        contact = env.scene["gate_contact"].data.net_forces_w.norm(dim=-1).amax(-1) > .01
        p.gate_hit |= contact | (p.detached & in_slab & ~(clears_wall & fits_box))
        p.gate_seen |= p.detached & in_slab & clears_wall & fits_box & (self.object.data.root_lin_vel_w[:, 2] < 0)
        p.gate_passed |= p.gate_seen & p.detached & (pos[:, 2]+extent[:, 2] < bottom)
        p.failed |= p.gate_hit | p.gate_invalid_launch | (p.success & ~p.gate_passed)
        p.success &= ~p.failed

    def status(self, env_id=0):
        if self.progress.gate_hit[env_id]:
            return "sliding_wall_collision_or_missed_gap"
        if self.progress.gate_invalid_launch[env_id]:
            return "released_below_cover"
        return super().status(env_id)

    def collision_world(self):
        world = super().collision_world()
        amplitude = self.env.cfg.aperture["motion"]["amplitude"]
        for name in self.env.cfg.aperture["body_names"]:
            cuboid = world["cuboid"][name]
            cuboid["dims"] = [d+2*abs(a) for d, a in zip(cuboid["dims"], amplitude)]
        return world
