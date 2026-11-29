"""Tip-first dart scoring and an idealized adhesive practice target."""
import math
import torch
from isaaclab.utils.math import matrix_from_quat
from ....uniform_object.static_destination.throw_object.task import ThrowContext
from isaaclab.envs import ManagerBasedRLEnv


class DartThrowEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.scene.num_envs != 1:
            raise ValueError("Dart throwing currently requires one environment")
        # CPU PhysX keeps contact/capture and replay on the same deterministic
        # path as the moving-target tasks; the optimizer remains on CUDA.
        if str(cfg.sim.device).startswith("cuda"):
            cfg.planning_device = str(cfg.sim.device)
            torch.cuda.set_device(cfg.planning_device)
            cfg.sim.device = "cpu"
        super().__init__(cfg, **kwargs)

    def step(self, action):
        import omni.physx
        # Apply checkpoint/reset pose edits before physics, just as the moving
        # target tasks do. Otherwise the first restored contact frame can drift.
        omni.physx.get_physx_simulation_interface().flush_changes()
        return super().step(action)



class DartThrowContext(ThrowContext):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = self.progress
        for name in ("dart_stuck", "dart_bad_hit", "dart_previous_valid"):
            setattr(p, name, torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
        p.dart_previous_state = torch.zeros((env.num_envs,13), device=env.device)
        p.dart_capture_pose = torch.zeros((env.num_envs,7), device=env.device)
        p.dart_dwell = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        for name in ("dart_radial_error", "dart_axis_angle", "dart_velocity_angle"):
            setattr(p, name, torch.zeros(env.num_envs, device=env.device))

    def throw_target(self, root, offset):
        center = root.new_tensor(self.env.cfg.dart["center"])-root
        center[1:] += root.new_tensor(offset)
        return center

    def update(self, env):
        if self.last_step == env.common_step_counter:
            return
        super().update(env)
        p, cfg = self.progress, env.cfg.dart
        state = self.object.data.root_state_w.clone()
        axis = matrix_from_quat(state[:,3:7])[:,:,2]
        tip = state[:,:3]-env.scene.env_origins+cfg["tip_length"]*axis
        old = p.dart_previous_state
        # The last pre-contact velocity avoids judging the collision impulse as
        # launch direction. A capture skin catches the tip just before contact.
        old_axis = matrix_from_quat(old[:,3:7])[:,:,2]
        old_tip = old[:,:3]-env.scene.env_origins+cfg["tip_length"]*old_axis
        velocity = old[:,7:10]+torch.linalg.cross(old[:,10:13], cfg["tip_length"]*old_axis)
        center = state.new_tensor(cfg["center"])
        capture_x = center[0]-cfg["capture_tolerance"]
        crossing = p.dart_previous_valid & (old_tip[:,0]<capture_x) & (tip[:,0]>=capture_x)
        force = env.scene["dart_contact"].data.force_matrix_w
        contact = force.flatten(1).norm(dim=-1) > .01
        candidate = ~p.dart_stuck & (crossing | contact)
        radial = (tip[:,1:]-center[1:]).norm(dim=-1)
        axis_cos = axis[:,0]
        velocity_cos = (axis*velocity).sum(-1)/velocity.norm(dim=-1).clamp_min(1e-6)
        valid = (p.released & ~p.failed & (radial <= cfg["hit_radius"])
                 & (axis_cos >= math.cos(math.radians(cfg["max_axis_angle_deg"])))
                 & (velocity_cos >= math.cos(math.radians(cfg["max_velocity_angle_deg"])))
                 & (velocity[:,0] >= cfg["minimum_speed"])
                 & ((tip[:,0]-center[0]).abs() <= .025))
        hit = candidate & valid
        p.dart_bad_hit |= candidate & ~valid
        p.dart_radial_error = torch.where(candidate, radial, p.dart_radial_error)
        p.dart_axis_angle = torch.where(candidate, axis_cos.clamp(-1,1).acos()*180/math.pi, p.dart_axis_angle)
        p.dart_velocity_angle = torch.where(candidate, velocity_cos.clamp(-1,1).acos()*180/math.pi, p.dart_velocity_angle)
        p.dart_capture_pose[hit] = state[hit,:7]
        p.dart_stuck |= hit
        p.failed |= p.dart_bad_hit
        # Idealized foam capture: no orientation correction or mid-flight steering.
        # Freeze only a validated tip-first impact at its measured pose.
        ids = p.dart_stuck.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.object.write_root_pose_to_sim(p.dart_capture_pose[ids], env_ids=ids)
            self.object.write_root_velocity_to_sim(torch.zeros((len(ids),6),device=env.device), env_ids=ids)
        p.dart_dwell += p.dart_stuck.long()
        p.success = (p.dart_dwell*env.step_dt >= cfg["capture_dwell"]) & ~p.failed
        p.dart_previous_state.copy_(state)
        p.dart_previous_valid[:] = True

    def status(self, env_id=0):
        if self.progress.dart_bad_hit[env_id]:
            return "dart_missed_or_not_tip_first"
        return super().status(env_id)
