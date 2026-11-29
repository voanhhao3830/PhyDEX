"""Throw a cube over a physical wall into the moving RoboCasa target bin."""
import torch
from isaaclab.sensors import ContactSensorCfg
from .....utils.registration import register_scene_variants
from ..throw_object.env_cfg import fixed_cuboid
from ..throw_object_robocasa.scenes import throw_object_robocasa_task_variants
from ...dynamic_destination.throw_moving_target.throw_moving_target_env_cfg import throw_moving_target_env_cfg
from ...dynamic_destination.throw_moving_target.env import MovingTargetContext
from isaaclab.utils.math import matrix_from_quat


class WallThrowContext(MovingTargetContext):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Kept with progress so checkpoint capture/reset/replay include them.
        for name in ("wall_seen", "wall_cleared", "wall_hit", "wall_launch_checked", "wall_invalid_launch"):
            setattr(self.progress, name, torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))

    def update(self, env):
        if self.last_step == env.common_step_counter:
            return
        super().update(env)
        p = self.progress
        wall = env.cfg.scene.throw_wall
        front = wall.init_state.pos[0]-wall.spawn.size[0]/2
        back = wall.init_state.pos[0]+wall.spawn.size[0]/2
        top = wall.init_state.pos[2]+wall.spawn.size[2]/2
        pos = self.object.data.root_pos_w-env.scene.env_origins
        extent = self.spec.half_extents(matrix_from_quat(self.object.data.root_quat_w))
        first_release = p.detached & ~p.wall_launch_checked
        p.wall_invalid_launch |= first_release & (pos[:, 0]+extent[:, 0] >= front)
        p.wall_launch_checked |= p.detached
        in_slab = (pos[:, 0]+extent[:, 0] >= front) & (pos[:, 0]-extent[:, 0] <= back)
        above = pos[:, 2]-extent[:, 2] >= top
        contact = env.scene["wall_contact"].data.net_forces_w.norm(dim=-1).amax(-1) > .01
        # Enforce an over-the-wall passage, including a cube that tries to go
        # around an edge. Contact by either robot or cube also fails the task.
        p.wall_hit |= contact | (p.detached & in_slab & ~above)
        p.wall_seen |= p.detached & in_slab & above
        p.wall_cleared |= p.wall_seen & p.detached & (pos[:, 0]-extent[:, 0] > back)
        p.failed |= p.wall_hit | p.wall_invalid_launch | (p.success & ~p.wall_cleared)
        p.success &= ~p.failed

    def status(self, env_id=0):
        if self.progress.wall_hit[env_id]:
            return "wall_collision"
        if self.progress.wall_invalid_launch[env_id]:
            return "released_past_wall"
        return super().status(env_id)


def throw_over_wall_env_cfg(variant):
    cfg = throw_moving_target_env_cfg(variant)
    height = .45
    cfg.scene.throw_wall = fixed_cuboid("ThrowWall",
        (2.94, variant.placement("destination").pos[1], variant.surface_z+height/2),
        (.04, .68, height), (.55, .18, .10))
    cfg.scene.throw_wall.spawn.activate_contact_sensors = True
    cfg.scene.wall_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/ThrowWall", update_period=0.)
    cfg.scene.object_contact.forbidden_asset_names += ("ThrowWall",)
    cfg.collision_prims += ("throw_wall",)
    cfg.throw_wall = {"asset_name": "throw_wall", "clearance": .04,
                      "launch_margin": .08, "minimum_upward_speed": .5}
    cfg.rewards.task_context.func = WallThrowContext
    return cfg


TASK_IDS = register_scene_variants(suite="Inertial", task="ThrowOverWallRobocasa",
    cfg_factory=throw_over_wall_env_cfg, variants=throw_object_robocasa_task_variants(), randomize=False,
    entry_point="ExtrinsicDexterity.suites.uniform_object.dynamic_destination.throw_moving_target.env:MovingTargetEnv")
