"""Task interface consumed by autonomous collection and other task clients."""
import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import matrix_from_quat
from .progress import ThrowProgress, grasp_contact_columns, grasp_side_contacts


class ThrowContext(ManagerTermBase):
    object_name = "manipulated_object"
    destination_name = "destination"
    camera_name = "camera"
    action_schema = "absolute_arm_joints_6_gripper_sign_v2"
    arm_joint_names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                       "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    wrist_body_name = "wrist_3_link"
    tcp_offset = (0.0, 0.0, 0.14)
    # Common +X approach/+Y closing -> calibrated Robotiq wrist +Z approach/+X closing.
    grasp_to_wrist_rotation = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if env.cfg.decimation != 1:
            raise ValueError("Throw task requires contact evaluation at every physics step")
        self.env = env
        if getattr(env.cfg, "grasp_tcp_offset", None) is not None:
            self.tcp_offset = env.cfg.grasp_tcp_offset
        self.object = env.scene[self.object_name]
        self.spec = env.cfg.object_spec
        self.containment_center_only = getattr(env.cfg, "containment_center_only", False)
        self.progress = ThrowProgress(env.num_envs, env.device, env.physics_dt, env.cfg.criteria)
        # The workcell centre is the robot's configured mount, read once. Reading the
        # live root buffer instead is wrong on the first update after a reset, when it
        # can still be zero: a scene whose workcell sits metres from the environment
        # origin then reports the object out of bounds before the episode starts.
        self.workcell_xy = torch.tensor(env.cfg.scene.robot.init_state.pos[:2],
                                        device=env.device, dtype=torch.float32)
        self.last_step = -1
        self.target_goal = None
        if getattr(env.cfg, 'target_goal', None) is not None:
            from .target_goal import TargetGoalMonitor
            self.target_goal = TargetGoalMonitor(env.cfg.target_goal, env.num_envs, env.device)

    @property
    def success(self):
        return self.progress.success

    @property
    def failed(self):
        return self.progress.failed

    def reset(self, env_ids=None):
        self.progress.reset(env_ids)
        if self.target_goal is not None:
            self.target_goal.reset(env_ids)
        self.last_step = -1

    def update(self, env):
        if self.last_step == env.common_step_counter:
            return
        self.last_step = env.common_step_counter
        sensor = env.scene["object_contact"]
        points, forces = sensor.data.contact_pos_w, sensor.data.force_matrix_w
        if points is None or forces is None:
            raise RuntimeError("Throw task requires filtered contact points and forces")
        contacts = torch.isfinite(points[:, 0]).all(-1)
        loaded = contacts & (forces[:, 0].norm(dim=-1) > 0.01)
        if not hasattr(self, '_grasp_contact_columns'):
            self._grasp_contact_columns = grasp_contact_columns(
                sensor.cfg.filter_prim_paths_expr,
                getattr(env.cfg, 'grasp_contact_mode', 'inner_fingers'))
        grasp_contacts = grasp_side_contacts(loaded, self._grasp_contact_columns)
        n = sensor.robot_filter_count
        position = self.object.data.root_pos_w - env.scene.env_origins
        extent = self.spec.half_extents(matrix_from_quat(self.object.data.root_quat_w))
        center, size = self.destination_volume()
        goal_inside = goal_event = None
        if self.target_goal is not None:
            goal_position, goal_velocity = self.goal_frame(position, self.object.data.root_vel_w)
            goal_inside, goal_event = self.target_goal.update(
                goal_position, matrix_from_quat(self.object.data.root_quat_w), self.spec,
                goal_velocity, self.progress.lifted & ~contacts[:, :n].any(-1))
        self.progress.update(position, extent, center, size/2, grasp_contacts, contacts[:, :n].any(-1),
            loaded[:, n:].any(-1), self.out_of_bounds(position),
            containment_center_only=self.containment_center_only,
            goal_inside=goal_inside, goal_event=goal_event)

    def goal_frame(self, position, velocity):
        """Object state in the frame the static target goal was authored in (identity unless the target moves)."""
        return position, velocity

    def out_of_bounds(self, position):
        """Dropped below the work surface, or thrown clear of the workcell."""
        c = self.env.cfg.criteria
        return ((position[:, 2] < c.table_height - c.bounds_drop)
                | ((position[:, :2] - self.workcell_xy).norm(dim=-1) > c.bounds_radius))

    def __call__(self, env):
        self.update(env)
        return self.success.float()

    def destination_volume(self):
        box = self.env.cfg.destination_box
        return (torch.tensor(box.center, device=self.env.device),
                torch.tensor(box.size, device=self.env.device))

    def collision_world(self):
        """cuRobo primitive world in robot-root coordinates; exclude the grasped object."""
        root = self.env.scene["robot"].data.root_pos_w[0] - self.env.scene.env_origins[0]
        world = {}
        for name in self.env.cfg.collision_prims:
            cfg = getattr(self.env.cfg.scene, name)
            pos = torch.tensor(cfg.init_state.pos, device=root.device) - root
            world[name] = {"dims": list(cfg.spawn.size), "pose": pos.tolist() + list(cfg.init_state.rot)}
        for name, obstacle in getattr(self.env.cfg, 'target_obstacles', {}).items():
            pos = torch.tensor(obstacle['pose'][:3], device=root.device)-root
            world[name] = {'dims': obstacle['dims'], 'pose': pos.tolist()+obstacle['pose'][3:]}
        return {"cuboid": world}

    def status(self, env_id=0):
        p = self.progress
        for name in ("success", "failed", "released", "lifted"):
            if getattr(p, name)[env_id].item():
                return name
        return "grasping"


def context(env):
    return env.reward_manager.get_term_cfg("task_context").func


def success(env):
    ctx = context(env)
    ctx.update(env)
    return ctx.success


def failed(env):
    ctx = context(env)
    ctx.update(env)
    return ctx.failed
