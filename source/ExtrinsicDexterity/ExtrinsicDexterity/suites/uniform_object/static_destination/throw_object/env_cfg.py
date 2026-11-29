"""Primitive throwing workcell and explicit absolute-joint action contract."""
import isaaclab.sim as sim
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg, mdp
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from .....assets.robots import ur5e_cfg, UR5E_ARM_JOINT_NAMES
from .....assets.sensors import scene_camera
from .contact_sensor import ThrowObjectContactSensorCfg
from .robot import spawn_uwlab_robotiq
from .progress import ObjectSpec, ThrowCriteria
from . import task

# Horizontal throw distance. The object starts at x=0.46, so this is the only
# number that sets how hard the arm has to throw. The reference throw_ball scene
# uses 1.55; lowering it reduces the required release speed and therefore the
# peak joint torque, at the cost of no longer matching that benchmark.
BOX_CENTER_X = 1.25
BOX_WALL_OFFSET = 0.16
BOX_CENTER = (BOX_CENTER_X, 0.0, 0.13)
BOX_SIZE = (0.30, 0.30, 0.22)


@configclass
class DestinationBox:
    """Interior volume the thrown object must come to rest inside."""
    center: tuple[float, float, float] = BOX_CENTER
    size: tuple[float, float, float] = BOX_SIZE


PRIMITIVE_COLLISION_PRIMS = ("table", "robot_mount", "destination",
                             "box_left", "box_right", "box_front", "box_back")


def fixed_cuboid(name, position, size, color=(0.35, 0.38, 0.42)):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
        spawn=sim.CuboidCfg(size=size,
            rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=color)),
    )


@configclass
class ThrowSceneCfg(InteractiveSceneCfg):
    robot = ur5e_cfg(pos=(0.0, 0.0, 0.013), contact_sensors=True)
    table = fixed_cuboid("Table", (0.8, 0.0, -0.05), (2.4, 1.0, 0.1), (0.32, 0.24, 0.16))
    robot_mount = fixed_cuboid("RobotMount", (0.0, 0.0, 0.0065), (0.22, 0.22, 0.013))
    destination = fixed_cuboid("BoxFloor", (BOX_CENTER_X, 0.0, 0.01), (0.34, 0.34, 0.02), (0.05, 0.18, 0.40))
    box_left = fixed_cuboid("BoxLeft", (BOX_CENTER_X, -0.16, 0.13), (0.34, 0.02, 0.22), (0.05, 0.18, 0.40))
    box_right = fixed_cuboid("BoxRight", (BOX_CENTER_X, 0.16, 0.13), (0.34, 0.02, 0.22), (0.05, 0.18, 0.40))
    box_front = fixed_cuboid("BoxFront", (BOX_CENTER_X-BOX_WALL_OFFSET, 0.0, 0.13), (0.02, 0.30, 0.22), (0.05, 0.18, 0.40))
    box_back = fixed_cuboid("BoxBack", (BOX_CENTER_X+BOX_WALL_OFFSET, 0.0, 0.13), (0.02, 0.30, 0.22), (0.05, 0.18, 0.40))
    manipulated_object: RigidObjectCfg = None
    ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim.GroundPlaneCfg(),
                         init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.0)))
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim.DomeLightCfg(intensity=2000.0))
    camera = scene_camera("{ENV_REGEX_NS}/Camera", (1.15, 1.5, 1.5), (0.8, 0.0, 0.15), focal_length=16.0,
                          resolution=(640, 480), data_types=["rgb", "distance_to_image_plane"],
                          update_period=1/30)
    object_contact = ThrowObjectContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Object", update_period=0.0, track_contact_points=True,
        max_contact_data_count_per_prim=64,
        finger_body_names=("left_inner_finger", "right_inner_finger"))


@configclass
class Actions:
    arm = mdp.JointPositionActionCfg(asset_name="robot", joint_names=UR5E_ARM_JOINT_NAMES,
                                   preserve_order=True, use_default_offset=False, scale=1.0)
    gripper = mdp.BinaryJointPositionActionCfg(asset_name="robot", joint_names=["finger_joint"],
        open_command_expr={"finger_joint": 0.0}, close_command_expr={"finger_joint": 0.785398})


@configclass
class Observations:
    @configclass
    class Policy(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(func=mdp.joint_pos)
        joint_vel = ObservationTermCfg(func=mdp.joint_vel)
        last_action = ObservationTermCfg(func=mdp.last_action)
        def __post_init__(self):
            self.concatenate_terms = False
            self.enable_corruption = False
    policy = Policy()


@configclass
class Events:
    reset_scene = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset",
                              params={"reset_joint_targets": True})


@configclass
class Rewards:
    task_context = RewardTermCfg(func=task.ThrowContext, weight=1.0)


@configclass
class Terminations:
    success = TerminationTermCfg(func=task.success)
    failed = TerminationTermCfg(func=task.failed)
    timeout = TerminationTermCfg(func=mdp.time_out, time_out=True)


@configclass
class SphereThrowEnvCfg(ManagerBasedRLEnvCfg):
    scene = ThrowSceneCfg(num_envs=1, env_spacing=8.0)
    object_spec: ObjectSpec = ObjectSpec()
    criteria: ThrowCriteria = ThrowCriteria()
    destination_box: DestinationBox = DestinationBox()
    collision_prims: tuple[str, ...] = PRIMITIVE_COLLISION_PRIMS
    actions = Actions()
    observations = Observations()
    events = Events()
    rewards = Rewards()
    terminations = Terminations()
    viewer = ViewerCfg(eye=(2.7, 2.1, 1.6), lookat=(0.8, 0.0, 0.15), origin_type="env")

    def __post_init__(self):
        self.decimation = 1
        self.sim.dt = 1/240
        self.sim.render_interval = 8
        self.sim.physx.enable_ccd = True
        self.episode_length_s = self.criteria.timeout_s
        self.scene.robot.spawn.func = spawn_uwlab_robotiq
        material = sim.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6,
                                            restitution=0.0, restitution_combine_mode="min")
        self.sim.physics_material = material
        properties = dict(mass_props=sim.MassPropertiesCfg(mass=self.object_spec.mass),
            rigid_props=sim.RigidBodyPropertiesCfg(solver_position_iteration_count=16,
                solver_velocity_iteration_count=4, max_depenetration_velocity=1.0),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
            activate_contact_sensors=True, physics_material=material,
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.95, 0.25, 0.03)))
        spawn = (sim.SphereCfg(radius=self.object_spec.size[0]/2, **properties)
                 if self.object_spec.shape == "sphere" else
                 sim.CylinderCfg(radius=self.object_spec.size[0]/2, height=self.object_spec.size[2], **properties)
                 if self.object_spec.shape == "cylinder" else sim.CuboidCfg(size=self.object_spec.size, **properties))
        self.scene.manipulated_object = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object", spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.46, 0.0, self.object_spec.size[2]/2 + 0.001)))


@configclass
class CuboidThrowEnvCfg(SphereThrowEnvCfg):
    object_spec: ObjectSpec = ObjectSpec(shape="cuboid", size=(0.04, 0.05, 0.035), mass=0.05)
