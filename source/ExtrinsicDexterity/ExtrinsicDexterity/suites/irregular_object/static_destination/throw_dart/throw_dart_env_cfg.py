"""Horizontal barrel grasp and tip-first throw into an upright practice target."""
import math
from pathlib import Path
from dataclasses import replace
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from .....utils.registration import register_scene_variants
from ....uniform_object.static_destination.throw_object.env_cfg import fixed_cuboid, DestinationBox
from ....uniform_object.static_destination.throw_object.progress import ObjectSpec
from ....uniform_object.static_destination.throw_object_robocasa.scenes import throw_object_robocasa_task_variants
from ....uniform_object.static_destination.throw_object_robocasa.throw_object_robocasa_env_cfg import throw_object_robocasa_env_cfg
from .asset import SIZE, MASS, INERTIA
from .env import DartThrowContext


def throw_dart_env_cfg(variant):
    spec = ObjectSpec(shape="cylinder", size=SIZE, mass=MASS)
    def dart_cfg(spec, position):
        return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object",
            spawn=sim.UsdFileCfg(usd_path=str(Path(__file__).with_name("dart.usda"))),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(*position[:2], variant.surface_z+.08),
                rot=(math.sqrt(.5), 0., math.sqrt(.5), 0.)))
    cfg = throw_object_robocasa_env_cfg(variant, object_spec=spec, object_factory=dart_cfg)
    box = variant.placement("destination").pos
    center = (box[0]-.10, box[1], variant.surface_z+.44)
    cfg.dart = {"grip_geometry": "flat_barrel_v1", "center": center, "size": (.04, .50, .50), "tip_length": .12,
                "inertia_ratio": INERTIA[2]/INERTIA[0], "hit_radius": .16,
                "max_axis_angle_deg": 15., "max_velocity_angle_deg": 15.,
                "max_launch_spin": 3., "minimum_speed": 1., "capture_tolerance": .006,
                "capture_dwell": .15}
    cfg.scene.destination = fixed_cuboid("DartBoard", (center[0]+.02, *center[1:]),
                                         cfg.dart["size"], (.12, .18, .14))
    cfg.scene.destination.spawn.activate_contact_sensors = True
    for name in ("box_left", "box_right", "box_front", "box_back"):
        setattr(cfg.scene, name, None)
    # Concentric thin visual disks on the front, with no collision bodies.
    for name, radius, color, dx in (("outer_ring", .22, (.85,.85,.75), -.0003),
                                  ("middle_ring", .16, (.7,.04,.03), -.0006),
                                  ("inner_ring", .10, (.85,.85,.75), -.0009),
                                  ("bullseye", .035, (.7,.04,.03), -.0012)):
        from isaaclab.assets import AssetBaseCfg
        setattr(cfg.scene, name, AssetBaseCfg(prim_path="{ENV_REGEX_NS}/"+name,
            spawn=sim.CylinderCfg(radius=radius, height=.0002, axis="X",
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=color)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(center[0]+dx, *center[1:]))))
    cfg.scene.board_stand = fixed_cuboid("BoardStand", (center[0]+.035, center[1], variant.surface_z+.15),
                                          (.07, .08, .30), (.15,.15,.15))
    cfg.scene.dart_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Object", update_period=0.,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/DartBoard"], track_contact_points=True,
        max_contact_data_count_per_prim=64)
    cfg.destination_box = DestinationBox(center=center, size=cfg.dart["size"])
    cfg.containment_center_only = False
    cfg.collision_prims = ("destination", "work_surface", "board_stand")
    pos = cfg.scene.manipulated_object.init_state.pos
    # Narrow end supports leave the central barrel clear for a downward grasp.
    for name, dx in (("dart_rest_front", .065), ("dart_rest_back", -.065)):
        setattr(cfg.scene, name, fixed_cuboid(name, (pos[0]+dx, pos[1], variant.surface_z+.038),
                                               (.015, .05, .076), (.15,.18,.2)))
    cfg.pickup_vertical_clearance = .045
    cfg.pickup_support_prims = ("dart_rest_front", "dart_rest_back")
    cfg.collision_prims += cfg.pickup_support_prims
    # Actual collision vertices for lift checks instead of a cylinder envelope
    # that fills the empty space between the thin shaft and barrel/fins.
    cfg.object_support_vertices = tuple((x,y,z) for r,z in
        ((.004,-.12),(.004,.09),(.012,-.05),(.012,.05),(.007,.08),(0.,.12),(.025,-.1125),(.025,-.0775))
        for x,y in ((r,0),(-r,0),(0,r),(0,-r)))
    cfg.object_support_vertices += tuple((x,y,z) for x in (-.012,.012)
                                         for y in (-.012,.012) for z in (-.05,.05))
    cfg.criteria = replace(cfg.criteria, containment_s=10.)
    cfg.rewards.task_context.func = DartThrowContext
    arm = cfg.scene.robot.actuators["arm"]
    # Dedicated simulation setting for a directional dart release. The inherited
    # bin task's proximal joint speed cap is too low for this short, flat flight.
    arm.velocity_limit_sim = {k: 1.5*math.pi if k in ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint") else v
                              for k,v in arm.velocity_limit_sim.items()}
    arm.stiffness = {k: v*(4 if k.startswith("wrist_") else 1) for k,v in arm.stiffness.items()}
    arm.damping = {k: v*(2 if k.startswith("wrist_") else 1) for k,v in arm.damping.items()}
    return cfg


TASK_IDS = register_scene_variants(suite="Inertial", task="ThrowDartRobocasa",
    cfg_factory=throw_dart_env_cfg, variants=throw_object_robocasa_task_variants(), randomize=False,
    entry_point="ExtrinsicDexterity.suites.irregular_object.static_destination.throw_dart.env:DartThrowEnv")
