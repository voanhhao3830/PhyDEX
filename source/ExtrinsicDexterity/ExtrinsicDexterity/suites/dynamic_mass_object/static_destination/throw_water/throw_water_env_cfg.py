"""Throw a transparent sealed container with freely sloshing water."""
from pathlib import Path
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg
from .....envs.randomization import apply_domain_randomization
from .....utils.registration import register_scene_variants
from ....uniform_object.static_destination.throw_object.progress import ObjectSpec
from ....uniform_object.static_destination.throw_object_robocasa.throw_object_robocasa_env_cfg import throw_object_robocasa_env_cfg, BOTTLE_ROT
from .asset import SIZE, SHELL_MASS, WATER_MASS, PARTICLE_MASS, initial_points
from .scenes import throw_water_task_variants


def spawn_container(prim_path, cfg, translation=None, orientation=None):
    import carb
    import omni.physx.bindings._physx as bindings
    from isaacsim.core.simulation_manager import SimulationManager
    SimulationManager.enable_fabric(False)
    SimulationManager.set_broadphase_type('GPU')
    SimulationManager.enable_gpu_dynamics(flag=True)
    settings = carb.settings.get_settings()
    settings.set('/physics/cudaDevice', int(cfg.fluid_device.split(':')[-1]))
    settings.set(bindings.SETTING_SUPPRESS_READBACK, False)
    settings.set(bindings.SETTING_UPDATE_TO_USD, True)
    settings.set(bindings.SETTING_UPDATE_PARTICLES_TO_USD, True)
    settings.set(bindings.SETTING_UPDATE_VELOCITIES_TO_USD, True)
    # PhysX generates isosurface vertices in world axes. Keep the system's
    # ancestor transforms at identity so the surface is not translated twice.
    from pxr import Gf, UsdGeom, Vt
    root = sim.spawn_from_usd(prim_path.rsplit('/', 1)[0], cfg)
    position = Gf.Vec3d(*(translation or (0., 0., 0.)))
    quat = orientation or (1., 0., 0., 0.)
    rotation = Gf.Quatd(quat[0], Gf.Vec3d(*quat[1:]))
    shell = UsdGeom.Xform(root.GetChild('Shell'))
    shell.GetPrim().GetAttribute('xformOp:translate').Set(position)
    shell.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation)
    points = UsdGeom.Points(root.GetChild('Water'))
    points.GetPointsAttr().Set(Vt.Vec3fArray([
        Gf.Vec3f(rotation.Transform(Gf.Vec3d(*p)) + position) for p in initial_points()]))
    return shell.GetPrim()


def reset_water(env, env_ids):
    from .fluid import FluidPayload
    if env.num_envs != 1 or 'cuda' not in str(env.cfg.planning_device):
        raise ValueError('The PBD water task currently requires one CUDA environment.')
    if not hasattr(env, 'fluid_payload'):
        env.fluid_payload = FluidPayload(env, '/World/envs/env_0/WaterContainer/Water',
            PARTICLE_MASS, initial_points())
    env.fluid_payload.reset()


def throw_water_env_cfg(variant):
    spec = ObjectSpec(shape='cuboid', size=SIZE, mass=SHELL_MASS+WATER_MASS)
    def object_cfg(spec, position):
        return RigidObjectCfg(prim_path='{ENV_REGEX_NS}/WaterContainer/Shell',
            spawn=sim.UsdFileCfg(func=spawn_container,
                usd_path=str(Path(__file__).with_name('water_container.usda'))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=BOTTLE_ROT))
    cfg = throw_object_robocasa_env_cfg(variant, object_spec=spec, object_factory=object_cfg)
    cfg.scene.replicate_physics = False
    cfg.sim.use_fabric = False  # Particle state and isosurface use PhysX's USD updates.
    cfg.sim.dt = 1/480
    cfg.decimation = 1  # Grasp/contact checks must run at every physics step.
    cfg.sim.render_interval = 16
    cfg.scene.object_contact.prim_path = '{ENV_REGEX_NS}/WaterContainer/Shell'
    cfg.scene.object_contact.env_prim_path = '/World/envs/env_.*'
    cfg.fluid_payload_enabled = True
    cfg.payload_body_names = ('manipulated_object',)
    cfg.grasp_local_z_min = -.025
    arm = cfg.scene.robot.actuators['arm']
    arm.stiffness = {k: v*(4 if k.startswith('wrist_') else 1) for k,v in arm.stiffness.items()}
    arm.damping = {k: v*(2 if k.startswith('wrist_') else 1) for k,v in arm.damping.items()}
    apply_domain_randomization(cfg)
    for kind in ('object', 'mass', 'com'):
        name = f'dr_{kind}_manipulated_object'
        if hasattr(cfg.events, name):
            setattr(cfg.events, name, None)
    cfg.events.reset_water = EventTermCfg(func=reset_water, mode='reset')
    return cfg


TASK_IDS = register_scene_variants(suite='Inertial', task='ThrowWaterRobocasa',
    cfg_factory=throw_water_env_cfg, variants=throw_water_task_variants(), randomize=False,
    entry_point='ExtrinsicDexterity.suites.dynamic_mass_object.static_destination.throw_water.env:WaterThrowEnv')
