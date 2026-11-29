"""Camera discovery and PhysX-driven wrist rendering for autonomous collection."""

from extdex_data_collection.autonomous.config import command_interval
from extdex_data_collection.autonomous.runtime.profiling import stage


def sample_unused_camera_pose(env, env_ids, sensor_name, position_range_m, fov_range_deg):
    """Preserve the camera event's RNG draws without creating a render sensor.

    The task's randomize_camera_pose samples float32 position and FOV offsets
    before later robot reset events. Skipping its draws changes the physical
    starting state for the same seed when selecting fewer training views.
    """
    import torch
    count = env.num_envs if env_ids is None else len(env_ids)
    if not count:
        return
    if position_range_m > 0:
        torch.empty((count, 3), device=env.device, dtype=torch.float32).uniform_(
            -position_range_m, position_range_m)
    if fov_range_deg > 0:
        torch.empty(count, device=env.device, dtype=torch.float32).uniform_(
            -fov_range_deg, fov_range_deg)


def configure_capture(cfg, config, *, perception=True):
    """Configure native render resolution and retain only required camera sensors."""
    cfg.camera_sync_render_only = config.camera_sync_render_only
    cfg.record_front_camera = config.record_front_camera
    if config.capture_profile == 'physics':
        disable_cameras(cfg)
        cfg.camera_views = {}
        cfg.camera_mounts = {}
        cfg.record_front_camera = False
        return
    if config.record_image_height is not None:
        for view, name in cfg.camera_views.items():
            if view != 'front' or config.record_front_camera:
                camera = getattr(cfg.scene, name)
                camera.height = config.record_image_height
                camera.width = config.record_image_width
    if config.capture_profile == "full":
        return
    views = cfg.camera_views
    needed = ['left', 'right', 'wrist']
    if config.record_front_camera or (perception and config.grasp_observation == 'depth'):
        needed.insert(0, 'front')
    if not set(needed).issubset(views):
        raise ValueError(f'Training capture requires views: {needed}')
    interval = command_interval(cfg.sim.dt, config.lerobot_hz)
    retained = {view: views[view] for view in needed}
    removed = set(views.values()) - set(retained.values())
    for name in removed:
        setattr(cfg.scene, name, None)
    for name, term in vars(cfg.events).items():
        if getattr(term, "params", {}).get("sensor_name") in removed:
            if getattr(getattr(term, "func", None), "__name__", None) == "randomize_camera_pose":
                term.func = sample_unused_camera_pose
            else:
                setattr(cfg.events, name, None)
    cfg.camera_views = retained
    for view, name in retained.items():
        camera = getattr(cfg.scene, name)
        if getattr(config, 'record_tiled_cameras', False):
            from dataclasses import fields
            from isaaclab.sensors import CameraCfg, TiledCameraCfg
            camera = TiledCameraCfg(**{field.name: getattr(camera, field.name)
                                      for field in fields(CameraCfg) if field.name != 'class_type'})
            setattr(cfg.scene, name, camera)
        # SensorBase accumulates float32 time. Put its due-time threshold
        # between physics ticks so roundoff cannot delay a capture by one tick.
        # Rendering and actual captures still occur every `interval` ticks.
        camera.update_period = (interval - .5) * cfg.sim.dt
        # Grasp detection still projects depth from the front camera.
        camera.data_types = (["rgb", "distance_to_image_plane"] if config.record_front_camera
                             else ["distance_to_image_plane"]) if view == "front" else ["rgb"]
    cfg.sim.render_interval = interval
    recorded = [view for view in retained if view != "front" or config.record_front_camera]
    front_channels = getattr(cfg.scene, retained['front']).data_types if 'front' in retained else []
    print(f"Camera capture: recorded_views={recorded}, front_channels={front_channels}, "
          f"mount_sync={'render' if config.camera_sync_render_only else 'physics'}, "
          f"tiled={getattr(config, 'record_tiled_cameras', False)}", flush=True)


def camera_views(env, context):
    views = getattr(env.cfg, "camera_views", {"front": context.camera_name})
    return {view: sensor for view, sensor in views.items()
            if view != "front" or getattr(env.cfg, "record_front_camera", True)}


def disable_cameras(cfg):
    """Remove every render sensor and its reset randomizer for camera-free tools."""
    from isaaclab.sensors import CameraCfg
    names = {name for name, value in vars(cfg.scene).items() if isinstance(value, CameraCfg)}
    for name in names:
        setattr(cfg.scene, name, None)
    for name, term in vars(cfg.events).items():
        if getattr(term, "params", {}).get("sensor_name") in names:
            setattr(cfg.events, name, None)


class MountedCameras:
    """Compose calibrated mounts with live link transforms before RTX rendering.

    Standalone USD camera prims avoid stale Fabric transforms below the robot.
    Their recorded extrinsics use the same pose authored for the renderer.
    """

    def __init__(self, env):
        import torch
        from isaaclab.utils.math import combine_frame_transforms, convert_camera_frame_orientation_convention
        from pxr import Gf
        self.env, self.robot = env, env.scene["robot"]
        self.combine, self.convert, self.Gf = combine_frame_transforms, convert_camera_frame_orientation_convention, Gf
        self.mounts = []
        for name, mount in getattr(env.cfg, "camera_mounts", {}).items():
            if name not in env.scene.sensors:
                continue
            sensor = env.scene[name]
            sensor.cfg.update_latest_camera_pose = False  # Fabric poses are not authoritative here.
            body = self.robot.find_bodies(mount["body_name"])[0][0]
            pos = torch.tensor(mount["pos"], device=env.device).expand(env.num_envs, -1)
            quat = torch.tensor(mount["rot"], device=env.device).expand(env.num_envs, -1)
            attrs = [(prim.GetPrim().GetAttribute("xformOp:translate"),
                      prim.GetPrim().GetAttribute("xformOp:orient")) for prim in sensor._sensor_prims]
            self.mounts.append((sensor, body, pos, quat, attrs))
        self._original_render = None
        self.sync_calls = 0
        self._install_sync()

    def _install_sync(self):
        if self.mounts:
            if getattr(self.env.cfg, "camera_sync_render_only", False):
                # Render events arrive too late to affect the current image.
                # Include explicit renders and reset renders, not just steps.
                from functools import wraps
                self._original_render = self.env.sim.render

                @wraps(self._original_render)
                def render_with_mounts(*args, **kwargs):
                    self.sync()
                    return self._original_render(*args, **kwargs)

                self.env.sim.render = render_with_mounts
            else:
                self.env.sim.add_physics_callback("autonomous_mounted_cameras", self.sync)
            self.sync()

    def close(self):
        if self._original_render is not None:
            self.env.sim.render = self._original_render
            self._original_render = None

    @stage("camera_mount_sync")
    def sync(self, _dt=None):
        if not self.mounts:
            return
        self.sync_calls += 1
        poses = self.robot.root_physx_view.get_link_transforms()
        for sensor, body, offset, orientation, attrs in self.mounts:
            pose = poses[:, body]
            position, quat = self.combine(pose[:, :3], pose[:, [6, 3, 4, 5]], offset, orientation)
            local = (position - self.env.scene.env_origins).detach().cpu().tolist()
            rotations = quat.detach().cpu().tolist()
            for (translate, orient), p, q in zip(attrs, local, rotations):
                t = self.Gf.Vec3d(*p)
                r = self.Gf.Quatd(q[0], self.Gf.Vec3d(*q[1:]))
                translate.Set(type(translate.Get())(t))
                orient.Set(type(orient.Get())(r))
            sensor._data.pos_w.copy_(position)
            sensor._data.quat_w_world.copy_(self.convert(quat, origin="opengl", target="world"))


def configure_cameras(env):
    if not hasattr(env, "_autonomous_cameras"):
        # Camera enables this in Isaac Lab, but TiledCamera currently omits it.
        # Mirror reset-time Fabric pose writes to USD so RTX and subsequent
        # transform refreshes retain the randomized fixed-camera positions.
        for sensor in env.scene.sensors.values():
            view = getattr(sensor, '_view', None)
            if hasattr(view, '_sync_usd_on_fabric_write'):
                view._sync_usd_on_fabric_write = True
        env._autonomous_cameras = MountedCameras(env)
    return env._autonomous_cameras


def sync_mounted_cameras(env):
    rig = getattr(env, "_autonomous_cameras", None)
    if rig is not None:
        rig.sync()
