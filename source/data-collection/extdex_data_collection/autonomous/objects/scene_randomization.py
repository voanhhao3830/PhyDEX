"""Explicit collection overrides for robot starts, fixed cameras, and lights."""
import random


def configure_scene_randomization(cfg, config):
    """Keep source physics independent and shared lighting stable across retries.

    Called after capture configuration so only retained cameras get events.
    Camera and arm events run for the reset environment IDs. Shared lights are
    sampled at configuration time, once per seeded GPU batch, never on a slot reset.
    """
    if not (config.robot_state_randomization or config.camera_randomization
            or config.lighting_randomization):
        return
    from ExtrinsicDexterity.envs.randomization import (
        DomainRandomizationCfg, GroupCfg, apply_domain_randomization,
    )
    # TiledCameraCfg conversion copies dataclass fields only, while mount labels
    # may be dynamic attributes. The mount registry remains authoritative.
    for name, mount in getattr(cfg, 'camera_mounts', {}).items():
        camera = getattr(cfg.scene, name, None)
        if camera is not None:
            camera.mount_body_name = mount['body_name']
    if config.camera_randomization and config.capture_profile != 'physics':
        # Flush the sampled USD/Fabric transforms before observations/metadata
        # are read for the new condition. No additional physics step is taken.
        cfg.num_rerenders_on_reset = max(1, getattr(cfg, 'num_rerenders_on_reset', 0))
    groups = DomainRandomizationCfg(
        enabled=True,
        camera=GroupCfg(enabled=config.camera_randomization, values={
            'position_range_m': config.camera_position_range_m,
            'fov_range_deg': config.camera_fov_range_deg}),
        robot=GroupCfg(enabled=config.robot_state_randomization, values={
            'joint_position_range_rad': config.robot_joint_position_range_rad,
            'joint_velocity_range_rad_s': 0.0}),
    )
    terms = apply_domain_randomization(cfg, groups)
    if config.robot_state_randomization:
        # Leave gripper/mimic joints at their authored reset state.
        context = cfg.rewards.task_context.func
        cfg.events.dr_robot_joints.params['asset_cfg'].joint_names = list(context.arm_joint_names)
    lights = {}
    if config.lighting_randomization:
        from isaaclab.sim import LightCfg
        rng = random.Random(config.seed)
        low, high = config.light_intensity_scale_range
        for name, entity in vars(cfg.scene).items():
            spawn = getattr(entity, 'spawn', None)
            if isinstance(spawn, LightCfg):
                nominal = float(spawn.intensity)
                scale = rng.uniform(low, high)
                # A job may reuse the scene's light spawn config; copy before editing.
                entity.spawn = spawn.replace(intensity=nominal * scale)
                lights[name] = dict(nominal_intensity=nominal, scale=scale,
                                    intensity=nominal * scale)
    cfg.episode_task = getattr(cfg, 'episode_task', {})
    cfg.episode_task['scene_randomization'] = dict(
        reset_terms=terms, robot_joint_position_range_rad=(
            config.robot_joint_position_range_rad if config.robot_state_randomization else 0.0),
        robot_joint_velocity_range_rad_s=0.0,
        camera_position_range_m=config.camera_position_range_m if config.camera_randomization else 0.0,
        camera_fov_range_deg=config.camera_fov_range_deg if config.camera_randomization else 0.0,
        lighting_scope='gpu_batch', lights=lights)
