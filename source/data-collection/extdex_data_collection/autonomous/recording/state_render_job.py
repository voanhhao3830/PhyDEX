"""RTX images from recorded poses, retaining original physical measurements."""
import json
import os
from pathlib import Path


def launch_app(rendering_gpu):
    from isaaclab.app import AppLauncher
    from extdex_data_collection.autonomous.runtime.resources import KIT_CPU_ARGS
    kit_args = KIT_CPU_ARGS + f' --/renderer/activeGpu={rendering_gpu}'
    runtime = Path(os.environ['EXTDEX_KIT_RUNTIME'])
    for token in ('cache', 'data', 'logs'):
        kit_args += f' --/app/tokens/{token}={runtime/token}'
    app = AppLauncher(headless=True, device='cuda:0', enable_cameras=True,
                      multi_gpu=False, kit_args=kit_args).app
    return app


def render_episode(args):
    import h5py
    import numpy as np
    with h5py.File(args.dataset_file) as source:
        metadata = json.loads(source['data'].attrs['env_args'])
        episode = source['data'][args.episode]
        success = bool(episode.attrs['success'])
        if not success and not getattr(args, 'allow_failed', False):
            raise ValueError('Select a recorded successful episode')
        steps = len(episode['actions'])
        def load(group):
            return {k: load(v) if isinstance(v, h5py.Group) else np.asarray(v) for k, v in group.items()}
        data = load(episode) if args.export_lerobot else None
        states = data['states'] if data is not None else load(episode['states'])
    dt = metadata['autonomous']['step_dt']
    stride = round(1/(dt*args.fps))
    if stride < 1 or not np.isclose(stride*dt*args.fps, 1):
        raise ValueError('FPS must divide the recorded physics rate')
    args.output_dir.mkdir(parents=True, exist_ok=False)

    env = None
    writers = {}
    exporter = None
    try:
        import gymnasium as gym
        import torch
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw
        from dataclasses import replace, asdict
        from types import SimpleNamespace
        from extdex_data_collection.autonomous.recording.state_render import pre_action_state
        from extdex_data_collection.utils.paths import add_project_paths
        add_project_paths()
        import ExtrinsicDexterity
        from extdex_data_collection.autonomous.collection.collect import configure_environment
        from extdex_data_collection.autonomous.config import CollectionConfig
        from extdex_data_collection.autonomous.sensors.cameras import configure_capture, configure_cameras
        config = CollectionConfig.from_dict(metadata['autonomous']['config'])
        config = replace(config, capture_profile='training', export_lerobot=True,
                         record_front_camera=False, camera_sync_render_only=True,
                         save_thumbnails=getattr(args, 'save_thumbnails', False))
        height, width = getattr(args, 'height', None), getattr(args, 'width', None)
        if height is not None or width is not None:
            if height is None or width is None or height <= 0 or width <= 0:
                raise ValueError('Preview height and width must both be positive')
            config = replace(config, record_image_height=height, record_image_width=width)
        if args.export_lerobot and args.fps != config.lerobot_hz:
            raise ValueError('LeRobot rendering FPS must equal the recorded lerobot_hz')
        # Reconstruct the selected catalog destination and its sampled placement,
        # then restore recorded body properties/poses below. A bare task config
        # would render the default destination instead of the recorded one.
        config = replace(config, task=metadata['env_name'])
        cfg, config = configure_environment(config, 'cuda:0')
        configure_capture(cfg, config, perception=False)
        env = gym.make(metadata['env_name'], cfg=cfg).unwrapped
        configure_cameras(env)
        deferred_camera_seed = None
        if metadata['autonomous']['config'].get('capture_profile') == 'physics' and config.camera_randomization:
            # A100 physics capture has no sensors. Sample each episode's camera
            # appearance reproducibly here; replay restores the physical states.
            import hashlib
            deferred_camera_seed = int.from_bytes(hashlib.sha256(
                f'{config.seed}:{args.episode}:cameras'.encode()).digest()[:4], 'little')
            torch.manual_seed(deferred_camera_seed)
        env.reset()
        if args.export_lerobot:
            # Root-pose setters use each body's CoM frame; preserve the original
            # properties even though this path never advances physics.
            properties = data['autonomous']['initial_checkpoint']['properties']
            for name, fields in properties.items():
                view = env.scene[name].root_physx_view
                for field in ('masses', 'inertias', 'coms', 'material_properties'):
                    values = getattr(view, f'get_{field}')().cpu().clone()
                    values[0] = torch.as_tensor(fields[field][0], dtype=values.dtype)
                    getattr(view, f'set_{field}')(values, torch.tensor([0], dtype=torch.int32))
        cameras = {view: env.scene[name] for view, name in cfg.camera_views.items()
                   if view in ('left', 'right', 'wrist')}
        streams = {view: {key: [] for key in ('rgb', 'intrinsics', 'position', 'quaternion_ros', 'timestamps')}
                   for view in cameras}
        for view in (*cameras, 'multiview'):
            writers[view] = imageio.get_writer(str(args.output_dir/f'{view}.mp4'),
                                              fps=args.fps, codec='libx264', quality=8, macro_block_size=1)
        def sample(tree, index):
            return {k: sample(v, index) if isinstance(v, dict) else
                    torch.as_tensor(v[index], device=env.device).unsqueeze(0) for k, v in tree.items()}
        indices = list(range(0, steps, stride))
        if not args.export_lerobot and indices[-1] != steps-1:
            indices.append(steps-1)
        def batch(tree):
            return {k: batch(v) if isinstance(v, dict) else
                    torch.as_tensor(v, device=env.device).unsqueeze(0) for k, v in tree.items()}
        for frame, index in enumerate(indices):
            pose = batch(pre_action_state(data, index)) if args.export_lerobot else sample(states, index)
            env.scene.reset_to(pose, is_relative=True)
            env.sim.forward()
            # Refresh RTX buffers after pose teleportation. No physics step occurs.
            for _ in range(6 if frame == 0 else 2):
                env.sim.render()
            images = []
            for view, camera in cameras.items():
                camera.update(1/args.fps, force_recompute=True)
                rgb = camera.data.output['rgb'][0, ..., :3].cpu().numpy().astype(np.uint8)
                if args.export_lerobot:
                    stream = streams[view]
                    stream['rgb'].append(rgb.copy())
                    stream['intrinsics'].append(camera.data.intrinsic_matrices[0].cpu().numpy().copy())
                    stream['position'].append((camera.data.pos_w[0]-env.scene.env_origins[0]).cpu().numpy().copy())
                    stream['quaternion_ros'].append(camera.data.quat_w_ros[0].cpu().numpy().copy())
                    stream['timestamps'].append(index*dt)
                writers[view].append_data(rgb)
                picture = Image.fromarray(rgb)
                draw = ImageDraw.Draw(picture)
                draw.rectangle((0, 0, picture.width, 25), fill='black')
                outcome = 'success' if success else 'failed attempt'
                draw.text((8, 6), f'{view.upper()} | {outcome} | {index*dt:.2f}s', fill='white')
                images.append(np.asarray(picture))
            writers['multiview'].append_data(np.concatenate(images, axis=1))
            if config.save_thumbnails and frame in (0, len(indices)//2, len(indices)-1):
                Image.fromarray(np.concatenate(images, axis=1)).save(args.output_dir/f'frame_{frame:04d}.jpg')
            if frame % 30 == 0:
                print(f'Rendered {frame+1}/{len(indices)} frames', flush=True)
        # Failed-attempt previews retain their outcome and produce videos only.
        # The LeRobot exporter intentionally skips failures and creates no dataset.
        if args.export_lerobot and success:
            from copy import deepcopy
            from extdex_data_collection.autonomous.recording.lerobot_export import AutonomousLeRobotExporter
            export_metadata = deepcopy(metadata['autonomous'])
            provenance = dict(dataset=str(Path(args.dataset_file).resolve()), episode=args.episode,
                              mode='recorded_state_render', observation_timing='pre-action',
                              deferred_camera_seed=deferred_camera_seed,
                              physics_resimulated=False, actions_and_wrenches='original recorded samples')
            export_metadata.update(config=asdict(config),
                camera_views={view: cfg.camera_views[view] for view in cameras},
                image_render_source=provenance)
            data['sensors'] = {'views': {view: {key: np.asarray(value) for key, value in stream.items()}
                                       for view, stream in streams.items()}}
            exporter = AutonomousLeRobotExporter(args.output_dir/'lerobot', export_metadata)
            exporter.write_episode(SimpleNamespace(data=data, success=success), args.episode)
            (args.output_dir/'lerobot/meta/source_metadata.json').write_text(json.dumps(metadata, indent=2))
        (args.output_dir/'render_summary.json').write_text(json.dumps(dict(
            source_dataset=str(Path(args.dataset_file).resolve()), source_episode=args.episode,
            recorded_success=success, task=metadata['env_name'], fps=args.fps, frames=len(indices),
            mode='recorded state playback; no physics resimulation', source_step_dt=dt,
            observation_timing='pre-action' if args.export_lerobot else 'post-action',
            source_frames=indices), indent=2))
    finally:
        if exporter is not None:
            exporter.close()
        for writer in writers.values():
            writer.close()
        from extdex_data_collection.autonomous.collection.persistent import reset_stage
        reset_stage(env)
