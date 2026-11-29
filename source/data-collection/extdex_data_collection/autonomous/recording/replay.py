"""Restore autonomous episode properties and replay the actual action stream."""
import argparse
import json
from pathlib import Path


def restore_episode(env, context, episode):
    """Restore saved physical parameters before executing any recorded command."""
    import h5py
    import numpy as np
    import torch
    from extdex_data_collection.autonomous.recording.checkpoint import ThrowCheckpoint, slice_tree

    def load(group):
        return {k: load(v) if isinstance(v, h5py.Group) else torch.as_tensor(np.array(v), device=env.device)
                for k, v in group.items()}

    if "initial_checkpoint" in episode["autonomous"]:
        ThrowCheckpoint(slice_tree(load(episode["autonomous/initial_checkpoint"]), 0)).restore(env, context)
    else:
        initial = load(episode["initial_state"])
        obj = context.object
        ids = torch.tensor([0], dtype=torch.int32)
        for field, getter, setter in (
                ("mass", "get_masses", "set_masses"), ("inertia", "get_inertias", "set_inertias"),
                ("com", "get_coms", "set_coms")):
            values = getattr(obj.root_physx_view, getter)().cpu().clone()
            values[0] = torch.as_tensor(np.array(episode["autonomous"][field][0]), dtype=values.dtype)
            getattr(obj.root_physx_view, setter)(values, ids)
        env.reset_to(initial, env_ids=torch.tensor([0], device=env.device), is_relative=True)
        if "fluid" in episode["autonomous"]:
            env.fluid_payload.restore(slice_tree(load(episode["autonomous/fluid/initial_state"]), 0))
    if "throw_checkpoint" in episode["autonomous"]:
        return (ThrowCheckpoint(slice_tree(load(episode["autonomous/throw_checkpoint"]), 0)),
                int(episode["autonomous/checkpoint_step"][0]))
    return None, -1


def execute_episode(env, context, episode, *, recorder=None, validate_states=False, checkpoint=None,
                    checkpoint_step=-1):
    """Record observations from this replay, on the same side of each step as collection."""
    import torch
    max_state_error = 0.0
    phases = episode["autonomous"].get("phase")
    for step, action in enumerate(episode["actions"]):
        if checkpoint is not None and step == checkpoint_step:
            checkpoint.restore(env, context)
            if recorder is not None:
                recorder.reset_wrench_history()
        command = torch.as_tensor(action, device=env.device)
        if recorder is not None:
            recorder.before(command, int(phases[step]) if phases is not None else -1)
        env.step(command[None])
        if recorder is not None:
            recorder.after()
        if validate_states:
            max_state_error = max(max_state_error, state_error(
                env.scene.get_state(is_relative=True), episode["states"], step))
            if "fluid" in episode["autonomous"]:
                fluid_state = {name: value.unsqueeze(0) for name, value in env.fluid_payload.state().items()}
                max_state_error = max(max_state_error, state_error(
                    fluid_state, episode["autonomous/fluid/states"], step))
    return max_state_error


def state_error(actual, recorded_group, step):
    """Compare a batched scene sample, ignoring empty categories omitted by EpisodeData."""
    import numpy as np
    import torch
    errors = []
    for name, value in actual.items():
        if isinstance(value, dict):
            if value:
                errors.append(state_error(value, recorded_group[name], step))
        else:
            expected = torch.as_tensor(np.array(recorded_group[name][step]), device=value.device)
            errors.append(float((value[0]-expected).abs().max()))
    return max(errors, default=0.0)


def same_target_geometry(configured, recorded):
    """Scoring-mode changes are explicit replay options, not geometry changes."""
    return json.loads(json.dumps({k:v for k,v in configured.items() if k != 'success_mode'})) == {
        k:v for k,v in recorded.items() if k != 'success_mode'}


def main():
    from extdex_data_collection.autonomous.runtime.resources import KIT_CPU_ARGS, limit_cpu_usage
    limit_cpu_usage()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_file", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--episode", default="demo_0")
    selection.add_argument("--episodes", nargs="+", help="Replay selected episode names")
    parser.add_argument("--container-success-mode", choices=("strict", "center_overlap"),
                        help="Replay recorded actions using this container scoring rule")
    selection.add_argument("--all", action="store_true", help="Replay and export every recorded episode")
    parser.add_argument("--output_dir", help="New directory for replay HDF5 and LeRobot; defaults to a timestamped replay directory")
    parser.add_argument("--no_lerobot", action="store_true", help="Replay without cameras or dataset export")
    parser.add_argument("--lerobot_hz", type=int, help="Training rows/video FPS; must divide physics rate")
    parser.add_argument("--task_prompt", help="Override the recorded natural-language task instruction")
    parser.add_argument("--ft_window_s", type=float, help="Causal F/T history duration; defaults to recorded setting or 2 seconds")
    parser.add_argument("--ft_body_names", nargs="+", help="Exact robot body names for six-axis joint wrenches")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate_states", action="store_true")
    args = parser.parse_args()
    import h5py
    with h5py.File(args.dataset_file, "r") as file:
        metadata = json.loads(file["data"].attrs["env_args"])
        episodes = sorted(file["data"], key=lambda name: (len(name), name)) if args.all else (args.episodes or [args.episode])
        if not episodes:
            parser.error("The source dataset contains no episodes")
        for name in episodes:
            if name not in file["data"]:
                parser.error(f"No episode {name} in {args.dataset_file}")
    from extdex_data_collection.autonomous.config import CollectionConfig
    from dataclasses import replace
    from datetime import datetime
    config = CollectionConfig.from_dict(metadata["autonomous"]["config"])
    config = replace(config, task=metadata["env_name"], export_lerobot=not args.no_lerobot,
        capture_profile='training' if config.capture_profile == 'physics' and not args.no_lerobot else config.capture_profile, **{
        key: getattr(args, key) for key in ("task_prompt", "ft_window_s", "ft_body_names", "lerobot_hz", "container_success_mode")
        if getattr(args, key) is not None})
    output = Path(args.output_dir) if args.output_dir else (
        Path(args.dataset_file).parent/"replay"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    config = replace(config, output_dir=str(output), num_episodes=len(episodes))
    if config.export_lerobot and output.exists():
        parser.error(f"Refusing existing output directory: {output}")
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=args.headless, device=args.device, enable_cameras=config.export_lerobot,
                      kit_args=KIT_CPU_ARGS).app
    limit_cpu_usage()
    env = None
    writer = None
    code = 1
    try:
        import torch
        import gymnasium as gym
        from extdex_data_collection.utils.paths import add_project_paths
        add_project_paths()
        import ExtrinsicDexterity  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg
        cfg = parse_env_cfg(metadata["env_name"], device=args.device, num_envs=1)
        if "target_motion" in metadata["autonomous"]:
            motion = metadata["autonomous"]["target_motion"]
            if not hasattr(cfg, "target_motion"):
                raise ValueError("Recorded moving target requires a moving-target task")
            cfg.target_motion = {key: motion[key] for key in ("amplitude", "period", "phase")}
        if "dart" in metadata["autonomous"]:
            if not hasattr(cfg, "dart") or json.dumps(cfg.dart,sort_keys=True) != json.dumps(metadata["autonomous"]["dart"],sort_keys=True):
                raise ValueError("Recorded dart geometry/settings differ from this task version")
        cfg.seed = config.seed
        if config.destination_count > 1:
            from extdex_data_collection.autonomous.collection.collect import configure_environment
            cfg, config = configure_environment(config, args.device, num_envs=1)
        if config.target_asset_id is not None:
            if config.destination_count == 1:
                from ExtrinsicDexterity.suites.uniform_object.static_destination.throw_object.catalog_target import configure_catalog_target
                configure_catalog_target(cfg, config.target_asset_id, source_sphere_diameter=config.source_sphere_diameter,
                                         container_success_mode=config.container_success_mode)
            recorded_target = metadata['autonomous'].get('target_goal')
            if recorded_target is None or not same_target_geometry(cfg.target_goal, recorded_target):
                raise ValueError(f'Recorded target geometry differs from configured target: configured={cfg.target_goal!r}, recorded={recorded_target!r}')
            cfg.episode_task = dict(metadata['autonomous']['episode_task'])
            cfg.episode_task.update(container_success_mode=config.container_success_mode,
                scoring_version='target_geometry_v4_center_overlap' if config.container_success_mode == 'center_overlap' else 'target_geometry_v3_projected_rectangle')
        if "aperture" in metadata["autonomous"]:
            if not hasattr(cfg, "aperture"):
                raise ValueError("Recorded aperture requires a timed-aperture task")
            from ExtrinsicDexterity.suites.uniform_object.dynamic_destination.throw_timed_aperture.throw_timed_aperture_env_cfg import configure_panels
            cfg.aperture = dict(metadata["autonomous"]["aperture"])
            configure_panels(cfg)
        if "throw_wall" in metadata["autonomous"]:
            recorded_wall = metadata["autonomous"]["throw_wall"]
            if not hasattr(cfg, "throw_wall"):
                raise ValueError("Recorded wall obstacle requires an over-wall task")
            cfg.throw_wall = {key: recorded_wall[key] for key in
                             ("asset_name", "clearance", "launch_margin", "minimum_upward_speed")}
            wall = getattr(cfg.scene, cfg.throw_wall["asset_name"])
            wall.init_state.pos = tuple(recorded_wall["center"])
            wall.spawn.size = tuple(recorded_wall["size"])
        cfg.terminations = {}
        from extdex_data_collection.autonomous.sensors.cameras import (
            disable_cameras, configure_cameras, configure_capture,
        )
        if not config.export_lerobot:
            disable_cameras(cfg)
        else:
            configure_capture(cfg, config)
        env = gym.make(metadata["env_name"], cfg=cfg).unwrapped
        if getattr(cfg, 'target_goal', {}).get('physics') == 'particle_cloth':
            from extdex_data_collection.autonomous.objects.target_cloth import TargetCloth
            env.target_cloth = TargetCloth(env)
        if config.export_lerobot:
            configure_cameras(env)
        env.reset()
        context = env.reward_manager.get_term_cfg("task_context").func
        recorded = metadata["autonomous"]
        from dataclasses import asdict
        import math
        if recorded["schema_version"] != 1 or recorded["action_schema"] != context.action_schema:
            raise ValueError("Incompatible autonomous dataset/action schema")
        if not math.isclose(recorded["step_dt"], env.step_dt, abs_tol=1e-12):
            raise ValueError("Replay timestep differs from collection")
        if json.loads(json.dumps(asdict(context.spec))) != recorded["object_spec"]:
            raise ValueError("Replay object geometry/properties differ from collection")
        if asdict(cfg.criteria) != recorded["criteria"] or cfg.scene.robot.spawn.usd_path != recorded["robot_asset"]:
            raise ValueError("Replay task criteria or robot asset differs from collection")
        if config.export_lerobot:
            from extdex_data_collection.autonomous.recording.recording import create_writer, AttemptRecorder
            output.mkdir(parents=True, exist_ok=False)
            writer = create_writer(output/"dataset.hdf5", config, env, context, replay_source={
                "dataset": str(Path(args.dataset_file).resolve()), "episodes": episodes})
        successes = []
        results = []
        with h5py.File(args.dataset_file, "r") as file:
            for source_index, name in enumerate(episodes):
                episode = file["data"][name]
                checkpoint, checkpoint_step = restore_episode(env, context, episode)
                recorder = None
                if writer is not None:
                    from extdex_data_collection.autonomous.recording.checkpoint import ThrowCheckpoint
                    recorder = AttemptRecorder(env, context, int(episode["autonomous/condition_id"][0]),
                                               int(episode["autonomous/attempt_id"][0]),
                                               int(episode.attrs.get("seed", config.seed)),
                                               record_depth=config.capture_profile == "full")
                    if 'autonomous/compound_randomization_json_utf8' in episode:
                        recorder.episode.add('autonomous/compound_randomization_json_utf8', torch.tensor(
                            episode['autonomous/compound_randomization_json_utf8'][0], dtype=torch.uint8))
                    ThrowCheckpoint.capture(env, context).record_initial(recorder, 0.0)
                    recorder.episode.add("autonomous/replay_source_index", torch.tensor(source_index))
                    if checkpoint is not None:
                        recorder.episode.add("autonomous/throw_checkpoint", checkpoint.data)
                        recorder.episode.add("autonomous/checkpoint_step", torch.tensor(checkpoint_step))
                max_state_error = execute_episode(env, context, episode, recorder=recorder,
                    validate_states=args.validate_states, checkpoint=checkpoint, checkpoint_step=checkpoint_step)
                success = bool(context.success[0])
                if writer is not None:
                    writer.write_episode(recorder.finish(success))
                successes.append(success)
                from extdex_data_collection.autonomous.objects.payload import payload_mass
                result = {"episode": name, "success": success, "status": context.status(),
                                  "recorded_success": bool(episode.attrs["success"]),
                                  "mass_kg": payload_mass(context),
                                  "max_state_error": max_state_error if args.validate_states else None,
                                  "output_dir": str(output) if writer is not None else None}
                results.append(result)
                print(json.dumps(result), flush=True)
        output.mkdir(parents=True, exist_ok=True)
        (output/'replay_summary.json').write_text(json.dumps({
            'source_dataset': str(Path(args.dataset_file).resolve()),
            'container_success_mode': config.container_success_mode, 'results': results}, indent=2))
        code = 0 if all(successes) else 1
        return code
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
        from extdex_data_collection.autonomous.runtime.lifecycle import close_application
        close_application(app, code)


if __name__ == "__main__":
    raise SystemExit(main())
