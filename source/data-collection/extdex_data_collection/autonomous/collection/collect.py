"""Collect throws with manual, AnyGrasp, or GraspGenX grasps and physical optimization."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from extdex_data_collection.autonomous.config import CollectionConfig, dependencies


def configure_environment(config, device, num_envs=1):
    """Resolve assets, scoring, randomization and cameras for one collection job."""
    from isaaclab_tasks.utils import parse_env_cfg
    cfg = parse_env_cfg(config.task, device=device, num_envs=num_envs)
    cfg.seed = config.seed
    cfg.grasp_contact_mode = config.grasp_contact_mode
    if config.target_motion_amplitude_range_m is not None:
        import math
        import random
        if not hasattr(cfg, 'target_motion'):
            raise ValueError('Target motion ranges require a moving-target task')
        rng = random.Random(f'{config.seed}:target_motion')
        cfg.target_motion = dict(cfg.target_motion, amplitude=(0., rng.uniform(*config.target_motion_amplitude_range_m), 0.),
            period=rng.uniform(*config.target_motion_period_range_s), phase=rng.uniform(0., 2*math.pi))
    source_jitter = 0.
    if config.object_pose_randomization and (config.target_random_anchor or config.target_yaw_range_deg or config.distractor_count_range[1]):
        from ExtrinsicDexterity.envs.randomization import load_config
        source_jitter = float(load_config().target_object.values.get('position_range_m', .1))
    source_anchor = None
    if config.source_random_anchor and config.distractor_layout != "shared_pickup":
        from extdex_data_collection.autonomous.objects.scene_layout import sample_source_anchor
        if getattr(cfg, 'compound_object_name', None):
            raise ValueError('Random source anchors currently require a rigid catalog source')
        surface = getattr(cfg.scene, 'work_surface', None) or getattr(cfg.scene, 'table', None)
        if surface is None or not len(getattr(cfg, 'object_support_vertices', ())):
            raise ValueError('Random source anchors require source hull and counter geometry')
        initial = cfg.scene.manipulated_object.init_state
        source_anchor = sample_source_anchor(cfg.object_support_vertices, initial.pos, initial.rot,
            surface.init_state.pos, surface.spawn.size, surface.init_state.rot,
            cfg.scene.robot.init_state.pos, config.seed)
        initial.pos = tuple(source_anchor['anchor'])
    if getattr(cfg, "compound_object_name", None):
        if config.randomize_conditions:
            raise ValueError("Compound throws require randomize_conditions=False; use the compound reset randomization settings")
    if config.grasp_source == "cylinder":
        if getattr(cfg, "compound_object_name", None) != "tennis":
            raise ValueError("Centered cylinder grasps are calibrated for the tennis can only")
        cfg.grasp_tcp_offset = (0.0, 0.0018, 0.15)
    selection_report = None
    destination_choices = None
    if config.destination_count > 1:
        from extdex_data_collection.autonomous.objects.multiple_destinations import prepare_destinations
        destination_choices, selected = prepare_destinations(cfg, config)
        config = replace(config, target_asset_id=selected['asset_id'])
        selection_report = dict(selected_target=selected['asset_id'], seed=config.seed,
            sampling='distinct categories with goal rank independent of identity',
            eligible_targets=[p['asset_id'] for p in destination_choices])
        if config.destination_require_payload_fit:
            selection_report.update(payload_fit=cfg._destination_payload_fit,
                sampling='distinct categories; goal rank independent; instructed goal requires payload fit',
                eligible_targets=[asset for asset, row in cfg._destination_payload_fit['candidates'].items()
                                  if row['eligible']])
    pose_sampler = None
    if config.target_random_anchor or config.target_yaw_range_deg:
        from extdex_data_collection.autonomous.objects.target_spawn import propose_target_spawn
        pose_sampler = lambda target: propose_target_spawn(cfg, target, config.target_position_range_m,
            config.seed, random_anchor=config.target_random_anchor, yaw_range_deg=config.target_yaw_range_deg,
            source_jitter=source_jitter)
    if config.target_pool:
        from ExtrinsicDexterity.suites.uniform_object.static_destination.throw_object.catalog_target import compatible_container_targets
        from extdex_data_collection.autonomous.objects.targets import select_target
        eligible, selection_report = compatible_container_targets(cfg, config.target_pool, with_report=True,
                                                                  container_success_mode=config.container_success_mode,
                                                                  **({'pose_sampler': pose_sampler} if pose_sampler else {}))
        if not eligible:
            # A failed preflight must not create the collector-owned directory.
            selection_path = Path(config.output_dir).with_name(Path(config.output_dir).name+'_target_selection.json')
            selection_path.parent.mkdir(parents=True, exist_ok=True)
            selection_path.write_text(json.dumps(selection_report, indent=2))
            raise ValueError(f'No destination fits this source and counter; see {selection_path}')
        selected = select_target(eligible, config.seed, 0, sampling=config.target_sampling)
        selection_report.update(selected_target=selected, eligible_targets=eligible, seed=config.seed,
                                sampling=config.target_sampling)
        config = replace(config, target_pool=(), target_asset_id=selected)
        print(f'Selected compatible target: {selected} ({len(eligible)} eligible)', flush=True)
    if config.target_asset_id is not None:
        from ExtrinsicDexterity.suites.uniform_object.static_destination.throw_object.catalog_target import configure_catalog_target
        from extdex_data_collection.autonomous.objects.targets import episode_task, readable_source, source_identity
        target_spawn = None
        if config.target_position_range_m or config.target_random_anchor or config.target_yaw_range_deg:
            from extdex_data_collection.autonomous.objects.target_spawn import configure_target_spawn
            target_spawn = configure_target_spawn(cfg, config.target_asset_id,
                config.target_position_range_m, config.seed, random_anchor=config.target_random_anchor,
                yaw_range_deg=config.target_yaw_range_deg, source_jitter=source_jitter)
        target = configure_catalog_target(cfg, config.target_asset_id,
                                          source_sphere_diameter=config.source_sphere_diameter,
                                          container_success_mode=config.container_success_mode,
                                          **({'yaw_rad': target_spawn['yaw_rad']} if target_spawn and 'yaw_rad' in target_spawn else {}))
        path = getattr(cfg.scene.manipulated_object.spawn, 'usd_path', '')
        source_id = source_identity(path, cfg.object_spec.shape)
        if getattr(cfg, 'compound_object_name', None):
            source_id = 'dynamic/'+cfg.compound_object_name
        if config.source_sphere_diameter is not None:
            source_id = 'primitive/red_ball'
        name = config.source_object_name or readable_source(source_id)
        cfg.episode_task = episode_task(source_id, name, config.target_asset_id, target, config.instruction_variant,
                                       name_style=config.instruction_name_style)
        if config.instruction_name_style != 'catalog':
            cfg.episode_task['instruction_name_style'] = config.instruction_name_style
            cfg.episode_task['target_catalog_name'] = target['name']
        if selection_report is not None:
            import hashlib
            from dataclasses import asdict
            cfg.episode_task.update(scene_task=config.task, seed=config.seed,
                scene_id=config.task.removeprefix('ExtDex-Inertial-ThrowObjectRobocasa-').removesuffix('-'+source_id.replace('/', '-')),
                scoring_version=('target_geometry_v4_center_overlap' if config.container_success_mode == 'center_overlap'
                                 else 'target_geometry_v3_projected_rectangle'),
                instruction_variant=config.instruction_variant, target_selection=selection_report,
                source_geometry=asdict(cfg.object_spec), source_usd_path=str(path),
                source_asset_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                source_initial_position=list(cfg.scene.manipulated_object.init_state.pos),
                source_initial_quaternion=list(cfg.scene.manipulated_object.init_state.rot),
                destination_geometry=dict(cfg.target_goal))
        if target_spawn is not None:
            cfg.episode_task['target_spawn_randomization'] = target_spawn
        cfg.episode_task['container_success_mode'] = config.container_success_mode
        if hasattr(cfg, 'target_motion'):
            cfg.episode_task['target_motion'] = {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.target_motion.items()}
        cfg.episode_task['scoring_version'] = ('target_geometry_v4_center_overlap' if config.container_success_mode == 'center_overlap'
                                              else 'target_geometry_v3_projected_rectangle')
        if getattr(cfg, 'compound_object_name', None):
            cfg.episode_task['scoring_version'] = ('compound_center_overlap_catalog_v1'
                if config.container_success_mode == 'center_overlap' else 'compound_whole_object_catalog_v1')
            cfg.episode_task['scene_id'] = 'Robocasa-'+config.task.rsplit('Robocasa-', 1)[-1]
        config = replace(config, task_prompt=cfg.episode_task['task_prompt'])
    if destination_choices is not None:
        from extdex_data_collection.autonomous.objects.multiple_destinations import configure_other_destinations
        from extdex_data_collection.autonomous.objects.targets import task_instruction
        configure_other_destinations(cfg, destination_choices)
        goal = next(p for p in destination_choices if p['is_goal'])
        cfg.episode_task['target_position_label'] = goal['position_label']
        named = dict(target, name=goal['name']+' in the middle' if goal['position_label'] == 'middle'
                     else goal['name']+' on your '+goal['position_label'])
        cfg.episode_task['task_prompt'] = task_instruction(name, named, config.instruction_variant)
        config = replace(config, task_prompt=cfg.episode_task['task_prompt'])
    if source_anchor is not None:
        cfg.episode_task = getattr(cfg, 'episode_task', {})
        cfg.episode_task['source_anchor_randomization'] = source_anchor
    if config.distractor_count_range[1] or config.distractor_layout == "shared_pickup":
        from extdex_data_collection.autonomous.objects.distractors import configure_distractors
        configure_distractors(cfg, config, source_jitter=source_jitter)
    cfg.terminations = {}  # preserve terminal state; task_context continues evaluating at 240 Hz
    if getattr(cfg, 'compound_object_name', None):
        from ExtrinsicDexterity.envs.compound_randomization import configure_compound_randomization
        configure_compound_randomization(cfg, config)
    elif config.compound_position_range_m or config.compound_yaw_range_deg:
        raise ValueError('Compound placement randomization requires a compound task')
    if config.object_mass_randomization and not getattr(cfg, 'compound_object_name', None):
        from ExtrinsicDexterity.envs.randomization import configure_collection_mass
        configure_collection_mass(cfg)
    if (config.com_mode == 'geometry' or config.com_range_m > 0) and not getattr(cfg, 'compound_object_name', None):
        from ExtrinsicDexterity.envs.randomization import configure_collection_com
        configure_collection_com(cfg, config.com_range_m, config.com_mode,
                                 config.com_size_fraction, config.com_max_offset_m)
    if config.object_friction_randomization and not getattr(cfg, 'compound_object_name', None):
        from ExtrinsicDexterity.envs.randomization import configure_collection_friction
        configure_collection_friction(cfg)
    if config.object_pose_randomization:
        from ExtrinsicDexterity.envs.randomization import configure_collection_pose
        configure_collection_pose(cfg)
    from extdex_data_collection.autonomous.sensors.cameras import configure_capture
    configure_capture(cfg, config)
    from extdex_data_collection.autonomous.objects.scene_randomization import configure_scene_randomization
    configure_scene_randomization(cfg, config)
    return cfg, config


def main():
    from extdex_data_collection.autonomous.runtime.resources import KIT_CPU_ARGS, limit_cpu_usage
    limit_cpu_usage()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", help="uniform/category/variant, irregular/category/variant, or dynamic/name")
    parser.add_argument("--destination", choices=("static", "multiple", "dynamic"))
    parser.add_argument("--scene", help="Kitchen-style, e.g. 8-8")
    parser.add_argument("--config", default="configs/autonomous/collection.yaml")
    parser.add_argument("--task", help="Override the task ID in the configuration")
    parser.add_argument("--checkpoint")
    parser.add_argument("--grasp_source", choices=("manual", "anygrasp", "graspgenx", "cylinder"))
    parser.add_argument("--graspgenx_python", help="Python executable in the isolated GraspGenX environment")
    parser.add_argument("--graspgenx_checkpoint_dir", help="Directory containing GraspGenX gen/ and dis/ checkpoints")
    parser.add_argument("--anygrasp_sdk_dir", help="Directory containing gsnet.so and its license/ folder")
    parser.add_argument("--output_dir")
    parser.add_argument("--num_episodes", type=int)
    parser.add_argument("--success_target", type=int,
                        help="Keep sampling conditions until this many successes; overrides num_episodes")
    parser.add_argument("--seed", type=int, help="Override the collection and grasp-sampling seed")
    parser.add_argument("--max_attempts", type=int)
    parser.add_argument("--motion_source", choices=("curobo",),
                        help="cuRobo planning, checked IK with cuRobo fallback, or unchecked IK")
    parser.add_argument("--no_lerobot", action="store_true", help="Disable per-episode LeRobot export")
    parser.add_argument("--lerobot_hz", type=int, help="Training rows/video FPS; must divide physics rate")
    parser.add_argument("--capture_profile", choices=("full", "training", "physics"),
                        help="Full scene cameras, or front/wrist capture at the training rate")
    parser.add_argument("--task_prompt", help="Natural-language instruction stored in LeRobot")
    parser.add_argument("--ft_window_s", type=float, help="Causal F/T history duration (default: 2 seconds)")
    parser.add_argument("--ft_body_names", nargs="+", help="Exact robot body names for six-axis joint wrenches")
    parser.add_argument("--visualize_grasps", action="store_true", default=None,
                        help="Save detection snapshots and export an interactive grasp viewer after collection; "
                             "open it automatically unless --headless")
    parser.add_argument("--video", action="store_true",
                        help="Export an MP4 per recorded episode beside the dataset")
    parser.add_argument("--video_all", action="store_true",
                        help="Export full-length videos for every attempt and recorded camera, including failures")
    parser.add_argument("--check_dependencies", action="store_true")
    parser.add_argument("--check_runtime", action="store_true",
                        help="Check CUDA, cuRobo imports, and the selected grasp model without launching Isaac Sim")
    # Dependency diagnostics and --help must work without starting Kit.
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--parallel", action="store_true",
                        help="Force the parallel collector even with one environment (debugging)")
    parser.add_argument("--num_envs", type=int, default=1,
                        help="Independent conditions advanced through shared physics steps")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rendering_gpu", type=int,
                        help="Physical Vulkan GPU index when CUDA_VISIBLE_DEVICES remaps --device")
    args = parser.parse_args()
    config = CollectionConfig.load(args.config, object=args.object, destination=args.destination, scene=args.scene)
    overrides = {key: getattr(args, key) for key in
                 ("task", "checkpoint", "anygrasp_sdk_dir", "output_dir", "num_episodes", "max_attempts",
                  "success_target", "seed", "visualize_grasps", "task_prompt", "ft_window_s", "ft_body_names",
                  "lerobot_hz", "capture_profile", "motion_source")
                 if getattr(args, key) is not None}
    if args.no_lerobot:
        overrides["export_lerobot"] = False
    if args.grasp_source is not None:
        overrides["grasp_source"] = args.grasp_source
        if args.grasp_source != "manual":
            overrides["manual_grasp"] = None
    overrides["graspgenx"] = replace(config.graspgenx, **{
        key: value for key, value in (("python", args.graspgenx_python),
                                     ("checkpoint_dir", args.graspgenx_checkpoint_dir)) if value is not None})
    config = replace(config, **overrides)
    if (config.throw_bank_mode != 'off' and config.throw_bank_backend != 'physical_cem'
            and (args.num_envs != 1 or args.parallel)):
        parser.error('Parallel throw banks require the physical_cem backend')
    if config.success_target is not None and (args.num_envs != 1 or args.parallel):
        parser.error("success_target requires one environment per process; launch separate GPU processes")
    errors = dependencies(config)
    if args.check_dependencies and not args.check_runtime:
        print("\n".join(errors) if errors else
              f"Dependencies found for {config.grasp_source} mode; runtime checks follow at launch.")
        return int(bool(errors))
    if errors:
        parser.error("\n".join(errors))
    if not args.device.startswith("cuda"):
        parser.error("Autonomous throwing requires a CUDA device")
    if args.rendering_gpu is not None and args.rendering_gpu < 0:
        parser.error("rendering_gpu must be a nonnegative physical GPU index")
    if not args.check_runtime and Path(config.output_dir).exists():
        parser.error(f"Refusing existing output directory: {config.output_dir}")
    # Fail before Kit startup for a wrong-machine license, incompatible binary,
    # missing CUDA extension, or an unavailable device. Reuse the detector adapter.
    try:
        import torch
        torch.set_num_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        torch.cuda.set_device(args.device)
        if args.check_runtime:
            # Importing cuRobo first selects the pip Warp build. A collection
            # process must let Kit select its bundled Warp before importing
            # cuRobo; this standalone diagnostic never starts Kit afterward.
            from curobo.wrap.reacher.motion_gen import MotionGen  # noqa: F401
        from extdex_data_collection.autonomous.grasping.perception import create_grasp_detector
        detector = create_grasp_detector(config, args.device)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(f"Runtime preflight failed: {exc}")
    if args.check_runtime:
        print(f"Runtime preflight passed for {config.grasp_source} on {torch.cuda.get_device_name()}")
        return 0
    from isaaclab.app import AppLauncher
    kit_args = KIT_CPU_ARGS
    if args.rendering_gpu is not None:
        kit_args += f" --/renderer/activeGpu={args.rendering_gpu}"
    app = AppLauncher(headless=args.headless, device=args.device, enable_cameras=config.capture_profile != 'physics', multi_gpu=False,
                      kit_args=kit_args).app
    limit_cpu_usage()  # Kit writes its own numerical-library thread defaults.
    env = None
    code = 1
    try:
        from extdex_data_collection.utils.paths import add_project_paths
        add_project_paths()
        import ExtrinsicDexterity  # noqa: F401
        import gymnasium as gym
        from isaaclab_tasks.utils import parse_env_cfg
        from extdex_data_collection.autonomous.collection.parallel import ParallelThrowingCollector
        from extdex_data_collection.autonomous.collection.throwing import ThrowingCollector
        cfg, config = configure_environment(config, args.device, args.num_envs)
        env = gym.make(config.task, cfg=cfg).unwrapped
        if getattr(cfg, 'target_goal', {}).get('physics') == 'particle_cloth':
            from extdex_data_collection.autonomous.objects.target_cloth import TargetCloth
            env.target_cloth = TargetCloth(env)
        from extdex_data_collection.autonomous.sensors.cameras import configure_cameras
        configure_cameras(env)
        env.reset()
        from extdex_data_collection.autonomous.runtime.profiling import StageTimings
        timings = StageTimings()
        try:
            collector = (ThrowingCollector(env, config, detector=detector)
                         if args.num_envs == 1 and not args.parallel
                         else ParallelThrowingCollector(env, config, detector=detector))
            with timings.activate():
                code = 0 if collector.run() else 1
        finally:
            if Path(config.output_dir).is_dir():
                (Path(config.output_dir)/"timings.json").write_text(
                    json.dumps(timings.report(), indent=2) + "\n")
            # Recorded attempts are worth reviewing whether or not the run succeeded;
            # run() has already closed the dataset, so a failed export cannot lose data.
            if args.video or args.video_all:
                from extdex_data_collection.autonomous.visualization.video import export_dataset
                try:
                    export_dataset(Path(config.output_dir)/"dataset.hdf5", Path(config.output_dir)/"video",
                                   success_only=config.target_asset_id is not None and not args.video_all,
                                   camera='front' if config.target_asset_id is not None and not args.video_all else None,
                                   full_duration=args.video_all or getattr(cfg, 'target_goal', {}).get('kind') == 'hole')
                except Exception as exc:  # noqa: BLE001 - never mask a collection failure
                    print(f"Video export failed: {exc}", flush=True)
                if config.visualize_grasps:
                    try:
                        export_dataset(Path(config.output_dir)/"dataset.hdf5",
                                       Path(config.output_dir)/"video/grasps", camera="front", grasp_overlay=True)
                    except Exception as exc:  # noqa: BLE001
                        print(f"Grasp overlay video export failed: {exc}", flush=True)
            if config.visualize_grasps:
                from extdex_data_collection.autonomous.visualization.grasp_visualization import export_grasp_viewer
                try:
                    export_grasp_viewer(Path(config.output_dir)/"dataset.hdf5",
                                       open_browser=not args.headless)
                except Exception as exc:  # noqa: BLE001 - preserve collection diagnostics
                    print(f"Grasp visualization export failed: {exc}", flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        from extdex_data_collection.autonomous.runtime.lifecycle import close_application
        close_application(app, code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
