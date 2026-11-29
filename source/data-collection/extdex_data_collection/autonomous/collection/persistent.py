"""One Isaac Sim application services multiple isolated asset/scene jobs."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import time
import traceback
import uuid


def atomic_json(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def contained_path(path, root):
    result=Path(path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f'Job path must be inside {root}: {path}')
    return result


@contextmanager
def job_log(path):
    import sys
    sys.stdout.flush();sys.stderr.flush()
    saved=[os.dup(1),os.dup(2)]
    try:
        with path.open('a') as log:
            os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
            yield
    finally:
        sys.stdout.flush();sys.stderr.flush()
        for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)


def reset_stage(env):
    """Release physics/sensor handles before opening the next scene in the same Kit app."""
    from isaaclab.sim import SimulationContext
    rig = getattr(env, "_autonomous_cameras", None)
    if rig is not None:
        rig.close()
    sim = env.sim if env is not None else SimulationContext.instance()
    # Isaac Lab normally quits Kit on a timeline STOP. Unsubscribe that handler
    # before deliberate scene teardown; the application belongs to this worker.
    if SimulationContext.instance() is not None:
        SimulationContext.clear_instance()
    if env is not None:
        env.close()
    if sim is not None:
        sim.stop()
        sim.clear_all_callbacks()
        sim.clear()
    import omni.usd
    omni.usd.get_context().new_stage()
    gc.collect()
    import torch
    torch.cuda.empty_cache()


def execute_job(config, device, detector, *, smoke=False, collector_factory=None, num_envs=1, build_grasp_bank=False):
    import gymnasium as gym
    from extdex_data_collection.autonomous.collection.collect import configure_environment
    from extdex_data_collection.autonomous.collection.throwing import ThrowingCollector
    from extdex_data_collection.autonomous.runtime.profiling import StageTimings
    from extdex_data_collection.autonomous.sensors.cameras import configure_cameras
    started=time.monotonic();env=None
    try:
        cfg,config=(configure_environment(config,device) if num_envs == 1 else
                    configure_environment(config,device,num_envs=num_envs))
        env=gym.make(config.task,cfg=cfg).unwrapped
        if getattr(cfg,'target_goal',{}).get('physics')=='particle_cloth':
            from extdex_data_collection.autonomous.objects.target_cloth import TargetCloth
            env.target_cloth=TargetCloth(env)
        configure_cameras(env);env.reset()
        if build_grasp_bank and config.grasp_bank_mode == "reuse":
            from extdex_data_collection.autonomous.grasping.object_bank import prepare_bank
            prepare_bank(env, config, detector, build_missing=True)
        setup=time.monotonic()-started
        context=env.reward_manager.get_term_cfg('task_context').func
        # Fail early if a previous job's asset metadata or handles survived cleanup.
        from dataclasses import asdict
        if asdict(context.spec)!=asdict(cfg.object_spec):raise RuntimeError('Object context mismatch after scene reset')
        target_id = getattr(cfg, 'target_asset_id', None)
        if target_id is not None and context.target_goal.goal['asset_id']!=target_id:
            raise RuntimeError('Target context mismatch after scene reset')
        loaded=dict(task=config.task,source=cfg.scene.manipulated_object.spawn.usd_path,
                    target=target_id,object_spec=asdict(context.spec),seed=config.seed)
        if smoke:
            import torch
            robot=env.scene['robot'];ids,_=robot.find_joints(context.arm_joint_names,preserve_order=True)
            action=torch.cat((robot.data.joint_pos[0,ids].clone(),torch.ones(1,device=env.device)))
            for _ in range(24):env.step(action[None])
            # Use the normal recorder/exporter to validate camera handles and metadata.
            from extdex_data_collection.autonomous.recording.recording import AttemptRecorder,create_writer
            output=Path(config.output_dir);output.mkdir(parents=True,exist_ok=False)
            writer=create_writer(output/'dataset.hdf5',config,env,context)
            recorder=AttemptRecorder(env,context,0,0,config.seed,record_depth=False)
            for _ in range(48):
                recorder.before(action,0);env.step(action[None]);recorder.after()
            # Smoke output remains a failed attempt; never label synthetic actions successful.
            writer.write_episode(recorder.finish(False));writer.close()
            code=0
        else:
            timings=StageTimings()
            if num_envs > 1 and collector_factory is None:
                from .parallel import ParallelThrowingCollector
                collector_factory = ParallelThrowingCollector
            collector = collector_factory or ThrowingCollector
            with timings.activate():code=0 if collector(env,config,detector=detector).run() else 1
            (Path(config.output_dir)/'timings.json').write_text(json.dumps(timings.report(),indent=2))
        return dict(exit_code=code,setup_s=setup,job_s=time.monotonic()-started,loaded=loaded)
    except BaseException:
        # Native scene teardown can take minutes. Preserve the cause immediately.
        traceback.print_exc()
        raise
    finally:
        reset_stage(env)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mailbox',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=Path('/output'))
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--rendering_gpu',type=int,default=0)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--num_envs',type=int,default=1)
    parser.add_argument('--build-grasp-bank',action='store_true')
    args=parser.parse_args()
    if args.num_envs < 1 or (args.smoke and args.num_envs != 1):
        parser.error('Use positive num_envs; smoke recording requires one environment')
    from extdex_data_collection.autonomous.runtime.resources import KIT_CPU_ARGS,limit_cpu_usage
    limit_cpu_usage()
    from isaaclab.app import AppLauncher
    kit_args = KIT_CPU_ARGS + f' --/renderer/activeGpu={args.rendering_gpu}'
    # Apptainer workers share the installed Kit tree, but require independent
    # writable runtime caches/configuration. Docker already isolates these.
    runtime = os.environ.get('EXTDEX_KIT_RUNTIME')
    if runtime:
        for token, directory in (('cache', 'cache'), ('data', 'data'), ('logs', 'logs')):
            path = Path(runtime)/directory
            path.mkdir(parents=True, exist_ok=True)
            kit_args += f' --/app/tokens/{token}={path}'
    app=AppLauncher(headless=True,device=args.device,enable_cameras=True,multi_gpu=False,
        kit_args=kit_args).app
    from extdex_data_collection.utils.paths import add_project_paths
    add_project_paths()
    import ExtrinsicDexterity  # noqa: F401
    from extdex_data_collection.autonomous.config import CollectionConfig,dependencies
    from extdex_data_collection.autonomous.grasping.perception import create_grasp_detector
    limit_cpu_usage()
    box=contained_path(args.mailbox,args.root);box.mkdir(parents=True,exist_ok=True)
    session=uuid.uuid4().hex
    atomic_json(box/'ready.json',dict(pid=os.getpid(),time=time.time(),session=session))
    last_id=None;detector=None;detector_key=None;code=0
    try:
        while app.is_running():
            if (box/'stop').exists():break
            request=box/'request.json'
            if not request.exists():time.sleep(.1);continue
            job=json.loads(request.read_text())
            if job['id']==last_id:time.sleep(.1);continue
            folder=contained_path(job['directory'],args.root)
            from extdex_data_collection.autonomous.objects.scene_profile import apply_scene_profile
            apply_scene_profile(args.root, folder)
            config=CollectionConfig.load(folder/'config.json')
            config=replace(config,output_dir=str(folder/'collection'))
            if Path(config.output_dir).exists():raise ValueError('Refusing existing job output')
            last_id=job['id'];start=time.monotonic()
            with job_log(folder/'worker.log'):
                try:
                    errors=dependencies(config)
                    if errors:raise RuntimeError('\n'.join(errors))
                    key=(config.grasp_source,repr(config.graspgenx),config.checkpoint)
                    if not args.smoke and key!=detector_key:
                        detector=create_grasp_detector(config,args.device);detector_key=key
                    if detector is not None and hasattr(detector,'calls'):
                        detector.seed=config.seed;detector.calls=0;detector.last_prediction=None
                    result=execute_job(config,args.device,detector,smoke=args.smoke,num_envs=args.num_envs,build_grasp_bank=args.build_grasp_bank)
                except BaseException as exc:
                    traceback.print_exc();result=dict(exit_code=2,error=str(exc),fatal=True)
            gc.collect()
            import torch
            torch.cuda.empty_cache()
            result.update(id=last_id,pid=os.getpid(),session=session,elapsed_s=time.monotonic()-start,
                          cuda_allocated_mib=torch.cuda.memory_allocated()/2**20,
                          cuda_reserved_mib=torch.cuda.memory_reserved()/2**20)
            atomic_json(folder/'persistent_result.json',result)
            atomic_json(box/'result.json',result)
            if result.get('fatal'):code=2;break
    except BaseException:
        code = 2
        traceback.print_exc()
        raise
    finally:
        from extdex_data_collection.autonomous.runtime.lifecycle import close_application
        close_application(app,code)
    return code


if __name__=='__main__':raise SystemExit(main())
