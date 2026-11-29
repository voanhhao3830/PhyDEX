"""Native Isaac Lab episodes with causal sensor streams and replay properties."""
from pathlib import Path
import torch
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler
from extdex_data_collection.autonomous.sensors.cameras import camera_views
from extdex_data_collection.autonomous.runtime.profiling import stage


def env_slice(tree, env_id=0):
    """One environment's leaves from a nested scene-state tree."""
    if isinstance(tree, dict):
        return {k: env_slice(v, env_id) for k, v in tree.items()}
    return tree[env_id].detach().cpu().clone()


def first_env(tree):
    return env_slice(tree, 0)


class AttemptRecorder:
    def __init__(self, env, context, condition_id, attempt_id, seed, env_id=0, initial_state=None,
                 record_depth=True):
        self.episode = EpisodeData()
        self.episode.seed = seed
        instruction = getattr(env.cfg, 'episode_task', None)
        if instruction is not None:
            pose = context.object.data.root_state_w[env_id, :7].detach().cpu().clone()
            pose[:3] -= env.scene.env_origins[env_id].cpu()
            instruction = dict(instruction, source_actual_initial_position=pose[:3].tolist(),
                               source_actual_initial_quaternion=pose[3:].tolist())
        nominal_mass = getattr(context.object, '_extdex_nominal_mass', None)
        actual_mass = context.object.root_physx_view.get_masses()[env_id].cpu()
        if nominal_mass is not None:
            nominal_mass = nominal_mass[env_id].cpu()
            self.episode.add('autonomous/mass_nominal', nominal_mass)
            self.episode.add('autonomous/mass_scale', actual_mass / nominal_mass)
        nominal_com = getattr(context.object, '_extdex_nominal_com', None)
        if nominal_com is not None:
            actual_com = context.object.root_physx_view.get_coms()[env_id].cpu()
            nominal_com = nominal_com[env_id].cpu()
            offset = actual_com[..., :3]-nominal_com[..., :3]
            self.episode.add('autonomous/com_nominal', nominal_com)
            self.episode.add('autonomous/com_offset_m', offset)
            if instruction is not None:
                instruction = dict(instruction, physics_randomization={
                    'com_frame': 'source_body_local', 'com_distribution': 'uniform_per_axis',
                    'com_range_m': getattr(env.cfg, 'collection_com_range_m', None),
                    'com_mode': getattr(context.object, '_extdex_com_mode', 'fixed'),
                    'com_size_fraction': getattr(context.object, '_extdex_com_size_fraction', None),
                    'com_max_offset_m': getattr(context.object, '_extdex_com_max_offset_m', None),
                    'com_nominal_pose': nominal_com.tolist(), 'com_actual_pose': actual_com.tolist(),
                    'com_offset_m': offset.tolist(),
                    'actual_mass_kg': float(context.object.root_physx_view.get_masses()[env_id].sum()),
                    'condition_id': condition_id, 'seed': seed})
                for attribute, key in (('_extdex_com_bounds_m', 'com_collision_bounds_m'),
                                       ('_extdex_com_size_m', 'com_object_size_m'),
                                       ('_extdex_com_half_ranges_m', 'com_half_ranges_m')):
                    value = getattr(context.object, attribute, None)
                    if value is not None:
                        instruction['physics_randomization'][key] = value[env_id].tolist()
        if instruction is not None:
            # Read actual per-shape coefficients, including baseline episodes.
            # Checkpoint capture/restore already includes material_properties.
            materials = context.object.root_physx_view.get_material_properties()[env_id].cpu()
            nominal = getattr(context.object, '_extdex_nominal_material', None)
            physics = dict(instruction.get('physics_randomization', {}))
            physics.update(actual_mass_kg=float(actual_mass.sum()),
                mass_randomized=nominal_mass is not None,
                nominal_mass_kg=None if nominal_mass is None else float(nominal_mass.sum()),
                mass_scale=None if nominal_mass is None else float(actual_mass.sum() / nominal_mass.sum()),
                mass_scale_range=getattr(context.object, '_extdex_mass_scale_range', None),
                mass_distribution=None if nominal_mass is None else 'uniform_scale',
                inertia_scaling=None if nominal_mass is None else 'same_as_mass')
            physics['object_material'] = {
                'columns': ['static_friction', 'dynamic_friction', 'restitution'],
                'actual_per_shape': materials.tolist(),
                'friction_randomized': nominal is not None,
                'friction_scale_range': getattr(context.object, '_extdex_friction_scale_range', None),
                'nominal_per_shape': None if nominal is None else nominal[env_id].tolist(),
            }
            instruction = dict(instruction, physics_randomization=physics)
        compound_randomizer = getattr(env, '_compound_randomizer', None)
        if compound_randomizer is not None:
            import json
            compound = compound_randomizer.metadata(env, env_id)
            self.episode.add('autonomous/compound_randomization_json_utf8', torch.tensor(
                list(json.dumps(compound).encode('utf-8')), dtype=torch.uint8))
            if instruction is not None:
                physics = dict(instruction.get('physics_randomization', {}))
                physics.update(actual_mass_kg=compound['actual_mass_kg'],
                    nominal_mass_kg=compound['nominal_mass_kg'],
                    mass_randomized=compound['settings']['mass'],
                    mass_scale=compound['actual_mass_kg']/compound['nominal_mass_kg'],
                    mass_scale_range=compound['settings']['mass_scale_range'],
                    mass_distribution='uniform_assembly_scale',
                    inertia_scaling='same_as_mass', compound=compound)
                physics['object_material'].update(friction_randomized=compound['settings']['friction'],
                    friction_scale_range=compound['settings']['friction_scale_range'],
                    nominal_per_shape=compound_randomizer.nominal[
                        compound_randomizer.names[0]]['material_properties'][env_id].tolist())
                instruction = dict(instruction, physics_randomization=physics)
        if instruction is not None:
            import json
            # EpisodeData stores tensors; UTF-8 bytes preserve structured text
            # inside every native episode without a nonportable object dtype.
            self.episode.add('autonomous/task_json_utf8', torch.tensor(
                list(json.dumps(instruction, ensure_ascii=False).encode('utf-8')), dtype=torch.uint8))
        self.env, self.context, self.env_id = env, context, env_id
        # A parallel driver reads the shared scene state once and passes this env's slice.
        if initial_state is None:
            initial_state = env_slice(env.scene.get_state(is_relative=True), env_id)
        self.episode.add("initial_state", initial_state)
        self.episode.add("autonomous/condition_id", torch.tensor(condition_id))
        self.episode.add("autonomous/attempt_id", torch.tensor(attempt_id))
        obj = context.object
        self.episode.add("autonomous/mass", obj.root_physx_view.get_masses()[env_id].cpu())
        self.episode.add("autonomous/inertia", obj.root_physx_view.get_inertias()[env_id].cpu())
        self.episode.add("autonomous/com", obj.root_physx_view.get_coms()[env_id].cpu())
        self.views = camera_views(env, context)
        self.frames = {name: -1 for name in self.views}
        self.record_depth = record_depth
        self.ft = getattr(env, "_autonomous_ft", None)
        self.step = 0
        self.wrench_reset_step = 0
        self.dynamic_payload = (len(getattr(env.cfg, "payload_body_names", ())) > 1
                                or getattr(env.cfg, "payload_articulation", False))
        self.fluid = getattr(env, "fluid_payload", None)
        if self.fluid is not None:
            self.dynamic_payload = True
            self.episode.add("autonomous/fluid/initial_state", self.fluid.state())
        if hasattr(context, "target_prediction"):
            self.episode.add("autonomous/target/initial_time",
                env.episode_length_buf[env_id].detach().cpu().double() * env.step_dt)

    def reset_wrench_history(self):
        self.wrench_reset_step = self.step
        self.episode.add("autonomous/wrench_reset_steps", torch.tensor(self.step))

    @stage("record_before")
    def before(self, action, phase, observation=None):
        index = self.env_id
        if self.dynamic_payload:
            from extdex_data_collection.autonomous.objects.payload import payload_properties
            mass, center, inertia = payload_properties(self.context, index)
            for name, value in (("mass", mass), ("com_in_shell", center), ("inertia_in_shell", inertia)):
                self.episode.add(f"autonomous/payload/{name}", value.detach().cpu())
        self.episode.add("actions", action.detach().cpu())
        self.episode.add("obs", env_slice(self.env.obs_buf["policy"], index)
                         if observation is None else observation)
        self.episode.add("timestamps", torch.tensor(self.step*self.env.step_dt, dtype=torch.float64))
        self.episode.add("autonomous/phase", torch.tensor(phase))
        if self.ft is not None:
            robot = self.env.scene["robot"]
            self.episode.add("obs/robot_joint_pos", robot.data.joint_pos[index].detach().cpu().clone())
            self.episode.add("obs/robot_joint_vel", robot.data.joint_vel[index].detach().cpu().clone())
            # A reset/forward does not solve contacts. Its wrench may be stale
            # from the previous episode; never present it as a valid observation.
            valid = self.step > self.wrench_reset_step
            wrench = (robot.data.body_incoming_joint_wrench_b[index, self.ft["body_ids"]].detach().cpu().clone()
                      if valid else torch.zeros(len(self.ft["body_ids"]), 6))
            self.episode.add("obs/wrist_wrench", wrench)
            self.episode.add("obs/wrist_wrench_valid", torch.tensor(valid))
        for view, sensor_name in self.views.items():
            camera = self.env.scene[sensor_name]
            # Access data first so a pending lazy sensor update advances its frame.
            data = camera.data
            frame = int(camera.frame[index])
            if frame == self.frames[view]:
                continue
            self.frames[view] = frame
            stream = "sensors" if sensor_name == self.context.camera_name else f"sensors/views/{view}"
            self.episode.add(f"{stream}/timestamps", torch.tensor(self.step*self.env.step_dt, dtype=torch.float64))
            channels = ["rgb"]
            if self.record_depth and "distance_to_image_plane" in data.output:
                channels.append("distance_to_image_plane")
            for name in channels:
                self.episode.add(f"{stream}/{name}", data.output[name][index].detach().cpu())
            self.episode.add(f"{stream}/intrinsics", data.intrinsic_matrices[index].detach().cpu())
            self.episode.add(f"{stream}/position",
                             (data.pos_w[index]-self.env.scene.env_origins[index]).detach().cpu())
            self.episode.add(f"{stream}/quaternion_ros", data.quat_w_ros[index].detach().cpu())

    @stage("record_after")
    def after(self, state=None):
        index = self.env_id
        self.step += 1
        self.episode.add("states", env_slice(self.env.scene.get_state(is_relative=True), index)
                         if state is None else state)
        if getattr(self.env.cfg, "compound_object_name", None):
            self.episode.add("autonomous/payload/body_states", self.context.states()[index].detach().cpu().clone())
            self.episode.add("autonomous/payload/bounds", self.context.bounds[index].detach().cpu().clone())
            self.episode.add("autonomous/payload/cavity_clearance", self.context.minimum_clearance[index].detach().cpu())
            self.episode.add("autonomous/payload/finger_contact", self.context.finger_contact[index].detach().cpu())
            self.episode.add("autonomous/payload/robot_contact", self.context.robot_contact[index].detach().cpu())
            self.episode.add("autonomous/payload/forbidden_contact", self.context.forbidden_contact[index].detach().cpu())
        if self.fluid is not None:
            self.episode.add("autonomous/fluid/states", self.fluid.state())
        if hasattr(self.context, "target_prediction"):
            center, _ = self.context.destination_volume()
            self.episode.add("autonomous/target/center", center.detach().cpu())
            self.episode.add("autonomous/target/velocity",
                self.env.scene[self.context.destination_name].data.root_lin_vel_w[index].detach().cpu())
            self.episode.add("autonomous/target/simulation_time",
                self.env.episode_length_buf[index].detach().cpu().double() * self.env.step_dt)
        self.episode.add("autonomous/success", self.context.success[index].cpu())
        self.episode.add("autonomous/released", self.context.progress.released[index].cpu())
        if getattr(self.context, 'target_goal', None) is not None:
            goal = self.context.target_goal
            for name in ('entered', 'passed', 'crossed_score'):
                self.episode.add(f'autonomous/target/{name}', getattr(goal, name)[index].detach().cpu().clone())
        if hasattr(self.env.cfg, "dart"):
            for name in ("dart_stuck", "dart_bad_hit", "dart_axis_angle", "dart_velocity_angle", "dart_radial_error"):
                self.episode.add(f"autonomous/dart/{name}", getattr(self.context.progress, name)[index].detach().cpu().clone())
        if hasattr(self.context, "aperture_volume"):
            center, _ = self.context.aperture_volume()
            self.episode.add("autonomous/aperture/wall_center", center.detach().cpu().clone())
            low, high = self.context.gap_bounds()
            self.episode.add("autonomous/aperture/gap_low", low.detach().cpu().clone())
            self.episode.add("autonomous/aperture/gap_high", high.detach().cpu().clone())
            self.episode.add("autonomous/aperture/contact_force",
                self.env.scene["gate_contact"].data.net_forces_w[index].detach().cpu().clone())
            for name in ("gate_passed", "gate_hit", "gate_invalid_launch"):
                self.episode.add(f"autonomous/aperture/{name}",
                    getattr(self.context.progress, name)[index].detach().cpu().clone())
        if hasattr(self.context.progress, "wall_cleared"):
            for name in ("wall_cleared", "wall_hit", "wall_invalid_launch"):
                self.episode.add(f"autonomous/obstacle/{name}",
                    getattr(self.context.progress, name)[index].detach().cpu().clone())
            self.episode.add("autonomous/obstacle/contact_force",
                self.env.scene["wall_contact"].data.net_forces_w[index].detach().cpu().clone())

    @stage("record_finalize")
    def finish(self, success):
        self.episode.success = bool(success)
        self.episode.pre_export()
        return self.episode


def create_writer(path, config, env, context, *, replay_source=None):
    from dataclasses import asdict
    from pathlib import Path
    from extdex_data_collection.autonomous.sensors.force_torque import configure_recording, measurement_metadata
    from extdex_data_collection.autonomous.recording.lerobot_export import AutonomousLeRobotExporter, EpisodeWriter
    configure_recording(env, context, config)
    metadata = {"schema_version": 1, "config": asdict(config),
        "correction_restart": "initial_state_pickup_replay_v1",
        "action_schema": context.action_schema, "physics_dt": env.physics_dt, "step_dt": env.step_dt,
        "action_hz": config.action_hz, "joint_names": context.arm_joint_names,
        "robot_joint_names": list(env.scene["robot"].joint_names),
        "force_torque": measurement_metadata(env),
        "object_spec": asdict(context.spec), "criteria": asdict(env.cfg.criteria),
        "grasp_contact_mode": config.grasp_contact_mode,
        "containment_geometry": ("body_center" if getattr(context, "containment_center_only", False)
                                 else "full_primitive"),
        "robot_asset": env.cfg.scene.robot.spawn.usd_path,
        "camera_views": camera_views(env, context), "primary_camera": context.camera_name,
        "sensor_convention": "ROS optical, wxyz quaternion, env-relative position",
        "observation_timing": "pre-action", "state_timing": "post-action"}
    if (len(getattr(env.cfg, "payload_body_names", ())) > 1 or getattr(env, "fluid_payload", None) is not None
            or getattr(env.cfg, "payload_articulation", False)):
        metadata["payload"] = {
            "body_names": list(env.cfg.payload_body_names),
            "planning_model": "instantaneous combined COM and inertia; internal motion simulated by PhysX",
            "legacy_mass_inertia_com": "shell body only; retained for replay compatibility",
            "dynamic_properties": "autonomous/payload; pre-action; COM and COM inertia in shell axes",
            "release_state": "assembly COM position and linear velocity; shell orientation and angular velocity"}
    if getattr(env.cfg, "compound_object_name", None):
        from ExtrinsicDexterity.assets.dynamic_objects import ASSET_REPO, ASSET_REVISION
        metadata["containment_geometry"] = "all_body_envelopes_with_settled_protrusion"
        metadata["payload"].update(asset_repo=ASSET_REPO, asset_revision=ASSET_REVISION,
            asset_filename=Path(env.cfg.scene.manipulated_object.spawn.usd_path).name,
            initial_orientation_wxyz=context.geometry.placement_rotation,
            object_name=env.cfg.compound_object_name, body_paths=context.geometry.paths,
            body_masses_kg=context.geometry.masses,
            body_states="post-action world link poses (wxyz), COM linear velocities and angular velocities",
            bounds="post-action whole-assembly bounds in environment coordinates",
            legacy_mass_inertia_com="articulation links" if context.articulated else "container body",
            minimum_cavity_clearance_m=-.001)
    if getattr(env, "fluid_payload", None) is not None:
        metadata["fluid"] = {
            "solver": "PhysX PBD fluid with rigid-body collision coupling",
            "particle_mass_kg": env.fluid_payload.particle_mass,
            "total_mass_kg": env.fluid_payload.mass,
            "state": "autonomous/fluid/states; post-action world positions and velocities",
            "checkpoint": "observable particle state; internal fluid/contact solver caches are not serialized"}
    if replay_source:
        metadata["replay_source"] = replay_source
    if getattr(env.cfg, 'episode_task', None) is not None:
        metadata['episode_task'] = dict(env.cfg.episode_task)
        metadata['target_goal'] = dict(env.cfg.target_goal)
        metadata['containment_geometry'] = env.cfg.episode_task['scoring_version']
    if hasattr(context, "target_prediction"):
        metadata["target_motion"] = {
            **env.cfg.target_motion,
            "clock": "episode_length_buf * step_dt; restored by initial checkpoint",
            "planning": "harmonic opening predicted at throw duration + flight time",
            "state": "autonomous/target; post-action, environment coordinates",
            "controller": "PhysX kinematic targets at every physics step"}
    if hasattr(env.cfg, "throw_wall"):
        wall = getattr(env.cfg.scene, env.cfg.throw_wall["asset_name"])
        metadata["throw_wall"] = {**env.cfg.throw_wall, "center": list(wall.init_state.pos),
                                  "size": list(wall.spawn.size),
                                  "passage": "release before wall; clear both expanded slab faces; no wall contacts"}
    if hasattr(env.cfg, "dart"):
        metadata["dart"] = dict(env.cfg.dart)
        metadata["dart_model"] = "axisymmetric_torque_free_flight_ideal_adhesive_target_v1"
        metadata["aim_correction_axes"] = ["y", "z"]
    if hasattr(env.cfg, "aperture"):
        metadata["aperture"] = dict(env.cfg.aperture)
    exporter = (AutonomousLeRobotExporter(Path(path).parent/"lerobot", metadata)
                if config.export_lerobot else None)
    if config.lerobot_only:
        return EpisodeWriter(None, exporter)
    writer = HDF5DatasetFileHandler()
    try:
        writer.create(str(path), env_name=config.task)
        writer.add_env_args({"autonomous": metadata})
    except BaseException:
        writer.close()
        if exporter is not None:
            exporter.close()
        raise
    return EpisodeWriter(writer, exporter,
                         preview_dir=Path(path).parent/"thumbnails" if getattr(config, 'save_thumbnails', True) else None)
