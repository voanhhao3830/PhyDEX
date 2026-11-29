"""Fixed initial scene states for collection and replay.

Restoring never runs reset/randomization events. Sensor and manager caches are
cleared at timestep zero, before the complete pickup action sequence runs.
PhysX's internal contact-solver caches are not exposed by Isaac Lab; this is a
checkpoint of observable physical/controller/task state, not a solver snapshot.
"""
from dataclasses import dataclass

import torch


def clone_tree(value):
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    return value.detach().cpu().clone()


def slice_tree(value, index):
    if isinstance(value, dict):
        return {key: slice_tree(item, index) for key, item in value.items()}
    return value[index].detach().cpu().clone()


def batch_tree(value, device):
    if isinstance(value, dict):
        return {key: batch_tree(item, device) for key, item in value.items()}
    return value.to(device).unsqueeze(0)


def stack_tree(values, device):
    if isinstance(values[0], dict):
        return {key: stack_tree([v[key] for v in values], device) for key in values[0]}
    return torch.stack(values).to(device)


def max_error(actual, expected):
    """Reject missing fields and nonfinite state as well as numerical drift."""
    if isinstance(expected, dict):
        # EpisodeData omits empty scene categories when writing HDF5.
        actual = {key: value for key, value in actual.items() if not isinstance(value, dict) or value}
        expected = {key: value for key, value in expected.items() if not isinstance(value, dict) or value}
        if actual.keys() != expected.keys():
            raise RuntimeError("Correction checkpoint fields changed")
        return max((max_error(actual[key], value) for key, value in expected.items()), default=0.0)
    actual = actual.to(device="cpu", dtype=torch.float64)
    expected = expected.to(dtype=torch.float64)
    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise RuntimeError("Invalid correction checkpoint state")
    return float((actual - expected).abs().max()) if actual.numel() else 0.0


def mismatch_details(actual, expected, tolerance=1e-6, path=""):
    """Locate the largest differing component of each failing checkpoint field."""
    if isinstance(expected, dict):
        details = {}
        for name, value in expected.items():
            details.update(mismatch_details(actual[name], value, tolerance,
                                            f"{path}/{name}" if path else name))
        return details
    actual = actual.to(device="cpu", dtype=torch.float64)
    expected = expected.to(device="cpu", dtype=torch.float64)
    difference = (actual - expected).abs().flatten()
    if not difference.numel() or float(difference.max()) <= tolerance:
        return {}
    index = int(difference.argmax())
    return {path: {"max_error": float(difference[index]), "flat_index": index,
                   "recorded": float(expected.flatten()[index]),
                   "restored": float(actual.flatten()[index])}}


@dataclass
class ThrowCheckpoint:
    data: dict

    @classmethod
    def capture(cls, env, context, env_id=0, *, shared=None):
        properties, drives = {}, {}
        for name, asset in {**env.scene.articulations, **env.scene.rigid_objects}.items():
            view = asset.root_physx_view
            properties[name] = {field: (shared['properties'][name][field] if shared is not None
                                else getattr(view, f"get_{field}")())[env_id].cpu().clone()
                                for field in ("masses", "inertias", "coms", "material_properties")}
        for name, asset in env.scene.articulations.items():
            drives[name] = {field: getattr(asset.data, field)[env_id].cpu().clone() for field in (
                "joint_pos_target", "joint_vel_target", "joint_effort_target", "joint_stiffness",
                "joint_damping", "joint_effort_limits", "joint_vel_limits")}
        checkpoint = cls(dict(
            scene=slice_tree(shared['scene'] if shared is not None else env.scene.get_state(is_relative=True), env_id),
            properties=properties, drives=drives,
            action=env.action_manager.action[env_id].cpu().clone(),
            previous_action=env.action_manager.prev_action[env_id].cpu().clone(),
            progress={name: value[env_id].cpu().clone() for name, value in vars(context.progress).items()
                      if isinstance(value, torch.Tensor)},
            episode_length=env.episode_length_buf[env_id].cpu().clone()))
        randomizer = getattr(env, '_compound_randomizer', None)
        samples = randomizer.samples if randomizer is not None else getattr(env, '_compound_randomization_samples', {})
        if (isinstance(samples, list) and samples[env_id]) or (isinstance(samples, dict) and env_id in samples):
            checkpoint.data['compound_randomization'] = {
                key: torch.tensor(value, dtype=torch.float64)
                for key, value in samples[env_id].items()}
        fluid = getattr(env, "fluid_payload", None)
        if fluid is not None:
            checkpoint.data["fluid"] = clone_tree(fluid.state())
        if getattr(env, 'target_cloth', None) is not None:
            checkpoint.data['target_cloth'] = clone_tree(env.target_cloth.state())
        if getattr(context, 'target_goal', None) is not None:
            checkpoint.data['target_progress'] = {name: value[env_id].cpu().clone()
                for name, value in vars(context.target_goal).items()
                if name in ('previous', 'initialized', 'entered', 'passing', 'passed', 'crossed_score')}
        return checkpoint

    @classmethod
    def capture_batch(cls, env, context, env_ids):
        shared = dict(scene=clone_tree(env.scene.get_state(is_relative=True)), properties={})
        for name, asset in {**env.scene.articulations, **env.scene.rigid_objects}.items():
            shared['properties'][name] = {field: getattr(asset.root_physx_view, f'get_{field}')().cpu().clone()
                for field in ('masses', 'inertias', 'coms', 'material_properties')}
        return {i: cls.capture(env, context, i, shared=shared) for i in env_ids}

    @staticmethod
    def restore_batch(env, context, checkpoints):
        """Restore initial states together between batches, before recording starts."""
        ids = torch.tensor(sorted(checkpoints), device=env.device, dtype=torch.long)
        env.scene.reset(ids)
        for name in ("observation_manager", "action_manager", "reward_manager",
                     "command_manager", "termination_manager"):
            getattr(env, name).reset(ids)
        action = env.action_manager.action.clone()
        previous = env.action_manager.prev_action.clone()
        ordered = sorted(checkpoints)
        cpu_ids = ids.cpu().to(torch.int32)
        first = checkpoints[ordered[0]].data
        # Read and set each PhysX property once for the entire batch. Per-env
        # full-view transfers otherwise grow quadratically at 1024 environments.
        for name in first['properties']:
            view = env.scene[name].root_physx_view
            for field in ('masses', 'inertias', 'coms', 'material_properties'):
                values = getattr(view, f'get_{field}')().cpu().clone()
                desired = torch.stack([checkpoints[i].data['properties'][name][field] for i in ordered])
                changed = (values[cpu_ids] != desired).reshape(len(ordered), -1).any(-1)
                if changed.any():
                    values[cpu_ids[changed]] = desired[changed]
                    getattr(view, f'set_{field}')(values, cpu_ids[changed])
                    if field == 'coms':
                        cache = getattr(getattr(env.scene[name], 'data', None), '_body_com_pose_b', None)
                        if cache is not None:
                            cache.timestamp = -1.
        env.scene.reset_to(stack_tree([checkpoints[i].data['scene'] for i in ordered], env.device),
                           ids, is_relative=True)
        for index, checkpoint in checkpoints.items():
            data = checkpoint.data
            if 'compound_randomization' in data:
                sample = {key: value.tolist() for key, value in data['compound_randomization'].items()}
                if hasattr(env, '_compound_randomizer'):
                    env._compound_randomizer.samples[index] = sample
                else:
                    # Replay restores recorded conditions without installing reset DR.
                    if not hasattr(env, '_compound_randomization_samples'):
                        env._compound_randomization_samples = {}
                    env._compound_randomization_samples[index] = sample
            if "fluid" in data:
                env.fluid_payload.restore(data["fluid"])
            if 'target_cloth' in data:
                env.target_cloth.restore(data['target_cloth'])
            for name, value in data.get('target_progress', {}).items():
                getattr(context.target_goal, name)[index] = value.to(env.device)
            action[index] = data["action"].to(env.device)
            previous[index] = data["previous_action"].to(env.device)
            for name, value in data["progress"].items():
                getattr(context.progress, name)[index] = value.to(env.device)
            env.episode_length_buf[index] = data["episode_length"].to(env.device)
        # Rebuild term-specific action buffers, then restore
        # all drive targets: reset_to otherwise sets velocity targets to qdot.
        env.action_manager.process_action(action)
        env.action_manager.apply_action()
        env.action_manager.prev_action.copy_(previous)
        for name in first['drives']:
            asset = env.scene[name]
            for field, setter in (
                ("joint_stiffness", "write_joint_stiffness_to_sim"),
                ("joint_damping", "write_joint_damping_to_sim"),
                ("joint_effort_limits", "write_joint_effort_limit_to_sim"),
                ("joint_vel_limits", "write_joint_velocity_limit_to_sim"),
                ("joint_pos_target", "set_joint_position_target"),
                ("joint_vel_target", "set_joint_velocity_target"),
                ("joint_effort_target", "set_joint_effort_target")):
                values = torch.stack([checkpoints[i].data['drives'][name][field] for i in ordered])
                getattr(asset, setter)(values.to(env.device), env_ids=ids)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(0.0)
        from extdex_data_collection.autonomous.sensors.cameras import sync_mounted_cameras
        sync_mounted_cameras(env)
        if env.sim.has_rtx_sensors():
            env.sim.render()
        # Do not reevaluate contact progress until the next actual physics step.
        context.last_step = env.common_step_counter
        env.obs_buf = env.observation_manager.compute()
        errors = {}
        restored = ThrowCheckpoint.capture_batch(env, context, ordered)
        for index, checkpoint in checkpoints.items():
            actual = restored[index].data
            error = max_error(actual, checkpoint.data)
            if error > 1e-6:
                fields = mismatch_details(actual, checkpoint.data)
                raise RuntimeError(f"Correction checkpoint restore differs by {error:.3g} in env {index}: {fields}")
            errors[index] = error
        return errors

    def restore(self, env, context, env_id=0):
        return self.restore_batch(env, context, {env_id: self})[env_id]

    def record_initial(self, recorder, error):
        if recorder.step != 0:
            raise ValueError("Initial checkpoint must be recorded at timestep zero")
        recorder.episode.add("autonomous/initial_checkpoint", self.data)
        recorder.episode.add("autonomous/initial_restore_error", torch.tensor(error, dtype=torch.float64))
