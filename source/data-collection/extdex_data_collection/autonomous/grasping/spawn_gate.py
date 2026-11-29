"""Bounded grasp-aware reset sampling before any training frames are recorded."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import QhullError
from isaaclab.utils.datasets import EpisodeData
from isaaclab.utils.math import matrix_from_quat

from .stable_spawn import stable_rotations, propose_pose, supported_pose
from .perception import observe_grasps, record_grasp_detection, grasp_wrist_pose
from ..planning.batched_grasp import solve_batch, checked_joint_path
from ..planning.collision import CollisionGeometry
from ..planning.motion import export_robot, MotionFailure, validate_lift_geometry


class SpawnPathValidator:
    """Check the calibrated arm cover against the world and itself at every step."""

    def __init__(self, geometry, limits):
        self.geometry = replace(geometry, pair_chunk=16384)
        self.limits = limits.to(geometry.model.reference_joint_positions)

    @torch.no_grad()
    def validate(self, positions):
        q = positions.to(self.limits)
        if (not torch.isfinite(q).all() or (q < self.limits[:, 0]).any()
                or (q > self.limits[:, 1]).any()):
            raise MotionFailure('Spawn path violates joint limits or is nonfinite')
        # Reject obvious collisions cheaply, then check every physics sample.
        for samples in (q[::16], q):
            for chunk in samples.split(64):
                clearance = self.geometry.clearance(chunk)
                invalid = ~torch.isfinite(clearance) | (clearance < 0)
                if invalid.any():
                    kind = int(torch.nonzero(invalid)[0, 1])
                    raise MotionFailure('Spawn path has '+('world' if kind == 0 else 'self')+' collision')


class GraspAwareSpawn:
    """Change only the pickup pose; keep each condition's sampled physics fixed."""

    def __init__(self, collector):
        self.collector = collector
        self.env, self.ctx, self.config = collector.env, collector.ctx, collector.config
        if (len(getattr(self.env.cfg, 'payload_body_names', ())) > 1
                or getattr(self.env.cfg, 'payload_articulation', False)):
            raise ValueError('Grasp-aware spawn currently requires one rigid pickup body')
        self.vertices = np.asarray(self.env.cfg.object_support_vertices)
        self.constraints = self.env.cfg.pickup_spawn_constraints
        surface = getattr(self.env.cfg.scene, 'work_surface', None) or self.env.cfg.scene.table
        self.surface = (surface.init_state.pos, surface.spawn.size, surface.init_state.rot)
        # Layout sampling assumes a horizontal counter, which may be yawed.
        if np.linalg.norm(np.asarray(surface.init_state.rot)[1:3]) > 1e-6:
            raise ValueError('Grasp-aware spawn requires a horizontal support surface')
        self.world = self.ctx.collision_world()
        self.model = collector.ik_model
        robot_config = export_robot(self.model, collector.robot, self.ctx.arm_joint_names,
            collector.directory.parent/'spawn_robot')
        geometry = CollisionGeometry.from_config(self.model, robot_config, self.world)
        self.limits = collector.robot.data.joint_pos_limits[0, collector.ids]
        self.validator = SpawnPathValidator(geometry, self.limits)

    def pose(self, index):
        pose = self.ctx.object.data.root_state_w[index, :7].detach().cpu().numpy().copy()
        pose[:3] -= self.env.scene.env_origins[index].cpu().numpy()
        return pose

    def check_paths(self, index, start, endpoints):
        pre, grasp, lift = endpoints
        checked_joint_path(self.validator, start, pre, self.env.step_dt)
        checked_joint_path(self.validator, pre, grasp, self.env.step_dt)
        lift_path = checked_joint_path(self.validator, grasp, lift, self.env.step_dt)
        wrist_position, wrist_rotation = self.model.forward(grasp)
        root = self.collector.robot.data.root_pos_w[index].to(grasp)
        root_rotation = matrix_from_quat(self.collector.robot.data.root_quat_w[index]).to(grasp)
        object_position = root_rotation.T @ (self.ctx.object.data.root_pos_w[index].to(grasp)-root)
        object_rotation = root_rotation.T @ matrix_from_quat(self.ctx.object.data.root_quat_w[index]).to(grasp)
        relative_position = wrist_rotation.T @ (object_position-wrist_position)
        relative_rotation = wrist_rotation.T @ object_rotation
        validate_lift_geometry(self.model, torch.cat((grasp[None], lift_path)),
            relative_position, relative_rotation, self.ctx.spec, self.world,
            support_vertices=self.vertices)

    def sample(self, items, checkpoints):
        """Return accepted caches; rejected conditions are logged, never exported."""
        pending = set(checkpoints)
        accepted, histories, generators, rotations = {}, {}, {}, {}
        for index in sorted(pending):
            condition_id = items[index]['condition_id']
            generators[index] = np.random.default_rng(np.random.SeedSequence(
                [self.config.seed, condition_id, 1729]))
            com = checkpoints[index].data['properties']['manipulated_object']['coms'].reshape(-1, 7)[0, :3]
            try:
                faces = stable_rotations(self.vertices, com.numpy())
            except QhullError:
                faces = []
            generators[index].shuffle(faces)
            rotations[index] = faces
            histories[index] = dict(condition_id=condition_id, env_id=index,
                original_pose=self.pose(index).tolist(), stable_faces=len(faces), attempts=[])
        actions = self.env.action_manager.action.clone()
        actions[:, :6] = self.collector.robot.data.joint_pos[:, self.collector.ids]
        actions[:, 6] = 1.
        original_q = self.collector.robot.data.joint_pos[:, self.collector.ids].clone()
        for attempt in range(self.config.grasp_spawn_max_poses):
            if not pending:
                break
            if self.collector.stop_requested():
                raise InterruptedError('Stopped during grasp-aware spawn')
            eligible = []
            for index in sorted(pending):
                report = dict(pose_attempt=attempt, reason='no_supported_pose')
                histories[index]['attempts'].append(report)
                if attempt:
                    faces = rotations[index]
                    if not faces:
                        report['reason'] = 'no_stable_support_face'
                        continue
                    pose = propose_pose(generators[index], self.vertices,
                        faces[(attempt-1) % len(faces)], *self.surface, self.constraints)
                    if pose is None:
                        continue
                    ids = torch.tensor([index], device=self.env.device)
                    state = self.ctx.object.data.root_state_w[ids].clone()
                    state[0, :7] = state.new_tensor(pose)
                    state[0, :3] += self.env.scene.env_origins[index]
                    state[0, 7:] = 0
                    self.ctx.object.write_root_state_to_sim(state, env_ids=ids)
                eligible.append(index)
            if not eligible:
                continue
            self.env.scene.write_data_to_sim()
            for _ in range(round(self.config.grasp_spawn_settle_s/self.env.step_dt)):
                self.env.step(actions)
            rows, starts, positions, orientations, approaches = [], [], [], [], []
            detections = {}
            for index in eligible:
                report = histories[index]['attempts'][-1]
                pose = self.pose(index)
                report['settled_pose'] = pose.tolist()
                velocity = self.ctx.object.data.root_vel_w[index]
                if (float(velocity[:3].norm()) > .01 or float(velocity[3:].norm()) > .1
                        or not supported_pose(pose, self.vertices, *self.surface, self.constraints)):
                    report['reason'] = 'unstable_or_unsupported'
                    continue
                result = observe_grasps(self.env, self.ctx, self.collector.robot,
                    self.config, self.collector.detector, index)
                staging = SimpleNamespace(episode=EpisodeData())
                record_grasp_detection(staging, self.config, self.collector.detector)
                selection = {}
                from .success_ranking import configure_ranking
                from .diverse_selection import configure_diverse_selection
                configure_ranking(self.env, self.ctx, self.collector.robot, self.config,
                    result, selection, self.config.seed+items[index]['condition_id'], index)
                configure_diverse_selection(self.config, result, selection)
                detections[index] = (deepcopy(result), deepcopy(staging.episode.data['autonomous']), selection)
                grasps, source_rotation, source_position = result
                report.update(usable_grasps=len(grasps), reason='no_collision_free_grasp')
                for candidate in selection.get('grasp_order', range(len(grasps))):
                    grasp = grasps[candidate]
                    position, rotation = grasp_wrist_pose(grasp, source_rotation, source_position,
                        self.ctx.grasp_to_wrist_rotation, self.ctx.tcp_offset)
                    rows.append((index, candidate)); starts.append(original_q[index])
                    positions.append(position); orientations.append(rotation)
                    approaches.append(source_rotation @ grasp.rotation[:, 0])
            if rows:
                start = torch.stack(starts).to(self.model.reference_joint_positions)
                pos, rot, direction = [start.new_tensor(np.asarray(v))
                    for v in (positions, orientations, approaches)]
                pre, valid_pre = solve_batch(self.model, start, pos-.1*direction, rot, self.limits)
                grasp, valid_grasp = solve_batch(self.model, pre, pos, rot, self.limits)
                lift, valid_lift = solve_batch(self.model, grasp,
                    pos+pos.new_tensor([0, 0, self.config.lift_height]), rot, self.limits)
                valid = (valid_pre & valid_grasp & valid_lift).cpu().tolist()
                tested = {}
                for row, (index, candidate) in enumerate(rows):
                    report = histories[index]['attempts'][-1]
                    report.setdefault('reachable_candidates', 0)
                    if not valid[row]:
                        if report['reason'] == 'no_collision_free_grasp':
                            report['reason'] = 'no_reachable_grasp'
                        continue
                    report['reachable_candidates'] += 1
                    if index in accepted or tested.get(index, 0) >= self.config.grasp_spawn_max_candidates:
                        continue
                    tested[index] = tested.get(index, 0)+1
                    endpoints = (pre[row].clone(), grasp[row].clone(), lift[row].clone())
                    try:
                        self.check_paths(index, start[row], endpoints)
                    except MotionFailure as exc:
                        report['reason'] = str(exc)
                        continue
                    report.update(reason='accepted', candidate_index=candidate,
                        path_candidates_tested=tested[index])
                    result, metadata, selection = detections[index]
                    accepted[index] = dict(selection, grasps=result, detection_metadata=metadata,
                        batched_ik={candidate: endpoints}, grasp_remaining=[candidate],
                        spawn_report=histories[index])
                    if self.config.visualize_grasps:
                        from ..visualization.grasp_visualization import capture_grasp_scene
                        accepted[index]['grasp_view'] = capture_grasp_scene(
                            self.env, self.ctx, self.collector.robot, result, index)
                        accepted[index]['grasp_view']['detection_time'] = torch.tensor(0., dtype=torch.float64)
                    # Preserve reset-time physics, controllers and task timers;
                    # replace only the source pose in the initial checkpoint.
                    source = checkpoints[index].data['scene']['rigid_object']['manipulated_object']
                    source['root_pose'] = torch.tensor(self.pose(index), dtype=source['root_pose'].dtype)
                    source['root_velocity'].zero_()
                    items[index]['condition']['position'] = self.pose(index)[:3].tolist()
                    pending.remove(index)
            print(f'GRASP_SPAWN round={attempt+1} accepted={len(accepted)}/{len(checkpoints)} '
                  f'pending={len(pending)}', flush=True)
            progress = self.collector.directory/'spawn_progress.tmp'
            progress.write_text(json.dumps(dict(round=attempt+1, accepted=len(accepted),
                pending=len(pending), conditions=list(histories.values())), indent=2)+'\n')
            progress.replace(self.collector.directory/'spawn_progress.json')
        with (self.collector.directory/'spawn_checks.jsonl').open('a') as stream:
            for index, report in histories.items():
                report['accepted'] = index in accepted
                stream.write(json.dumps(report)+'\n')
        return accepted
