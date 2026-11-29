"""Independent throw conditions advanced together through one shared physics step.

Each environment runs its own grasp/lift/throw state machine as a generator that
yields the action it wants applied and suspends. The driver collects one action
per active environment, steps physics once for all of them, then lets each
session record its own slice and resume. Finished sessions are saved immediately;
slots reset together after the batch finishes to preserve contact history.

Cached-grasp wrist IK is batched across the active slots. In IK mode, pickup
and lift use only these batched endpoints; unsolved candidates are rejected.
Other motion modes retain collision validation and planner recovery. Throw
optimization runs between shared steps. The simulator stays alive across conditions.
"""
from dataclasses import asdict, replace
from copy import deepcopy
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat

from extdex_data_collection.autonomous.config import command_interval
from extdex_data_collection.autonomous.recording.checkpoint import ThrowCheckpoint
from extdex_data_collection.autonomous.recording.pickup_replay import PickupPrefix
from extdex_data_collection.autonomous.planning.dynamics import SerialArmModel
from extdex_data_collection.autonomous.planning.motion import (MotionPlanner, HybridMotion, IKMotion, CollisionCheckedIKMotion, MotionFailure, InvalidPickup,
                     validate_lift_geometry, validate_pickup_start)
from extdex_data_collection.autonomous.grasping.perception import grasp_wrist_pose, observe_grasps, create_grasp_detector, record_grasp_detection
from extdex_data_collection.autonomous.grasping.grasp_selection import grasp_candidate_indices, motion_candidates, discard_pickup, grasp_pool_exhausted
from extdex_data_collection.autonomous.recording.recording import AttemptRecorder, create_writer, env_slice
from extdex_data_collection.autonomous.collection.completion import LandingRest
from extdex_data_collection.autonomous.collection.scheduling import ConditionQueue
from extdex_data_collection.autonomous.collection.parallel_timing import BatchTiming
from extdex_data_collection.autonomous.collection.throwing import AttemptFailed
from extdex_data_collection.autonomous.objects.payload import (payload_properties, payload_mass, apply_payload_mass,
                      translate_payload_parts, payload_release_state)
from extdex_data_collection.autonomous.planning.throw_optimizer import (ThrowPlanner, PlanningFailure, quintic_segment,
                              average_drive_commands)
from extdex_data_collection.autonomous.planning.trajectory import backtracked_offsets, opening_error
from extdex_data_collection.autonomous.objects.target_motion import TargetMotion
from extdex_data_collection.autonomous.runtime.planning_budget import (
    PlanningBudget, PlanningBudgetExceeded, use_planning_budget)
from extdex_data_collection.autonomous.runtime.profiling import measure, timing_report


class ThrowSession:
    """One environment's rollout, expressed as a generator of actions.

    Every method that would advance physics yields instead. ``rollout`` drives
    the whole attempt; the caller resumes it once per shared step.
    """

    def __init__(self, collector, env_id, condition, condition_id, attempt_id,
                 target_offset, previous_offset, release_delay, initial_state):
        self.collector = collector
        self.env = collector.env
        self.ctx = collector.ctx
        self.config = collector.config
        self.env_id = env_id
        self.condition = condition
        self.condition_id = condition_id
        self.cache = collector.condition_cache[condition_id]
        self.condition_cache = self.cache
        self.robot, self.ids, self.wrist = collector.robot, collector.ids, collector.wrist
        self.interval = collector.interval
        self.attempt_optimizer_calls = 0
        self.planning_budget = PlanningBudget(self.config.planning_budget_s) if self.config.planning_budget_s else None
        self.bank_policy = None
        self.grasp_ready = False
        self.resumed = "pickup_prefix" in self.cache
        self.attempt_id = attempt_id
        self.target_offset = np.asarray(target_offset, dtype=float)
        self.previous_offset = None if previous_offset is None else np.asarray(previous_offset, dtype=float)
        self.adopted_offset = self.target_offset.copy()
        self.release_delay = release_delay
        self.recorder = AttemptRecorder(self.env, self.ctx, condition_id, attempt_id,
                                        self.config.seed + condition_id, env_id=env_id,
                                        initial_state=initial_state,
                                        record_depth=self.config.capture_profile == "full")
        self.recorder.episode.add("autonomous/manual_grasp",
                                  torch.tensor(self.config.grasp_source == "manual"))
        if 'spawn_report' in self.cache:
            self.recorder.episode.add('autonomous/grasp_spawn_json_utf8', torch.tensor(
                list(json.dumps(self.cache['spawn_report']).encode()), dtype=torch.uint8))
        self.saved = False
        self.release_state = None
        self.open_command_step = None
        self.measured_release_delay = None
        self.reason = None
        self.reselect_grasp = False
        self.finished = False
        self.landing_rest = LandingRest(self.env.step_dt, self.env.cfg.criteria.containment_s)
        self.held_action = self.action(self.q(), False)
        if self.config.throw_bank_mode != 'off':
            raise ValueError('Throw-bank execution is not included; use SLSQP with throw_bank_mode=off')
        if self.resumed:
            self.recorder.episode.data["autonomous"].update(deepcopy(self.cache["grasp_metadata"]))
        self.generator = self.rollout()

    # -- environment access, all scoped to this session's slot ----------------

    def q(self):
        return self.collector.robot.data.joint_pos[self.env_id, self.collector.ids].clone()

    def joint_velocity(self):
        return self.collector.robot.data.joint_vel[self.env_id, self.collector.ids]

    def action(self, q, closed):
        q = q.to(device=self.env.device, dtype=torch.float32)
        return torch.cat((q.to(device=self.env.device, dtype=torch.float32),
                          q.new_tensor([-1.0 if closed else 1.0]).float()))

    def model(self):
        return SerialArmModel.from_articulation(
            self.collector.robot, self.env_id, arm_joint_names=self.ctx.arm_joint_names,
            wrist_body_name=self.ctx.wrist_body_name,
            planning_device=getattr(self.env.cfg, "planning_device", None))

    # -- generator primitives -------------------------------------------------

    def step(self, action, phase):
        """Command one action for one shared physics step, then suspend."""
        if self.recorder.step % self.collector.interval == 0:
            if (self.held_action[6] < 0 and action[6] > 0
                    and self.ctx.progress.lifted[self.env_id] and self.open_command_step is None):
                self.open_command_step = self.recorder.step
            self.held_action = action.clone()
        yield self.held_action, phase

    def hold(self, seconds, closed, phase, target=None):
        action = self.action(self.q() if target is None else target, closed)
        for _ in range(round(seconds/self.env.step_dt)):
            yield from self.step(action, phase)

    def execute_path(self, positions, closed, phase):
        for q in positions:
            yield from self.step(self.action(q, closed), phase)
        # Keep the planned endpoint as the drive target while tracking error decays.
        action = self.action(positions[-1], closed)
        precise = phase in (1, 2) and self.config.grasp_source == "cylinder"
        settle_tolerance = .005 if precise else .01
        final_tolerance = .01 if precise else .025
        for index in range(round(self.config.motion_settle_timeout_s/self.env.step_dt)):
            yield from self.step(action, phase)
            if (index*self.env.step_dt >= 0.25 and (self.q()-positions[-1]).abs().max() < settle_tolerance
                    and self.joint_velocity().abs().max() < 0.05):
                break
        if (self.q()-positions[-1]).abs().max() > final_tolerance:
            error = float((self.q()-positions[-1]).abs().max())
            raise AttemptFailed(f"Motion tracking did not settle at phase {phase}: max joint error {error:.3f} rad")

    def record_plan_input(self, group, point, target, release_delay):
        for name, value in {"start_position": self.q(), "start_velocity": self.joint_velocity(),
                            "point_in_wrist": point, "opening_position": target,
                            "release_delay": point.new_tensor(release_delay)}.items():
            self.recorder.episode.add(f"autonomous/{group}/{name}", value.detach().cpu())

    def throw_target(self, root, offset):
        if getattr(self.env.cfg, 'target_goal', None) is not None:
            from ..objects.target_goal import target_point
            return target_point(self.ctx, root, offset, self.env_id)
        center, size = self.ctx.destination_volume()
        target = center[self.env_id].clone() if center.ndim > 1 else center.clone()
        target = target - root
        target[2] += size[2]/2 + self.ctx.spec.radius
        target[:2] += target.new_tensor(np.asarray(offset, dtype=float))
        return target

    # -- post-step bookkeeping, run by the driver after env.step -------------

    def observe(self, phase):
        if self.release_state is None and self.ctx.progress.detached[self.env_id]:
            self.release_state = payload_release_state(self.ctx, self.env_id)
            self.release_state[:3] -= self.env.scene.env_origins[self.env_id]
            if self.open_command_step is not None:
                self.measured_release_delay = ((self.recorder.step - self.open_command_step)
                                               * self.env.step_dt)
        if bool(self.ctx.success[self.env_id]):
            self.finished = True
            return
        if bool(self.ctx.failed[self.env_id]):
            reason = f"Task reported {self.ctx.status(self.env_id)}"
            if hasattr(self.ctx, "minimum_clearance"):
                clearance = float(self.ctx.minimum_clearance[self.env_id])
                criteria = self.env.cfg.criteria
                height = float(self.ctx.bounds[self.env_id, :, 2].mean())
                if clearance < -.001:
                    reason += f": contents penetrated cavity by {-clearance*1000:.3f} mm"
                elif height < criteria.table_height - criteria.bounds_drop:
                    reason += f": assembly fell below counter (height={height:.3f} m, phase={phase})"
                elif self.ctx.progress.elapsed[self.env_id]*self.env.step_dt >= criteria.timeout_s:
                    reason += f": timeout at phase {phase}"
            raise AttemptFailed(reason)
        if phase == 7:
            velocity = self.ctx.object.data.root_vel_w[self.env_id]
            if self.landing_rest.update(phase, bool(self.ctx.progress.released[self.env_id]),
                    float(velocity[:3].norm()), float(velocity[3:].norm()),
                    float(self.collector.robot.data.joint_vel[self.env_id].abs().max())):
                raise AttemptFailed("Object settled after release without satisfying task success")

    # -- the rollout ----------------------------------------------------------

    def measure_payload(self, model):
        robot = self.collector.robot
        wrist = self.collector.wrist
        i = self.env_id
        wrist_rotation = matrix_from_quat(robot.data.body_quat_w[i, wrist]).double()
        wrist_pos = robot.data.body_pos_w[i, wrist].double()
        object_pos = self.ctx.object.data.root_pos_w[i].double()
        object_rotation = matrix_from_quat(self.ctx.object.data.root_quat_w[i]).double()
        _, com, inertia = payload_properties(self.ctx, i)
        relative = wrist_rotation.T @ object_rotation
        center = wrist_rotation.T @ (object_pos - wrist_pos)
        return (replace(model, payload_inertia_wrist=relative @ inertia @ relative.T),
                center + relative @ com, center)

    def observe_grasps(self):
        result = observe_grasps(self.env, self.ctx, self.collector.robot, self.config,
                               self.collector.detector, self.env_id)
        from extdex_data_collection.autonomous.grasping.success_ranking import configure_ranking
        configure_ranking(self.env, self.ctx, self.collector.robot, self.config, result,
                          self.cache, self.recorder.episode.seed, self.env_id)
        from extdex_data_collection.autonomous.grasping.diverse_selection import configure_diverse_selection
        configure_diverse_selection(self.config, result, self.cache)
        if self.config.visualize_grasps:
            from extdex_data_collection.autonomous.visualization.grasp_visualization import capture_grasp_scene
            self.cache["grasp_view"] = capture_grasp_scene(
                self.env, self.ctx, self.collector.robot, result, self.env_id)
            self.cache["grasp_view"]["detection_time"] = torch.tensor(
                self.recorder.step*self.env.step_dt, dtype=torch.float64)
        return result

    def pickup(self):
        directory = self.collector.directory
        yield from self.hold(0.5, False, 0)
        if self.config.grasp_source == "cylinder":
            stable_steps = 0
            action = self.action(self.q(), False)
            for _ in range(round(9.5 / self.env.step_dt)):
                velocity = self.ctx.object.data.root_vel_w[self.env_id]
                stable = velocity[:3].norm() < .005 and velocity[3:].norm() < .15
                stable_steps = stable_steps + 1 if stable else 0
                if stable_steps >= round(.3 / self.env.step_dt):
                    break
                yield from self.step(action, 0)
            else:
                self.cache["grasp_remaining"] = []
                raise AttemptFailed("Tennis can did not settle before grasp observation")
            self.grasp_ready = True
            yield from self.step(action, 0)
        if 'spawn_report' in self.cache and not self.resumed:
            expected = self.cache['spawn_report']['attempts'][-1]['settled_pose']
            actual = self.collector.spawn_gate.pose(self.env_id)
            position_error = np.linalg.norm(actual[:3]-expected[:3])
            angle_error = 2*np.arccos(np.clip(abs(np.dot(actual[3:], expected[3:])), 0, 1))
            if position_error > .003 or angle_error > np.deg2rad(3):
                self.cache['grasp_remaining'] = []
                raise AttemptFailed('Pickup moved after spawn validation; cached path discarded')
        # An empty batch detection is a completed detection, not a cache miss.
        # Redetecting here bypasses batched IK and appends differently sized
        # candidate arrays to the same episode, breaking HDF5 finalization.
        if "grasps" not in self.cache:
            self.cache["grasps"] = deepcopy(self.observe_grasps())
            record_grasp_detection(self.recorder, self.config, self.collector.detector)
            self.cache["detection_metadata"] = deepcopy({
                key: value for key, value in self.recorder.episode.data["autonomous"].items()
                if key.startswith("grasp")})
        else:
            self.recorder.episode.data["autonomous"].update(deepcopy(self.cache["detection_metadata"]))
        grasps, source_rotation, source_position = self.cache["grasps"]
        from extdex_data_collection.autonomous.grasping.success_ranking import record_ranking
        record_ranking(self.recorder, self.cache)
        if getattr(self.config, "visualize_grasps", False):
            self.recorder.episode.add("autonomous/grasp_visualization", self.cache["grasp_view"])
        if not grasps:
            self.cache['grasp_remaining'] = []
            raise AttemptFailed(f"{self.config.grasp_source} found no grasp for the target object")
        # Ordinary corrections replay a validated pickup. If its loaded starting
        # pose becomes infeasible, discard it and resume candidate selection here.
        selected = None
        last_motion_error = None
        candidates = grasp_candidate_indices(self.cache, len(grasps), self.recorder.episode.seed)
        for detection_index, allow_fallback in motion_candidates(candidates, self.config.motion_source):
            fast = self.cache.get('batched_ik', {}).get(detection_index)
            if self.config.motion_source == 'ik' and fast is None:
                last_motion_error = 'Candidate has no feasible batched IK pickup/lift'
                continue
            grasp = grasps[detection_index]
            # Isolate cuRobo query state across candidates, including rejected IK.
            planner = self.collector.motion_planner(self.env_id, self.model(), False)
            if self.config.motion_source == "hybrid":
                planner.allow_fallback = allow_fallback
            pos, rot = grasp_wrist_pose(grasp, source_rotation, source_position,
                                        self.ctx.grasp_to_wrist_rotation, self.ctx.tcp_offset)
            approach = source_rotation @ grasp.rotation[:, 0]
            print(f"env {self.env_id}: planning {self.config.grasp_source} grasp "
                  f"{detection_index + 1}/{len(grasps)}", flush=True)
            planning_phase = "pregrasp"
            try:
                if fast is not None:
                    from ..planning.batched_grasp import checked_joint_path
                    try:
                        pickup_validator = (self.collector.spawn_gate.validator
                            if self.collector.spawn_gate is not None else planner)
                        pre = checked_joint_path(pickup_validator, self.q(), fast[0], self.env.step_dt)
                        final = checked_joint_path(pickup_validator, pre[-1], fast[1], self.env.step_dt)
                        checked_joint_path(pickup_validator, final[-1], fast[2], self.env.step_dt)
                        self.cache['batched_ik_path_hits'] = self.cache.get('batched_ik_path_hits', 0)+1
                    except MotionFailure:
                        if self.config.motion_source == 'ik':
                            raise
                        fast = None
                if fast is None:
                    pre = planner.plan(self.q(), pos - 0.10*approach, rot)
                    planning_phase = "final approach"
                    final = planner.plan(pre[-1], pos, rot)
                planning_phase = "lift preview"
                lift_pos = pos.copy()
                lift_pos[2] += self.config.lift_height
                if fast is None:
                    planner.plan(final[-1], lift_pos, rot)
            except (MotionFailure, PlanningFailure) as exc:
                last_motion_error = str(exc)
                print(f"Rejected grasp {detection_index + 1}/{len(grasps)} during {planning_phase}: {exc}", flush=True)
                continue
            selected = (grasp, pos, rot, pre, final)
            break
        if selected is None:
            raise AttemptFailed(f"No {self.config.grasp_source} candidate has a feasible pickup: {last_motion_error}")
        grasp, pos, rot, pre, final = selected
        self.recorder.episode.add("autonomous/grasp_index", torch.tensor(detection_index))
        if self.config.visualize_grasps:
            from extdex_data_collection.autonomous.visualization.grasp_visualization import record_selected_grasp
            record_selected_grasp(self.recorder, self.collector.robot, pos, rot,
                                  detection_index)
        self.recorder.episode.add("autonomous/grasp_position", torch.tensor(pos))
        self.recorder.episode.add("autonomous/grasp_rotation", torch.tensor(rot))
        self.recorder.episode.add("autonomous/grasp_width", torch.tensor(grasp.width))
        self.recorder.episode.add("autonomous/grasp_score", torch.tensor(grasp.score))
        yield from self.execute_path(pre, False, 1)
        yield from self.execute_path(final, False, 2)
        yield from self.hold(0.5, True, 3)
        if self.config.grasp_source == "cylinder":
            finger_ids, _ = self.robot.find_joints("finger_joint")
            closure = float(self.robot.data.joint_pos[self.env_id, finger_ids[0]])
            if closure > .4:
                raise AttemptFailed(f"Can pinch invalid: jaws overclosed ({closure:.3f} rad); reselect grasp")

        model, point, payload_center = self.measure_payload(self.model())
        planner = self.collector.motion_planner(self.env_id, model, True)
        lift_pos = pos.copy()
        lift_options = {}
        if getattr(self.env.cfg, "pickup_support_prims", ()):
            measured_pos, measured_rot = model.forward(self.q().to(model.reference_joint_positions))
            lift_pos, rot = measured_pos.cpu().numpy(), measured_rot.cpu().numpy()
            lift_options["vertical_only"] = True
        lift_pos[2] += self.config.lift_height
        if self.config.motion_source == 'ik':
            # Reuse the lift endpoint solved together with pregrasp and grasp.
            # Start from measured joints after closing; retain payload geometry
            # validation below, without launching an individual IK fallback.
            from ..planning.batched_grasp import checked_joint_path
            lift = checked_joint_path(planner, self.q(), fast[2], self.env.step_dt)
        else:
            lift = planner.plan(self.q(), lift_pos, rot, **lift_options)
        wrist_rotation = matrix_from_quat(
            self.collector.robot.data.body_quat_w[self.env_id, self.collector.wrist]).double()
        object_rotation = matrix_from_quat(self.ctx.object.data.root_quat_w[self.env_id]).double()
        validate_lift_geometry(model, lift, payload_center, wrist_rotation.T @ object_rotation,
                               self.ctx.spec, self.ctx.collision_world(),
                               pickup_supports=getattr(self.env.cfg, "pickup_support_prims", ()),
                               support_vertices=getattr(self.env.cfg, "object_support_vertices", ()))
        yield from self.execute_path(lift, True, 4)
        yield from self.hold(0.15, True, 4)
        if not bool(self.ctx.progress.lifted[self.env_id]):
            from extdex_data_collection.autonomous.collection.grasp_diagnostics import grasp_failure_reason
            raise AttemptFailed(grasp_failure_reason(
                self.env, self.ctx, matrix_from_quat(self.ctx.object.data.root_quat_w[self.env_id]), self.env_id))
        print(f"env {self.env_id} cond {self.condition_id} att {self.attempt_id}: lifted grasp verified",
              flush=True)

        while self.recorder.step % self.collector.interval:
            yield from self.step(self.action(self.q(), True), 4)
        if not bool(self.ctx.progress.lifted[self.env_id]) or bool(self.ctx.progress.detached[self.env_id]):
            raise AttemptFailed("Pickup did not retain a verified lifted grasp")

    def rollout(self):
        if not self.resumed:
            yield from self.pickup()
        else:
            prefix = self.cache["pickup_prefix"]
            prefix.record(self.recorder, replayed=True)
            print(f"env {self.env_id} CORRECTION replaying {len(prefix.phases)} pickup steps "
                  "from timestep zero", flush=True)
            try:
                for action, phase in prefix.commands(self.env.device):
                    yield from self.step(action, phase)
            except AttemptFailed as exc:
                raise InvalidPickup(f"Replayed pickup failed; reselect grasp: {exc}") from exc
        if not bool(self.ctx.progress.lifted[self.env_id]) or bool(self.ctx.progress.detached[self.env_id]):
            raise InvalidPickup("Replayed pickup did not retain a verified lifted grasp")
        self.recorder.episode.add("autonomous/throw_start_step", torch.tensor(self.recorder.step))
        directory = self.collector.directory
        model, point, payload_center = self.measure_payload(self.model())
        planner = self.collector.motion_planner(self.env_id, model, True)
        planner.attach_payload(payload_center.tolist(), self.ctx.spec.radius)
        validate_pickup_start(planner, self.q())
        if not self.resumed:
            self.cache["grasp_metadata"] = deepcopy({
                key: value for key, value in self.recorder.episode.data["autonomous"].items()
                if key.startswith("grasp")})
            self.cache["pickup_prefix"] = PickupPrefix.capture(self.recorder.episode, self.attempt_id)
            self.cache["pickup_prefix"].record(self.recorder, replayed=False)

        robot = self.collector.robot
        ids = self.collector.ids
        root = robot.data.root_pos_w[self.env_id] - self.env.scene.env_origins[self.env_id]
        optimizer = ThrowPlanner(
            model, joint_limits=robot.data.joint_pos_limits[self.env_id, ids],
            velocity_limits=robot.data.joint_vel_limits[self.env_id, ids],
            effort_limits=robot.data.joint_effort_limits[self.env_id, ids],
            stiffness=robot.data.joint_stiffness[self.env_id, ids],
            damping=robot.data.joint_damping[self.env_id, ids],
            table_height=float(self.env.cfg.criteria.table_height - root[2]),
            payload_radius=self.ctx.spec.radius, control_dt=self.env.step_dt,
            action_update_interval=self.collector.interval,
            collision_geometry=(replace(planner.collision_geometry, pair_chunk=512)
                                if self.config.use_collision_constraint else None),
            timing_weight=self.config.timing_weight, arrival_ratio=self.config.arrival_ratio)
        mass = payload_mass(self.ctx, self.env_id)

        trajectory = failure = None
        for attempted in backtracked_offsets(self.target_offset, self.previous_offset):
            if self.previous_offset is not None and np.allclose(attempted, self.previous_offset, atol=1e-6, rtol=0):
                failure = failure or PlanningFailure("Aim correction cannot improve on the previous failed throw")
                continue
            target = self.throw_target(root, attempted)
            try:
                plan_inputs = dict(
                    start_position=self.q(), start_velocity=self.joint_velocity(),
                    point_in_wrist=point, payload_mass=mass, opening_position=target,
                    release_delay=self.release_delay, warm_start=None,
                    target_motion=TargetMotion.snapshot(self.ctx, point, self.env_id))
                if self.bank_policy is None:
                    self.attempt_optimizer_calls += 1
                candidate = (optimizer.plan(**plan_inputs) if self.bank_policy is None else
                             self.bank_policy.plan(optimizer, planner, plan_inputs))
                planner.validate(candidate.position)
            except (PlanningFailure, MotionFailure) as exc:
                failure = exc
                continue
            trajectory = candidate
            self.adopted_offset = attempted.copy()
            break
        if trajectory is None:
            raise InvalidPickup(f"No feasible throw from this grasp after aim backtracking: {failure}") from failure
        print(f"env {self.env_id} cond {self.condition_id} att {self.attempt_id}: throw verified, "
              f"{trajectory.release_step} steps, {trajectory.planning_seconds:.1f} s planning, "
              f"target={[round(float(v), 3) for v in target]}", flush=True)
        self.record_plan_input("throw_input", point, target, self.release_delay)
        self.recorder.episode.add("autonomous/throw_parameters", torch.from_numpy(trajectory.parameters))
        if trajectory.opening_step is not None:
            self.release_delay = (trajectory.release_step-trajectory.opening_step-1)*self.env.step_dt
        open_step = max(0, trajectory.release_step - round(self.release_delay/self.env.step_dt) - 1)
        if open_step % self.collector.interval:
            raise PlanningFailure("Optimized opening is not aligned with the command clock")

        planner.detach_payload()
        optimizer.model = replace(model, payload_inertia_wrist=None)
        q0, v0 = trajectory.position[-1], trajectory.velocity[-1]
        brake = None
        for duration in (0.3, 0.5, 0.8):
            phase = torch.linspace(0, 1, round(duration/self.env.step_dt)+1,
                                   device=q0.device, dtype=q0.dtype)
            q, v, a = quintic_segment(q0, v0, q0 + v0*duration/2, torch.zeros_like(v0),
                                      q0.new_tensor(duration), phase)
            commands, torque = optimizer.drive_commands(q, v, a, payload_mass=q0.new_tensor(0.),
                                                        point_in_wrist=point)
            low, high = optimizer.joint_limits.unbind(-1)
            if ((torque.abs() <= optimizer.effort_limits).all() and (v.abs() <= optimizer.velocity_limits).all()
                    and (commands >= low).all() and (commands <= high).all()):
                try:
                    planner.validate(q)
                    brake = commands
                    break
                except MotionFailure:
                    continue
        if brake is None:
            raise InvalidPickup("No feasible post-release braking trajectory; reselect grasp")

        commands = average_drive_commands(torch.cat((trajectory.commands[1:], brake[1:])),
                                          self.collector.interval)
        for index, q in enumerate(commands):
            yield from self.step(self.action(q, index < open_step),
                                 5 if index < len(trajectory.commands)-1 else 6)
        action = self.action(self.q(), False)
        while not bool(self.ctx.success[self.env_id]):
            yield from self.step(action, 7)

    def advance(self):
        """Resume until the next action is requested; return (action, phase) or None."""
        if self.finished:
            return None
        try:
            with use_planning_budget(self.planning_budget):
                return next(self.generator)
        except StopIteration:
            self.finished = True
        except InvalidPickup as exc:
            self.reason = str(exc)
            self.reselect_grasp = True
            discard_pickup(self.cache)
            self.finished = True
        except (AttemptFailed, MotionFailure, PlanningFailure, PlanningBudgetExceeded) as exc:
            self.reason = str(exc)
            self.finished = True
        return None

    def result(self):
        success = bool(self.ctx.success[self.env_id])
        if not success and self.measured_release_delay is not None and self.measured_release_delay > .3:
            self.reselect_grasp = True
            discard_pickup(self.cache)
        residual = None
        if self.release_state is not None:
            root = self.robot.data.root_pos_w[self.env_id]-self.env.scene.env_origins[self.env_id]
            target = self.throw_target(root, [0., 0.])+root
            residual = opening_error(self.release_state.cpu().numpy(), target.cpu().numpy())
            self.recorder.episode.add("autonomous/release_state", self.release_state.detach().cpu())
        return {"condition_id": self.condition_id, "attempt_id": self.attempt_id,
                "throw_optimizer_calls": self.attempt_optimizer_calls,
                "batched_ik_path_hits": self.cache.get('batched_ik_path_hits', 0),
                "throw_bank": (self.bank_policy.outcome(success, self.condition_id, self.attempt_id, self.reason)
                               if self.bank_policy is not None else None),
                "env_id": self.env_id, "condition": self.condition, "success": success,
                "reason": self.reason,
                "reselect_grasp": self.reselect_grasp,
                "grasp_pool_exhausted": not success and grasp_pool_exhausted(self.cache),
                "proposed_target_offset": self.target_offset.tolist(),
                "target_offset": self.adopted_offset.tolist(),
                "commanded_release_delay": self.release_delay,
                "measured_release_delay": self.measured_release_delay,
                "opening_error_xy": None if residual is None else residual.tolist()}


class ParallelThrowingCollector:
    """Advance up to ``num_envs`` independent conditions through shared physics steps."""

    def __init__(self, env, config, *, detector=None, stop_requested=lambda: False):
        if getattr(config, 'grip_aware_throw', False) or getattr(config, 'record_grip_diagnostics', False):
            raise ValueError('Grip constraints/diagnostics currently require the single-environment collector')
        if hasattr(env.cfg, "dart"):
            raise ValueError("Dart throwing requires the single-environment collector; omit --parallel")
        if hasattr(env.cfg, "target_motion") and env.cfg.target_motion.get("drive") != "velocity":
            raise ValueError("Parallel moving-target throwing requires a velocity-driven destination")
        goal = getattr(env.cfg, 'target_goal', None) or {}
        if goal.get('kind', 'container') != 'container' or goal.get('physics', 'rigid') != 'rigid':
            raise ValueError('Parallel collection requires a rigid container target')
        self.env, self.config = env, config
        self.stop_requested = stop_requested
        self.ctx = env.reward_manager.get_term_cfg("task_context").func
        if self.ctx.action_schema != "absolute_arm_joints_6_gripper_sign_v2":
            raise ValueError("This throwing strategy requires absolute joints and gripper sign")
        self.detector = detector if detector is not None else create_grasp_detector(config, env.device)
        self.robot = env.scene["robot"]
        self.ids, _ = self.robot.find_joints(self.ctx.arm_joint_names, preserve_order=True)
        self.wrist = self.robot.find_bodies(self.ctx.wrist_body_name)[0][0]
        self.interval = command_interval(env.step_dt, config.action_hz)
        self.directory = Path(config.output_dir)
        self.condition_cache = {}
        self.bank_usage = {}
        self.planners = {}
        self.planner_builds = self.planner_reuses = 0
        if config.grasp_bank_mode != 'off':
            from ..grasping.object_bank import prepare_bank
            prepare_bank(env, config, self.detector)
        if config.throw_bank_mode != 'off' and config.throw_bank_backend != 'physical_cem':
            raise ValueError('Parallel throw banks require the physical_cem backend')
        if config.use_preparation:
            raise ValueError('Parallel collection requires use_preparation=False')
        self.ik_model = SerialArmModel.from_articulation(self.robot, 0,
            arm_joint_names=self.ctx.arm_joint_names, wrist_body_name=self.ctx.wrist_body_name)
        self.spawn_gate = None
        if config.grasp_aware_spawn:
            from ..grasping.spawn_gate import GraspAwareSpawn
            self.spawn_gate = GraspAwareSpawn(self)

    def motion_planner(self, env_id, model, closed):
        """Reuse calibrated collision planners only while fixed-link geometry matches."""
        if (self.config.motion_source == 'ik' and not closed
                and getattr(self.config, 'ik_pickup_collision_check', False)):
            fixed = [i for i in range(self.robot.num_joints) if i not in self.ids]
            fingers = self.robot.data.joint_pos[env_id, fixed].clone()
            key = (env_id, 'checked_ik')
            cached = self.planners.get(key)
            if cached is not None and torch.allclose(cached[0], fingers, atol=1e-5, rtol=0):
                return cached[1]
            planner = CollisionCheckedIKMotion(model, self.robot, self.ctx,
                self.directory/f'robot_{env_id}_checked_ik', self.env.step_dt, env_id=env_id)
            self.planners[key] = (fingers, planner)
            return planner
        if self.config.motion_source != 'curobo':
            builder = HybridMotion if self.config.motion_source == 'hybrid' else IKMotion
            return builder(model, self.robot, self.ctx,
                           self.directory/f'robot_{env_id}_{closed}', self.env.step_dt)
        # A slot executes one gripper state at a time. Retaining both planners
        # doubles the cuRobo solver buffers without enabling additional work.
        self.planners.pop((env_id, not closed), None)
        fixed = [i for i in range(self.robot.num_joints) if i not in self.ids]
        fingers = self.robot.data.joint_pos[env_id, fixed].clone()
        key = (env_id, closed)
        cached = self.planners.get(key)
        if cached is not None and torch.allclose(cached[0], fingers, atol=1e-5, rtol=0):
            planner = cached[1]
            planner.detach_payload()
            self.planner_reuses += 1
            return planner
        self.planners.pop(key, None)
        del cached
        # Collect unreachable solver objects before allocating new buffers.
        gc.collect()
        planner = MotionPlanner(model, self.robot, self.ctx,
            self.directory/f'robot_{env_id}_{"closed" if closed else "open"}', self.env.step_dt,
            env_id=env_id, use_cuda_graph=self.config.curobo_cuda_graph,
            self_collision_opt=self.config.curobo_self_collision_opt)
        self.planners[key] = (fingers, planner)
        self.planner_builds += 1
        return planner

    def prepare_grasps(self, sessions):
        """Detect grasps and batch IK endpoints for the IK/hybrid backends."""
        from ..planning.batched_grasp import solve_batch
        ready = [s for s in sessions.values() if not s.finished and not s.resumed
                 and (s.grasp_ready if self.config.grasp_source == 'cylinder'
                      else s.recorder.step >= round(.5/self.env.step_dt)) and 'grasps' not in s.cache]
        rows, starts, positions, rotations, approaches = [], [], [], [], []
        for session in ready:
            session.cache['grasps'] = deepcopy(session.observe_grasps())
            record_grasp_detection(session.recorder, self.config, self.detector)
            session.cache['detection_metadata'] = deepcopy({k:v for k,v in
                session.recorder.episode.data['autonomous'].items() if k.startswith('grasp')})
            grasps, source_rotation, source_position = session.cache['grasps']
            for index, grasp in enumerate(grasps):
                position, rotation = grasp_wrist_pose(grasp, source_rotation, source_position,
                    self.ctx.grasp_to_wrist_rotation, self.ctx.tcp_offset)
                rows.append((session, index)); starts.append(session.q())
                positions.append(position); rotations.append(rotation)
                approaches.append(source_rotation @ grasp.rotation[:, 0])
        # cuRobo plans the pickup paths itself; keep batched IK shortcuts for
        # the IK/hybrid modes so solver time-parameterization is not bypassed.
        if not rows or self.config.motion_source == 'curobo':
            return
        start = torch.stack(starts).to(self.ik_model.reference_joint_positions)
        pos, rot, approach = [start.new_tensor(np.asarray(v)) for v in (positions, rotations, approaches)]
        limits = self.robot.data.joint_pos_limits[0, self.ids]
        qpre, okpre = solve_batch(self.ik_model, start, pos-.1*approach, rot, limits)
        qgrasp, okgrasp = solve_batch(self.ik_model, qpre, pos, rot, limits)
        qlift, oklift = solve_batch(self.ik_model, qgrasp,
            pos+pos.new_tensor([0., 0., self.config.lift_height]), rot, limits)
        valid = okpre & okgrasp & oklift
        for row, (session, index) in enumerate(rows):
            if bool(valid[row]):
                session.cache.setdefault('batched_ik', {})[index] = (qpre[row], qgrasp[row], qlift[row])
        # Unsolved candidates remain available to the full cuRobo solver: local
        # DLS failure is not a proof of unreachability.
        for session in ready:
            order = session.cache.get('grasp_order', list(range(len(session.cache['grasps'][0]))))
            solved = session.cache.get('batched_ik', {})
            session.cache['grasp_order'] = sorted(order, key=lambda i: i not in solved)
        print(f'BATCHED_GRASP_IK: {int(valid.sum())}/{len(rows)} candidates across {len(ready)} slots', flush=True)

    def start_batch(self, items):
        """Reset every slot of a batch in one pass, as the reference oracle does.

        Separate per-slot reset/forward/update cycles were leaving the shared
        contact sensor inconsistent, which cost the release detection the state it
        needs to compute a landing residual. One reset for the whole batch keeps
        every slot's sensor history aligned.
        """
        env_ids = sorted(items)
        fresh_ids = [index for index in env_ids if items[index]["condition_id"] not in self.condition_cache]
        if fresh_ids:
            fresh = torch.tensor(fresh_ids, device=self.env.device)
            self.env.reset(seed=self.config.seed + items[fresh_ids[0]]["condition_id"], env_ids=fresh)
            if self.config.randomize_conditions:
                for index in fresh_ids:
                    apply_payload_mass(self.ctx, items[index]["condition"]["mass"], env_id=index)
                state = self.ctx.object.data.default_root_state[fresh].clone()
                state[:, :3] = (state.new_tensor([items[i]["condition"]["position"] for i in fresh_ids])
                                + self.env.scene.env_origins[fresh])
                for row, index in enumerate(fresh_ids):
                    translate_payload_parts(self.ctx, state[row, :3]-self.ctx.object.data.root_pos_w[index], index)
                self.ctx.object.write_root_state_to_sim(state, env_ids=fresh)
            self.env.scene.write_data_to_sim()
            self.env.sim.forward()
            self.env.scene.update(0.0)
            initial_checkpoints = ThrowCheckpoint.capture_batch(self.env, self.ctx, fresh_ids)
            accepted = None
            if self.spawn_gate is not None:
                accepted = self.spawn_gate.sample(items, initial_checkpoints)
                for index in list(fresh_ids):
                    if index not in accepted:
                        items.pop(index)
                        fresh_ids.remove(index)
                env_ids = sorted(items)
            for index in fresh_ids:
                item = items[index]
                if not self.config.randomize_conditions:
                    item["condition"]["mass"] = payload_mass(self.ctx, index)
                    item["condition"]["position"] = (self.ctx.object.data.root_pos_w[index]
                                                       - self.env.scene.env_origins[index]).tolist()
                if accepted is not None:
                    item['condition']['position'] = initial_checkpoints[index].data['scene'][
                        'rigid_object']['manipulated_object']['root_pose'][:3].tolist()
                self.condition_cache[item["condition_id"]] = {
                    "initial": initial_checkpoints[index]}
                if accepted is not None:
                    self.condition_cache[item['condition_id']].update(accepted[index])
        if not env_ids:
            return {}
        checkpoints = {}
        for index in env_ids:
            cache = self.condition_cache[items[index]["condition_id"]]
            checkpoints[index] = cache["initial"]
        errors = ThrowCheckpoint.restore_batch(self.env, self.ctx, checkpoints)
        scene_state = self.env.scene.get_state(is_relative=True)
        sessions = {}
        for env_id in env_ids:
            item = items[env_id]
            sessions[env_id] = ThrowSession(
                self, env_id, item["condition"], item["condition_id"], item["attempt_id"],
                item["offset"], item["previous_offset"], item["release_delay"],
                env_slice(scene_state, env_id))
            checkpoints[env_id].record_initial(sessions[env_id].recorder, errors[env_id])
        return sessions

    def run(self):
        directory = self.directory
        directory.mkdir(parents=True, exist_ok=False)
        manifest = {"config": asdict(self.config), "task": self.config.task,
                    "num_envs": self.env.num_envs, "status": "running"}
        (directory/"manifest.json").write_text(json.dumps(manifest, indent=2))
        writer = create_writer(directory/"dataset.hdf5", self.config, self.env, self.ctx)
        queue = ConditionQueue(self.config, self.env.cfg.scene.manipulated_object.init_state.pos)
        results = []
        started = time.perf_counter()
        error = None
        sessions = {}
        items = {}
        shared_steps = 0
        try:
            for env_id in range(self.env.num_envs):
                item = queue.take()
                if item is None:
                    break
                items[env_id] = item
            sessions = self.start_batch(items)
            batch_timing = BatchTiming(sessions)
            batch_results = {}
            print(f"Parallel collection: {len(sessions)} slots, {self.config.num_episodes} conditions",
                  flush=True)
            while (sessions or queue.pending) and not self.stop_requested():
                if not sessions:
                    # A whole preflight batch can be rejected. Continue to the
                    # next conditions without recording synthetic episodes.
                    items = {}
                    for env_id in range(self.env.num_envs):
                        item = queue.take()
                        if item is not None:
                            items[env_id] = item
                    sessions = self.start_batch(items)
                    batch_timing = BatchTiming(sessions)
                    batch_results = {}
                    continue
                self.prepare_grasps(sessions)
                actions = self.env.action_manager.action.clone()
                active = []
                for env_id, session in list(sessions.items()):
                    command = session.advance()
                    if session.finished:
                        batch_timing.finish(env_id)
                    if command is None:
                        continue
                    action, phase = command
                    actions[env_id] = action
                    # Observations must be recorded before the shared step, so every
                    # episode keeps the dataset's pre-action obs / post-action state
                    # contract that replay depends on.
                    session.recorder.before(action, phase)
                    active.append((env_id, phase))
                if active:
                    with measure('simulation_step'):
                        self.env.step(actions)
                    shared_steps += 1
                    # Reading the entire shared scene for every recorder scales
                    # quadratically with the number of parallel environments.
                    recorded_state = self.env.scene.get_state(is_relative=True)
                    for env_id, phase in active:
                        session = sessions[env_id]
                        session.recorder.after(state=env_slice(recorded_state, env_id))
                        try:
                            session.observe(phase)
                        except AttemptFailed as exc:
                            session.reason = str(exc)
                            session.finished = True
                        if session.finished:
                            batch_timing.finish(env_id)
                    if shared_steps % 240 == 0:
                        (directory/'progress.json').write_text(json.dumps(dict(shared_steps=shared_steps,
                            slots=[dict(env_id=i, condition=s.condition_id, attempt=s.attempt_id,
                                        recorded_steps=s.recorder.step, finished=s.finished)
                                   for i,s in sessions.items()]), indent=2)+'\n')
                for env_id, session in list(sessions.items()):
                    if not session.finished or session.saved:
                        continue
                    batch_timing.begin_save(env_id)
                    result = session.result()
                    queue.retire(items[env_id], result)
                    results.append(result)
                    batch_results[env_id] = result
                    print(json.dumps(result), flush=True)
                    writer.write_episode(session.recorder.finish(result["success"]))
                    writer.flush()
                    session.saved = True
                    batch_timing.save(env_id)
                    if self.config.success_target and len(queue.succeeded) >= self.config.success_target:
                        break
                if self.config.success_target and len(queue.succeeded) >= self.config.success_target:
                    break
                # Save finished episodes immediately, but reset only in lockstep:
                # resetting a slot refreshes contacts for its mid-throw neighbours.
                if not all(session.finished for session in sessions.values()):
                    continue
                with (directory/'parallel_waits.jsonl').open('a') as wait_log:
                    for env_id, timing in batch_timing.report().items():
                        result = batch_results[env_id]
                        result['parallel_timing'] = timing
                        wait_log.write(json.dumps(dict(env_id=env_id,
                            condition_id=items[env_id]['condition_id'],
                            attempt_id=items[env_id]['attempt_id'], **timing))+'\n')
                self._summary(directory, results, len(queue.succeeded), started, None)
                next_items = {}
                for env_id, item in items.items():
                    retry = queue.take(condition_id=item["condition_id"])
                    if retry is not None:
                        next_items[env_id] = retry
                    else:
                        self.condition_cache.pop(item["condition_id"], None)
                sessions.clear()
                items = next_items
                for env_id in range(self.env.num_envs):
                    if env_id in items:
                        continue
                    item = queue.take()
                    if item is not None:
                        items[env_id] = item
                if items:
                    sessions = self.start_batch(items)
                    batch_timing = BatchTiming(sessions)
                    batch_results = {}
        except BaseException as exc:
            error = str(exc)
            raise
        finally:
            writer.close()
            self._summary(directory, results, len(queue.succeeded), started, error)
            manifest["status"] = ("complete" if len(queue.succeeded) >= (self.config.success_target or self.config.num_episodes)
                                 and error is None else "incomplete")
            (directory/"manifest.json").write_text(json.dumps(manifest, indent=2))
        return len(queue.succeeded) >= (self.config.success_target or self.config.num_episodes)

    def _summary(self, directory, results, successes, started, error):
        summary = {"requested": self.config.success_target or self.config.num_episodes, "successes": successes,
                   "persistent_simulator": True, "planner_builds": self.planner_builds,
                   "planner_reuses": self.planner_reuses,
                   "num_envs": self.env.num_envs, "attempts": results,
                   "elapsed_s": time.perf_counter()-started, "error": error,
                   "timings": timing_report()}
        temporary = directory/"summary.tmp"
        temporary.write_text(json.dumps(summary, indent=2))
        temporary.replace(directory/"summary.json")
