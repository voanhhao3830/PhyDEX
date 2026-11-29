"""First single-environment autonomous grasp-and-throw collection pipeline."""
from dataclasses import replace
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import time
import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat
from extdex_data_collection.autonomous.config import command_interval
from extdex_data_collection.autonomous.runtime.profiling import measure, stage, timing_report
from extdex_data_collection.autonomous.runtime.planning_budget import planning_budget, PlanningBudgetExceeded
from extdex_data_collection.autonomous.recording.checkpoint import ThrowCheckpoint
from extdex_data_collection.autonomous.recording.pickup_replay import PickupPrefix
from extdex_data_collection.autonomous.planning.dynamics import SerialArmModel
from extdex_data_collection.autonomous.planning.motion import (MotionPlanner, HybridMotion, IKMotion, MotionFailure, InvalidPickup,
                     validate_lift_geometry, validate_pickup_start)
from extdex_data_collection.autonomous.grasping.perception import create_grasp_detector, observe_grasps, grasp_wrist_pose, record_grasp_detection
from extdex_data_collection.autonomous.grasping.grasp_selection import grasp_candidate_indices, motion_candidates, discard_pickup, grasp_pool_exhausted
from extdex_data_collection.autonomous.recording.recording import AttemptRecorder, create_writer
from extdex_data_collection.autonomous.collection.completion import LandingRest
from extdex_data_collection.autonomous.collection.correction import Evaluation, make_correction
from extdex_data_collection.autonomous.collection.scheduling import sample_condition, collection_finished
from extdex_data_collection.autonomous.planning.throw_optimizer import ThrowPlanner, PlanningFailure, quintic_segment, average_drive_commands
from extdex_data_collection.autonomous.planning.trajectory import backtracked_offsets
from extdex_data_collection.autonomous.objects.target_motion import TargetMotion, interception_state
from extdex_data_collection.autonomous.objects.flight_obstacles import task_flight_wall
from extdex_data_collection.autonomous.objects.aperture import task_aperture
from extdex_data_collection.autonomous.objects.dart import task_dart, dart_error
from extdex_data_collection.autonomous.objects.payload import (payload_properties, payload_mass, apply_payload_mass,
                      translate_payload_parts, payload_release_state)


class AttemptFailed(RuntimeError):
    pass


# Escalating weights on (preparation posture - lifted pose) for the preparation solve.
# The first reproduces the unconstrained posture; later ones trade throw quality for a
# shorter loaded move that cuRobo can plan.
PREPARATION_ANCHORS = (0.005, 0.05, 0.25)

def apply_mass(obj, mass, env_id=0):
    """Shared collection/replay convention: PhysX-rounded mass before inertia scaling."""
    masses = obj.root_physx_view.get_masses().cpu().clone()
    inertia = obj.root_physx_view.get_inertias().cpu().clone()
    masses[env_id] = mass
    inertia[env_id] = obj.data.default_inertia[env_id].cpu() * (masses[env_id] / obj.data.default_mass[env_id].cpu())
    ids = torch.tensor([env_id], dtype=torch.int32)
    obj.root_physx_view.set_masses(masses, ids)
    obj.root_physx_view.set_inertias(inertia, ids)


class ThrowingCollector:
    def __init__(self, env, config, *, detector=None):
        if config.grasp_aware_spawn:
            raise ValueError('grasp_aware_spawn requires the parallel collector (num_envs >= 2)')
        if env.num_envs != 1:
            raise ValueError("Initial implementation supports one environment; parallel scheduling is a later step")
        if hasattr(env.cfg, "dart") and config.use_preparation:
            raise ValueError("Dart throwing currently requires use_preparation: false")
        self.env, self.config = env, config
        self.ctx = env.reward_manager.get_term_cfg("task_context").func
        if getattr(config, 'grip_aware_throw', False):
            from extdex_data_collection.autonomous.objects.payload import payload_bodies
            if (len(payload_bodies(self.ctx)) != 1 or getattr(env, 'fluid_payload', None) is not None
                    or getattr(env.cfg, 'payload_articulation', False)):
                raise ValueError('grip_aware_throw requires a single rigid payload')
        if self.ctx.action_schema != "absolute_arm_joints_6_gripper_sign_v2":
            raise ValueError("This throwing strategy requires absolute joints and gripper sign")
        self.robot = env.scene["robot"]
        self.ids, _ = self.robot.find_joints(self.ctx.arm_joint_names, preserve_order=True)
        self.wrist = self.robot.find_bodies(self.ctx.wrist_body_name)[0][0]
        self.interval = command_interval(env.step_dt, config.action_hz)
        self.detector = detector if detector is not None else create_grasp_detector(config, env.device)
        self.recorder = None
        self.release_state = None
        self.release_target = None
        self.release_target_motion = None
        self.open_command_step = None
        self.measured_release_delay = None
        self.adopted_offset = np.zeros(2)
        self.condition_cache = {}
        self.bank_policy = None
        if config.grasp_bank_mode != 'off' or config.throw_bank_mode != 'off':
            from extdex_data_collection.autonomous.objects.payload import payload_bodies
            if config.throw_bank_mode != 'off' and (
                    len(payload_bodies(self.ctx)) != 1 or getattr(env, 'fluid_payload', None) is not None
                    or getattr(env.cfg, 'payload_articulation', False)):
                raise ValueError('Throw bank integration supports single rigid payloads only')
            from extdex_data_collection.autonomous.grasping.object_bank import prepare_bank
            prepare_bank(env, config, self.detector)
        if config.throw_bank_mode != 'off':
            raise ValueError('Throw-bank execution is not included; use SLSQP with throw_bank_mode=off')

    def q(self):
        return self.robot.data.joint_pos[0, self.ids].clone()

    def hole_goal(self, root, reference):
        from extdex_data_collection.autonomous.objects.target_goal import task_hole
        return task_hole(self.ctx, root, reference)

    def model(self):
        return SerialArmModel.from_articulation(self.robot, arm_joint_names=self.ctx.arm_joint_names,
                                               wrist_body_name=self.ctx.wrist_body_name,
                                               planning_device=getattr(self.env.cfg, "planning_device", None))

    def measure_payload(self, model):
        """Refresh the rigid grasp after a physical move, including contact slip."""
        wrist_rotation = matrix_from_quat(self.robot.data.body_quat_w[0, self.wrist]).double()
        wrist_pos = self.robot.data.body_pos_w[0, self.wrist].double()
        object_pos = self.ctx.object.data.root_pos_w[0].double()
        object_rotation = matrix_from_quat(self.ctx.object.data.root_quat_w[0]).double()
        _, com, inertia = payload_properties(self.ctx)
        relative_rotation = wrist_rotation.T @ object_rotation
        center = wrist_rotation.T @ (object_pos-wrist_pos)
        point = center + relative_rotation @ com
        reference = model.reference_joint_positions
        return (replace(model, payload_inertia_wrist=(relative_rotation @ inertia @ relative_rotation.T).to(reference)),
                point.to(reference), center.to(reference))

    def record_plan_input(self, group, point, target, release_delay):
        for name, value in {"start_position": self.q(),
                            "start_velocity": self.robot.data.joint_vel[0, self.ids],
                            "point_in_wrist": point, "opening_position": target,
                            "release_delay": point.new_tensor(release_delay)}.items():
            self.recorder.episode.add(f"autonomous/{group}/{name}", value.detach().cpu())
        motion = TargetMotion.snapshot(self.ctx, point)
        if motion is not None:
            self.recorder.episode.add(f"autonomous/{group}/target_motion", motion.record())
            self.recorder.episode.add(f"autonomous/{group}/simulation_time",
                self.env.episode_length_buf[0].detach().cpu().double() * self.env.step_dt)

    def action(self, q, closed):
        q = q.to(device=self.env.device, dtype=torch.float32)
        return torch.cat((q.to(device=self.env.device, dtype=torch.float32),
                          q.new_tensor([-1.0 if closed else 1.0]).float()))

    def step(self, action, phase):
        if self.recorder.step % self.interval == 0:
            if (self.held_action[6] < 0 and action[6] > 0 and self.ctx.progress.lifted[0]
                    and self.open_command_step is None):
                self.open_command_step = self.recorder.step
            self.held_action = action.clone()
        self.recorder.before(self.held_action, phase)
        with measure("simulation_step"):
            self.env.step(self.held_action[None])
        self.recorder.after()
        if getattr(self.config, 'grip_aware_throw', False) or getattr(self.config, 'record_grip_diagnostics', False):
            from extdex_data_collection.autonomous.collection.grip_measurement import observe_grip
            observe_grip(self, phase)
        if self.release_state is None and self.ctx.progress.detached[0]:
            self.release_state = payload_release_state(self.ctx)
            self.release_state[:3] -= self.env.scene.env_origins[0]
            self.release_target = self.throw_target(torch.zeros_like(self.release_state[:3]), [0., 0.])
            self.release_target_motion = TargetMotion.snapshot(self.ctx, self.release_state)
            if self.open_command_step is not None:
                self.measured_release_delay = (self.recorder.step-self.open_command_step)*self.env.step_dt
        if bool(self.ctx.failed[0]):
            raise AttemptFailed(f"Task reported {self.ctx.status()}")
        if phase == 7 and not bool(self.ctx.success[0]):
            velocity = self.ctx.object.data.root_vel_w[0]
            if self.landing_rest.update(phase, bool(self.ctx.progress.released[0]),
                    float(velocity[:3].norm()), float(velocity[3:].norm()),
                    float(self.robot.data.joint_vel[0].abs().max())):
                raise AttemptFailed("Object settled after release without satisfying task success")

    def hold(self, seconds, closed, phase, target=None):
        action = self.action(self.q() if target is None else target, closed)
        for _ in range(round(seconds/self.env.step_dt)):
            self.step(action, phase)

    def execute_path(self, positions, closed, phase):
        positions = positions.to(self.robot.data.joint_pos)
        improved = getattr(self.config, "pickup_reliability", False) and phase in (1, 2, 4)
        if improved:
            from extdex_data_collection.autonomous.planning.pickup_timing import slow_pickup_path
            positions = slow_pickup_path(positions, 0.5)
        for q in positions:
            self.step(self.action(q, closed), phase)
        # Keep the planned endpoint as the drive target while tracking error decays.
        # Re-anchoring at measured q would preserve lag from the moving trajectory.
        action = self.action(positions[-1], closed)
        settle_time = max(4.0, self.config.motion_settle_timeout_s) if improved else self.config.motion_settle_timeout_s
        for index in range(round(settle_time/self.env.step_dt)):
            self.step(action, phase)
            if (index*self.env.step_dt >= 0.25 and (self.q()-positions[-1]).abs().max() < 0.01
                    and self.robot.data.joint_vel[0, self.ids].abs().max() < 0.05):
                break
        if (self.q()-positions[-1]).abs().max() > 0.025:
            error = float((self.q()-positions[-1]).abs().max())
            raise AttemptFailed(f"Motion tracking did not settle at phase {phase}: max joint error {error:.3f} rad")

    @stage("grasp_detection")
    def observe_grasps(self):
        result = observe_grasps(self.env, self.ctx, self.robot, self.config, self.detector)
        from extdex_data_collection.autonomous.grasping.success_ranking import configure_ranking
        configure_ranking(self.env, self.ctx, self.robot, self.config, result,
                          self.condition_cache, self.recorder.episode.seed)
        from extdex_data_collection.autonomous.grasping.diverse_selection import configure_diverse_selection
        configure_diverse_selection(self.config, result, self.condition_cache)
        if self.config.visualize_grasps:
            from extdex_data_collection.autonomous.visualization.grasp_visualization import capture_grasp_scene
            self.condition_cache["grasp_view"] = capture_grasp_scene(
                self.env, self.ctx, self.robot, result)
            self.condition_cache["grasp_view"]["detection_time"] = torch.tensor(
                self.recorder.step*self.env.step_dt, dtype=torch.float64)
        return result

    def throw_target(self, root, offset):
        """Opening point above the destination box, shifted by an aim correction."""
        if getattr(self.env.cfg, 'target_goal', None) is not None:
            from extdex_data_collection.autonomous.objects.target_goal import target_point
            return target_point(self.ctx, root, offset)
        if hasattr(self.ctx, "throw_target"):
            return self.ctx.throw_target(root, offset)
        center, size = self.ctx.destination_volume()
        target = center.clone() - root
        target[2] += size[2]/2 + self.ctx.spec.radius
        target[:2] += target.new_tensor(np.asarray(offset, dtype=float))
        return target

    @stage("reset")
    def reset_pickup(self, condition, index):
        if "initial" in self.condition_cache:
            return self.condition_cache["initial"].restore(self.env, self.ctx)
        self.env.reset(seed=self.config.seed + index)
        if getattr(self.env, 'target_cloth', None) is not None:
            self.env.target_cloth.reset()
        if self.config.randomize_conditions:
            apply_payload_mass(self.ctx, condition["mass"])
            pose = self.ctx.object.data.default_root_state[0, :7].clone()
            pose[:3] = pose.new_tensor(condition["position"]) + self.env.scene.env_origins[0]
            translate_payload_parts(self.ctx, pose[:3]-self.ctx.object.data.root_pos_w[0])
            self.ctx.object.write_root_pose_to_sim(pose[None],
                                                   env_ids=torch.tensor([0], device=self.env.device))
        self.env.sim.forward()
        self.env.scene.update(0.0)
        if not self.config.randomize_conditions:
            # Whatever the scene and its domain randomization settled on is the
            # condition; report that rather than a nominal the collector never applied.
            condition["mass"] = payload_mass(self.ctx)
            condition["position"] = (self.ctx.object.data.root_pos_w[0]
                                     - self.env.scene.env_origins[0]).tolist()
        self.env.obs_buf = self.env.observation_manager.compute()
        self.condition_cache["initial"] = ThrowCheckpoint.capture(self.env, self.ctx)
        return self.condition_cache["initial"].restore(self.env, self.ctx)

    @stage("pickup")
    def pickup(self, directory, attempt):
        self.held_action = self.action(self.q(), False)
        self.hold(0.5, False, 0)
        if "grasps" not in self.condition_cache or not self.condition_cache["grasps"][0]:
            self.condition_cache["grasps"] = deepcopy(self.observe_grasps())
        grasps, source_rotation, source_position = self.condition_cache["grasps"]
        record_grasp_detection(self.recorder, self.config, self.detector)
        from extdex_data_collection.autonomous.grasping.success_ranking import record_ranking
        record_ranking(self.recorder, self.condition_cache)
        if getattr(self.config, "visualize_grasps", False):
            self.recorder.episode.add("autonomous/grasp_visualization", self.condition_cache["grasp_view"])
        if not grasps:
            raise AttemptFailed(f"{self.config.grasp_source} found no grasp for the target object")
        builder = (HybridMotion if self.config.motion_source == "hybrid" else
                   MotionPlanner if self.config.motion_source == "curobo" else IKMotion)
        if getattr(self.config, "curobo_cuda_graph", False):
            builder = partial(builder, use_cuda_graph=True)
        if not getattr(self.config, "curobo_self_collision_opt", True):
            builder = partial(builder, self_collision_opt=False)
        # Pickup failures precede correction: establish one physically usable
        # grasp from the cached detections. Once its action prefix is saved,
        # correction attempts replay those commands instead of planning pickup.
        candidates = grasp_candidate_indices(self.condition_cache, len(grasps), self.recorder.episode.seed)
        selected = None
        last_motion_error = None
        for candidate_index, (detection_index, allow_fallback) in enumerate(
                motion_candidates(candidates, self.config.motion_source), start=1):
            grasp = grasps[detection_index]
            # Rejected cuRobo queries can poison subsequent IK queries even
            # after reset(reset_seed=True). Give each candidate a fresh solve
            # context; selection order must not change a pose's feasibility.
            planner = builder(self.model(), self.robot, self.ctx, directory / "open_robot", self.env.step_dt)
            planner.precheck_start = getattr(self.config, "pickup_reliability", False)
            if planner.precheck_start and candidate_index == 1 and self.config.motion_source == "curobo":
                try:
                    planner.validate(self.q()[None])
                except MotionFailure as exc:
                    raise InvalidPickup(f"Pickup initial pose is invalid before grasp planning: {exc}") from exc
            if self.config.motion_source == "hybrid":
                planner.allow_fallback = allow_fallback
            pos, rot = grasp_wrist_pose(grasp, source_rotation, source_position,
                                       self.ctx.grasp_to_wrist_rotation, self.ctx.tcp_offset)
            approach = source_rotation @ grasp.rotation[:, 0]
            print(f"Planning {self.config.grasp_source} grasp {detection_index + 1}/{len(grasps)} "
                  f"(candidate {candidate_index} this attempt) "
                  f"with {self.config.motion_source} at wrist position {pos.tolist()}", flush=True)
            planning_phase = "pregrasp"
            try:
                pre = planner.plan(self.q(), pos-0.10*approach, rot)
                planning_phase = "final approach"
                final = planner.plan(pre[-1], pos, rot)
                planning_phase = "lift preview"
                lift_pos = pos.copy()
                lift_pos[2] += self.config.lift_height
                planner.plan(final[-1], lift_pos, rot)
            except (MotionFailure, PlanningFailure) as exc:
                last_motion_error = str(exc)
                print(f"Rejected grasp {detection_index + 1}/{len(grasps)} during "
                      f"{planning_phase}: {exc}", flush=True)
                continue
            selected = (grasp, pos, rot, pre, final)
            break
        if selected is None:
            raise AttemptFailed(f"No {self.config.grasp_source} candidate has a feasible pickup: {last_motion_error}")
        grasp, pos, rot, pre, final = selected
        self.recorder.episode.add("autonomous/grasp_index", torch.tensor(detection_index))
        if self.config.visualize_grasps:
            from extdex_data_collection.autonomous.visualization.grasp_visualization import record_selected_grasp
            record_selected_grasp(self.recorder, self.robot, pos, rot,
                                  detection_index)
        self.recorder.episode.add("autonomous/grasp_position", torch.tensor(pos))
        self.recorder.episode.add("autonomous/grasp_rotation", torch.tensor(rot))
        self.recorder.episode.add("autonomous/grasp_width", torch.tensor(grasp.width))
        self.recorder.episode.add("autonomous/grasp_score", torch.tensor(grasp.score))
        print("Executing pregrasp and approach", flush=True)
        self.execute_path(pre, False, 1)
        self.execute_path(final, False, 2)
        print("Closing gripper", flush=True)
        self.hold(0.5, True, 3)
        # Closed finger geometry must be recalibrated before loaded motion.
        model = self.model()
        wrist_rotation = matrix_from_quat(self.robot.data.body_quat_w[0, self.wrist]).double()
        wrist_pos = self.robot.data.body_pos_w[0, self.wrist].double()
        object_pos = self.ctx.object.data.root_pos_w[0].double()
        _, com, inertia = payload_properties(self.ctx)
        object_rotation = matrix_from_quat(self.ctx.object.data.root_quat_w[0]).double()
        point = wrist_rotation.T @ (object_pos + object_rotation @ com - wrist_pos)
        relative_rotation = wrist_rotation.T @ object_rotation
        model = replace(model, payload_inertia_wrist=(relative_rotation @ inertia @ relative_rotation.T).to(
            model.reference_joint_positions))
        planner = builder(model, self.robot, self.ctx, directory / "closed_robot", self.env.step_dt)
        planner.precheck_start = getattr(self.config, "pickup_reliability", False)
        lift_pos = pos.copy()
        lift_options = {}
        if getattr(self.env.cfg, "pickup_support_prims", ()):
            measured_pos, measured_rot = model.forward(self.q().to(model.reference_joint_positions))
            lift_pos, rot = measured_pos.cpu().numpy(), measured_rot.cpu().numpy()
            lift_options["vertical_only"] = True
        lift_pos[2] += self.config.lift_height
        print("Planning and executing lift", flush=True)
        clearance = getattr(self.env.cfg, "pickup_vertical_clearance", None)
        if lift_options and clearance is not None and 0 < clearance < self.config.lift_height:
            clear_pos = lift_pos.copy()
            clear_pos[2] -= self.config.lift_height-clearance
            first = planner.plan(self.q(), clear_pos, rot, **lift_options)
            lift = torch.cat((first, planner.plan(first[-1], lift_pos, rot)))
        else:
            lift = planner.plan(self.q(), lift_pos, rot, **lift_options)
        validate_lift_geometry(model, lift, wrist_rotation.T @ (object_pos-wrist_pos), relative_rotation,
                               self.ctx.spec, self.ctx.collision_world(),
                               pickup_supports=getattr(self.env.cfg, "pickup_support_prims", ()),
                               support_vertices=getattr(self.env.cfg, "object_support_vertices", ()))
        self.execute_path(lift, True, 4)
        self.hold(0.15, True, 4)
        if not bool(self.ctx.progress.lifted[0]):
            from extdex_data_collection.autonomous.collection.grasp_diagnostics import grasp_failure_reason
            raise AttemptFailed(grasp_failure_reason(
                self.env, self.ctx, matrix_from_quat(self.ctx.object.data.root_quat_w[0]), 0))
        print("Task verified lifted bilateral grasp; planning throw", flush=True)

    def make_throw_planner(self, model, planner):
        root = self.robot.data.root_pos_w[0] - self.env.scene.env_origins[0]
        vertices = None
        if getattr(self.env.cfg, "compound_object_name", None):
            state = self.ctx.states()[0]
            rotations = matrix_from_quat(state[:, 3:7])
            world = torch.cat([v @ r.T + p for v, r, p in
                               zip(self.ctx.vertices, rotations, state[:, :3])])
            wrist = self.robot.data.body_pos_w[0, self.wrist]
            rotation = matrix_from_quat(self.robot.data.body_quat_w[0, self.wrist])
            vertices = (world-wrist) @ rotation
        return ThrowPlanner(model, joint_limits=self.robot.data.joint_pos_limits[0, self.ids],
            velocity_limits=self.robot.data.joint_vel_limits[0, self.ids],
            effort_limits=self.robot.data.joint_effort_limits[0, self.ids],
            stiffness=self.robot.data.joint_stiffness[0, self.ids], damping=self.robot.data.joint_damping[0, self.ids],
            table_height=float(self.env.cfg.criteria.table_height-root[2]), payload_radius=self.ctx.spec.radius,
            control_dt=self.env.step_dt, action_update_interval=self.interval,
            collision_geometry=(replace(planner.collision_geometry, pair_chunk=512)
                                if self.config.use_collision_constraint else None),
            timing_weight=self.config.timing_weight, arrival_ratio=self.config.arrival_ratio,
            flight_wall=task_flight_wall(self.ctx, root), payload_vertices_in_wrist=vertices)

    @stage("attempt")
    def attempt(self, condition, index, attempt, target_offset, previous_offset, release_delay, directory):
        self.attempt_optimizer_calls = 0
        self.grip_history = []
        resumed = "pickup_prefix" in self.condition_cache
        restore_error = self.reset_pickup(condition, index)
        self.landing_rest = LandingRest(self.env.step_dt, self.env.cfg.criteria.containment_s)
        self.release_state = None
        self.release_target = None
        self.release_target_motion = None
        self.open_command_step = None
        self.measured_release_delay = None
        self.recorder = AttemptRecorder(self.env, self.ctx, index, attempt, self.config.seed+index,
                                        record_depth=self.config.capture_profile == "full")
        self.condition_cache["initial"].record_initial(self.recorder, restore_error)
        self.recorder.episode.add("autonomous/manual_grasp", torch.tensor(self.config.grasp_source == "manual"))
        if not resumed:
            try:
                self.pickup(directory, attempt)
            except (AttemptFailed, MotionFailure, PlanningFailure) as exc:
                if getattr(self.config, "pickup_reliability", False):
                    raise InvalidPickup(f"Pickup failed; reselect grasp: {exc}") from exc
                raise
            self.condition_cache["grasp_metadata"] = deepcopy({
                key: value for key, value in self.recorder.episode.data["autonomous"].items()
                if key.startswith("grasp")})
        else:
            self.recorder.episode.data["autonomous"].update(deepcopy(self.condition_cache["grasp_metadata"]))
            self.held_action = self.action(self.q(), False)
            prefix = self.condition_cache["pickup_prefix"]
            prefix.record(self.recorder, replayed=True)
            print(f"CORRECTION replaying {len(prefix.phases)} pickup steps from timestep zero", flush=True)
            try:
                for action, phase in prefix.commands(self.env.device):
                    self.step(action, phase)
            except AttemptFailed as exc:
                raise InvalidPickup(f"Replayed pickup failed; reselect grasp: {exc}") from exc
            if not bool(self.ctx.progress.lifted[0]) or bool(self.ctx.progress.detached[0]):
                raise InvalidPickup("Replayed pickup did not retain a verified lifted grasp")
        builder = (HybridMotion if self.config.motion_source == "hybrid" else
                   MotionPlanner if self.config.motion_source == "curobo" else IKMotion)
        if getattr(self.config, "curobo_cuda_graph", False):
            builder = partial(builder, use_cuda_graph=True)
        if not getattr(self.config, "curobo_self_collision_opt", True):
            builder = partial(builder, self_collision_opt=False)
        model, point, payload_center = self.measure_payload(self.model())
        planner = builder(model, self.robot, self.ctx, directory / "closed_robot", self.env.step_dt)
        planner.precheck_start = getattr(self.config, "pickup_reliability", False)
        planner.attach_payload(payload_center.tolist(), self.ctx.spec.radius)
        while self.recorder.step % self.interval:
            self.step(self.action(self.q(), True), 4)
        validate_pickup_start(planner, self.q())
        root = self.robot.data.root_pos_w[0] - self.env.scene.env_origins[0]
        target = self.throw_target(root, target_offset)
        optimizer = self.make_throw_planner(model, planner)
        mass = payload_mass(self.ctx)
        prepared = None
        preparation_seed = None
        if self.config.use_preparation and not resumed:
            self.record_plan_input("preparation_input", point, target, release_delay)
            # The optimizer constrains the throw from the preparation posture but never the
            # loaded move that reaches it, so cuRobo can reject a posture that is otherwise
            # sound. Re-solve with a stronger pull toward the current joint positions, which
            # shortens that move. The seed is committed only once a posture is reachable;
            # keeping a rejected one would warm-start the next attempt straight back into it.
            preparation = rejected = None
            for anchor in PREPARATION_ANCHORS:
                if preparation_seed is not None and self.config.motion_source == "curobo":
                    # A rejected native query can corrupt later start checks.
                    # Rebuild before retrying, retaining the measured payload.
                    planner = builder(model, self.robot, self.ctx, directory / "closed_robot", self.env.step_dt)
                    planner.precheck_start = getattr(self.config, "pickup_reliability", False)
                    planner.attach_payload(payload_center.tolist(), self.ctx.spec.radius)
                    validate_pickup_start(planner, self.q())
                    optimizer.collision_geometry = (replace(planner.collision_geometry, pair_chunk=512)
                                                    if self.config.use_collision_constraint else None)
                self.attempt_optimizer_calls += 1
                prepared = optimizer.plan(start_position=self.q(), start_velocity=torch.zeros_like(self.q()),
                    point_in_wrist=point, payload_mass=mass, opening_position=target,
                    target_motion=TargetMotion.snapshot(self.ctx, point),
                    hole=self.hole_goal(root, point),
                    release_delay=release_delay, optimize_start=True,
                    warm_start=preparation_seed, start_anchor=anchor)
                print(f"Planning and executing throw preparation (start_anchor={anchor})", flush=True)
                try:
                    preparation = planner.plan_joints(self.q(), prepared.position[0])
                    break
                except MotionFailure as exc:
                    rejected = exc
                    # Warm-start the next solve from the rejected posture: the larger anchor
                    # drags it home rather than searching from an unrelated configuration.
                    preparation_seed = prepared.parameters.copy()
                    print(f"Preparation posture unreachable ({exc}); re-solving closer to the lifted pose", flush=True)
            if preparation is None:
                raise rejected
            self.recorder.episode.add("autonomous/preparation_parameters", torch.from_numpy(prepared.parameters))
            self.recorder.episode.add("autonomous/preparation_anchor", torch.tensor(anchor))
            self.execute_path(preparation, True, 8)
            if bool(self.ctx.progress.detached[0]) or not bool(self.ctx.progress.lifted[0]):
                raise AttemptFailed("Grasp did not survive throw preparation")
            print("Preparation reached with grasp retained; replanning from measured state", flush=True)
            # The optimization above selects a posture; only this measured state may
            # seed executable throw commands. The object remains contact-held.
            model, point, payload_center = self.measure_payload(model)
            planner.attach_payload(payload_center.tolist(), self.ctx.spec.radius)
            optimizer.model = model
            optimizer.collision_geometry = (replace(planner.collision_geometry, pair_chunk=512)
                                            if self.config.use_collision_constraint else None)
            while self.recorder.step % self.interval:
                self.step(self.action(self.q(), True), 8)
        elif not resumed:
            print("Direct throw from the lifted pose; no preparation posture", flush=True)
        if not bool(self.ctx.progress.lifted[0]) or bool(self.ctx.progress.detached[0]):
            raise AttemptFailed("Pickup did not retain a verified lifted grasp")
        self.recorder.episode.add("autonomous/throw_start_step", torch.tensor(self.recorder.step))
        # Continue from the physically replayed grasp: no state teleport and no
        # sensor reset inside a recorded episode. Refresh any contact slip.
        model, point, payload_center = self.measure_payload(self.model())
        planner = builder(model, self.robot, self.ctx, directory / "closed_robot", self.env.step_dt)
        planner.precheck_start = getattr(self.config, "pickup_reliability", False)
        planner.attach_payload(payload_center.tolist(), self.ctx.spec.radius)
        validate_pickup_start(planner, self.q())
        if not resumed:
            prefix = PickupPrefix.capture(self.recorder.episode, attempt)
            self.condition_cache["pickup_prefix"] = prefix
            self.condition_cache["warm_start"] = None if prepared is None else prepared.parameters[:14].copy()
            prefix.record(self.recorder, replayed=False)
        optimizer = self.make_throw_planner(model, planner)
        # Back off unsafe corrections, but never replay the previous known miss.
        if getattr(self.config, 'grip_aware_throw', False):
            from extdex_data_collection.autonomous.collection.grip_measurement import measured_grip_constraint
            try:
                optimizer.grip_constraint = measured_grip_constraint(self, model, point, mass, directory)
            except ValueError as exc:
                raise InvalidPickup(f'Grip capacity calibration rejected grasp: {exc}') from exc
        # Without a previous offset there is nothing to back off toward, so try once.
        trajectory = failure = None
        for attempted in backtracked_offsets(target_offset, previous_offset):
            if previous_offset is not None and np.allclose(attempted, previous_offset, atol=1e-6, rtol=0):
                failure = failure or PlanningFailure("Aim correction cannot improve on the previous failed throw")
                continue
            target = self.throw_target(root, attempted)
            target_motion = TargetMotion.snapshot(self.ctx, point)
            aperture = task_aperture(self.ctx, root, point)
            dart = task_dart(self.ctx, point)
            try:
                plan_inputs = dict(start_position=self.q(),
                    start_velocity=self.robot.data.joint_vel[0, self.ids],
                    point_in_wrist=point, payload_mass=mass, opening_position=target,
                    target_motion=target_motion,
                    aperture=aperture,
                    hole=self.hole_goal(root, point),
                    dart=dart,
                    release_delay=release_delay,
                    warm_start=self.condition_cache["warm_start"])
                if self.bank_policy is None:
                    self.attempt_optimizer_calls += 1
                candidate = (optimizer.plan(**plan_inputs) if self.bank_policy is None
                             else self.bank_policy.plan(optimizer, planner, plan_inputs))
                # Collision rejection must try the smaller offsets too. Only
                # adopt a trajectory after the complete loaded path passes.
                try:
                    planner.validate(candidate.position)
                except MotionFailure:
                    if ((self.bank_policy is not None and not self.config.throw_bank_fallback)
                            or self.config.use_collision_constraint
                            or getattr(self.env.cfg, 'target_goal', None) is None):
                        raise
                    # A box-sized target can change the required release pose.
                    # Refine a rejected nominal solution with actual robot and
                    # target collision constraints before reducing the aim offset.
                    print('Refining catalog throw with collision constraints', flush=True)
                    optimizer.collision_geometry = replace(planner.collision_geometry, pair_chunk=512)
                    plan_inputs['warm_start'] = candidate.parameters
                    self.attempt_optimizer_calls += 1
                    candidate = optimizer.plan(**plan_inputs)
                    if self.bank_policy is not None:
                        self.bank_policy.entry_id = None
                        self.bank_policy.parameters = candidate.parameters.copy()
                    planner.validate(candidate.position)
            except (PlanningFailure, MotionFailure) as exc:
                failure = exc
                print(f"Throw planning failed at aim offset {attempted.tolist()}: {exc}", flush=True)
                continue
            trajectory = candidate
            self.adopted_offset = attempted.copy()
            break
        if trajectory is None:
            raise InvalidPickup(f"No feasible throw from this grasp after aim backtracking: {failure}") from failure
        if trajectory.opening_step is not None:
            release_delay = (trajectory.release_step-trajectory.opening_step-1)*self.env.step_dt
        if getattr(self.config, 'grip_aware_throw', False):
            wrench = model.payload_wrench(trajectory.position, trajectory.velocity,
                trajectory.acceleration, point, mass)
            open_index = max(0, trajectory.release_step-round(release_delay/self.env.step_dt)-1)
            margins = optimizer.grip_constraint.margins(wrench[:open_index+1])
            self.recorder.episode.add('autonomous/grip/planned_closed_wrench', wrench[:open_index+1].detach().cpu())
            self.recorder.episode.add('autonomous/grip/planned_min_margin', margins.min().detach().cpu())
        self.record_plan_input("throw_input", point, target, release_delay)
        if dart is not None:
            tip, axis, arrival, omega, _, velocity = dart.state(model, trajectory.position[-1],
                trajectory.velocity[-1], point, point.new_tensor(trajectory.flight_time))
            self.recorder.episode.add("autonomous/dart_prediction", {
                "tip_in_robot_root": tip.detach().cpu(), "release_axis": axis.detach().cpu(),
                "arrival_axis": arrival.detach().cpu(), "release_omega": omega.detach().cpu(),
                "impact_velocity": velocity.detach().cpu(), "axis_in_wrist": dart.axis_in_wrist.detach().cpu()})
        if aperture is not None:
            position, velocity = model.point_state(trajectory.position[-1], trajectory.velocity[-1], point)
            times, samples, positions = aperture.crossing(position, velocity, self.ctx.spec.radius, model.gravity)
            centers = aperture.center+aperture.motion.displacement(trajectory.release_step*self.env.step_dt+samples)
            self.recorder.episode.add("autonomous/predicted_aperture_crossing", {
                "seconds_after_release": times.detach().cpu(),
                "sample_times_after_release": samples.detach().cpu(),
                "cube_positions_in_robot_root": positions.detach().cpu(),
                "wall_centers_in_robot_root": centers.detach().cpu(),
                "motion": aperture.motion.record()})
        if optimizer.flight_wall is not None:
            position, velocity = model.point_state(trajectory.position[-1], trajectory.velocity[-1], point)
            times, heights = optimizer.flight_wall.crossing(position, velocity, self.ctx.spec.radius, model.gravity)
            self.recorder.episode.add("autonomous/predicted_wall_crossing", {
                "seconds_after_release": times.detach().cpu(),
                "cube_center_height_in_robot_root": heights.detach().cpu(),
                "clearance_above_wall": (heights-optimizer.flight_wall.center[2]
                    -optimizer.flight_wall.size[2]/2-self.ctx.spec.radius).detach().cpu()})
        if target_motion is not None:
            arrival, velocity = interception_state(target.to(point),
                trajectory.release_step*self.env.step_dt, trajectory.flight_time, target_motion)
            self.recorder.episode.add("autonomous/predicted_interception", {
                "position_in_robot_root": arrival.detach().cpu(),
                "target_velocity": velocity.detach().cpu(),
                "seconds_after_throw_start": point.new_tensor(
                    trajectory.release_step*self.env.step_dt + trajectory.flight_time).cpu()})
        print(f"Throw verified: {trajectory.release_step} steps, {trajectory.planning_seconds:.1f} s planning", flush=True)
        self.recorder.episode.add("autonomous/throw_parameters", torch.from_numpy(trajectory.parameters))
        open_step = (trajectory.opening_step if trajectory.opening_step is not None else
                     max(0, trajectory.release_step-round(release_delay/self.env.step_dt)-1))
        if open_step % self.interval:
            raise PlanningFailure("Optimized opening is not aligned with the command clock")
        # Verify the complete follow-through before starting the throw.
        planner.detach_payload()
        optimizer.model = replace(model, payload_inertia_wrist=None)
        q0, v0 = trajectory.position[-1], trajectory.velocity[-1]
        brake = None
        for duration in (0.3, 0.5, 0.8):
            phase = torch.linspace(0, 1, round(duration/self.env.step_dt)+1, device=q0.device, dtype=q0.dtype)
            q, v, a = quintic_segment(q0, v0, q0+v0*duration/2, torch.zeros_like(v0), q0.new_tensor(duration), phase)
            commands, torque = optimizer.drive_commands(q, v, a, payload_mass=q0.new_tensor(0.), point_in_wrist=point)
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
        print("Executing throw and braking; waiting for task landing evaluation", flush=True)
        commands = average_drive_commands(torch.cat((trajectory.commands[1:], brake[1:])), self.interval)
        scored_hole = getattr(self.env.cfg, 'target_goal', {}).get('kind') == 'hole'
        for i, q in enumerate(commands):
            self.step(self.action(q, i < open_step), 5 if i < len(trajectory.commands)-1 else 6)
            if bool(self.ctx.success[0]) and not scored_hole:
                return
        action = self.action(self.q(), False)
        while not bool(self.ctx.success[0]):
            self.step(action, 7)
        if scored_hole:
            # Finish the validated brake and show the ball behind the hole.
            # Success remains the recorded crossing event, not net retention.
            self.hold(.5, False, 7, target=commands[-1])

    def run(self):
        from dataclasses import asdict
        from .release_timing import calibrate_release
        from extdex_data_collection.autonomous.recording.output import initialize_output
        directory = initialize_output(self.config.output_dir, getattr(self.env.cfg, 'episode_task', None))
        manifest = {"config": asdict(self.config), "task": self.config.task, "status": "running"}
        print(f"Grasp source: {self.config.grasp_source}; task success is evaluated by {self.config.task}", flush=True)
        (directory/"manifest.json").write_text(json.dumps(manifest, indent=2))
        writer = create_writer(directory/"dataset.hdf5", self.config, self.env, self.ctx)
        results, successes, outcomes = [], 0, []
        started = time.perf_counter()
        error = None
        try:
            default = self.env.cfg.scene.manipulated_object.init_state.pos
            index = 0
            while not collection_finished(self.config, index, successes):
                condition = sample_condition(self.config, index, default)
                delay = self.config.release_delay
                timing_calibrated = False
                self.condition_cache = {}
                correction = make_correction(self.config, np.zeros(2), self.config.max_attempts)
                print(f"CORRECTION condition={index} method={self.config.correction_method} "
                      f"budget={self.config.max_attempts}", flush=True)
                try:
                    for attempt in range(self.config.max_attempts):
                        attempt_started = time.perf_counter()
                        if self.bank_policy is not None:
                            self.bank_policy.reset()
                        offset = correction.next_offset()
                        if offset is None:
                            break  # the solver finished or gave up before the budget ran out
                        reason = None
                        reselect_grasp = False
                        self.recorder = None
                        self.adopted_offset = np.asarray(offset, dtype=float).copy()
                        previous = correction.previous_offset() if correction.allows_backtracking else None
                        try:
                            with planning_budget(self.config.planning_budget_s):
                                self.attempt(condition, index, attempt, offset, previous, delay, directory)
                        except PlanningBudgetExceeded as exc:
                            reason = str(exc)
                            reselect_grasp = True
                            discard_pickup(self.condition_cache)
                        except InvalidPickup as exc:
                            reason = str(exc)
                            reselect_grasp = True
                            discard_pickup(self.condition_cache)
                        except (AttemptFailed, MotionFailure, PlanningFailure) as exc:
                            reason = str(exc)
                        except BaseException:
                            if self.recorder is not None:
                                writer.write_episode(self.recorder.finish(False))
                                writer.flush()
                            raise
                        success = bool(self.ctx.success[0])
                        if not success and self.measured_release_delay is not None and self.measured_release_delay > .3:
                            reselect_grasp = True
                            discard_pickup(self.condition_cache)
                        residual = None
                        if self.release_state is not None:
                            from extdex_data_collection.autonomous.planning.trajectory import opening_error
                            target = self.release_target
                            if getattr(self.env.cfg, 'target_goal', None) is not None:
                                from extdex_data_collection.autonomous.objects.target_goal import target_error
                                residual = target_error(self.release_state.cpu().numpy(), target.cpu().numpy(),
                                                        self.env.cfg.target_goal['axes'])
                            elif hasattr(self.env.cfg, "dart"):
                                residual = dart_error(self.release_state.cpu().numpy(), target.cpu().numpy(), self.env.cfg.dart)
                            else:
                                residual = opening_error(self.release_state.cpu().numpy(), target.cpu().numpy(),
                                                         target_motion=self.release_target_motion)
                            if self.release_target_motion is not None:
                                self.recorder.episode.add("autonomous/release_target", target.detach().cpu())
                                self.recorder.episode.add("autonomous/release_target_motion",
                                                          self.release_target_motion.record())
                            self.recorder.episode.add("autonomous/release_state",
                                                      self.release_state.detach().cpu())
                        if self.recorder is not None:
                            writer.write_episode(self.recorder.finish(success))
                            writer.flush()
                        result = {"condition_id": index, "attempt_id": attempt, "condition": condition,
                                  "elapsed_s": time.perf_counter()-attempt_started,
                                  "throw_optimizer_calls": self.attempt_optimizer_calls + (
                                      self.bank_policy.stats['optimizations'] if self.bank_policy is not None else 0),
                                  "recorded_episode": f'demo_{writer.count-1}' if self.recorder is not None else None,
                                  "success": success, "reason": reason,
                                  "reselect_grasp": reselect_grasp,
                                  "grasp_pool_exhausted": not success and grasp_pool_exhausted(self.condition_cache),
                                  "proposed_target_offset": np.asarray(offset, dtype=float).tolist(),
                                  "target_offset": self.adopted_offset.tolist(),
                                  "commanded_release_delay": (self.bank_policy.stats.get('opening_lead_s', delay)
                                                              if self.bank_policy is not None else delay),
                                  "measured_release_delay": self.measured_release_delay,
                                  ("target_error_uv" if getattr(self.env.cfg, 'target_goal', None) is not None else
                                   "opening_error_yz" if hasattr(self.env.cfg, "dart") else "opening_error_xy"):
                                      None if residual is None else residual.tolist()}
                        if self.bank_policy is not None:
                            result['throw_bank'] = self.bank_policy.outcome(success, index, attempt, reason)
                        if self.recorder is not None:
                            data = self.recorder.episode.data.get('autonomous', {})
                            for name in ('grasp_position', 'grasp_rotation', 'throw_parameters'):
                                if name in data:
                                    # EpisodeData.pre_export stacks each observation;
                                    # these fields are single plan/pose records.
                                    result[name] = data[name][-1].tolist()
                        next_delay, timing_calibrated, timing_changed, timing_reason = calibrate_release(
                            self.config, delay, timing_calibrated, self.measured_release_delay,
                            reselect=reselect_grasp, success=success)
                        result.update(next_release_delay=next_delay, release_timing_update=timing_reason)
                        results.append(result)
                        print(json.dumps(result), flush=True)
                        miss = None if residual is None else float(np.linalg.norm(residual))
                        print(f"CORRECTION condition={index} attempt={attempt} "
                              f"offset={np.round(self.adopted_offset, 4).tolist()} "
                              f"miss={'none' if miss is None else format(miss, '.4f')} "
                              f"{'SUCCESS' if success else 'retry'}", flush=True)
                        self._summary(directory, results, successes+int(success), started, None, outcomes)
                        if reselect_grasp:
                            # A new grasp changes release behavior. Keep the outer attempt
                            # budget, but discard the old grasp's correction history.
                            correction.close()
                            correction = make_correction(self.config, np.zeros(2), self.config.max_attempts)
                        elif timing_changed:
                            # A new delay changes the objective. Re-plan the adopted
                            # aim without backtracking to a miss under the old delay.
                            correction.close()
                            correction = make_correction(self.config, self.adopted_offset, self.config.max_attempts)
                        else:
                            correction.submit(Evaluation(success, residual), self.adopted_offset)
                        delay = next_delay
                        if success:
                            successes += 1
                            break
                        if result["grasp_pool_exhausted"]:
                            print("Grasp pool exhausted; ending this condition without repeating candidates", flush=True)
                            break
                        # Ordinary aim corrections replay a validated pickup. An invalid
                        # loaded pose instead selects the next candidate from the same scene.
                finally:
                    correction.close()
                    outcome = correction.outcome()
                    outcomes.append({"condition_id": index, **outcome})
                    print(f"CORRECTION condition={index} finished success={outcome['success']} "
                          f"evaluations={outcome.get('evaluations', '-')} msg={outcome['message']}",
                          flush=True)
                index += 1
        except BaseException as exc:
            error = str(exc)
            raise
        finally:
            writer.close()
            self._summary(directory, results, successes, started, error, outcomes)
            requested = self.config.success_target or self.config.num_episodes
            manifest["status"] = "complete" if successes == requested and error is None else "incomplete"
            (directory/"manifest.json").write_text(json.dumps(manifest, indent=2))
        return successes == requested

    def _summary(self, directory, results, successes, started, error, outcomes=()):
        summary = {"requested": self.config.success_target or self.config.num_episodes,
                   "requested_kind": "successes" if self.config.success_target is not None else "conditions",
                   "successes": successes,
                   "correction_method": self.config.correction_method,
                   "correction_outcomes": list(outcomes),
                   "attempts": results, "elapsed_s": time.perf_counter()-started, "error": error,
                   "timings": timing_report()}
        temporary = directory/"summary.tmp"
        temporary.write_text(json.dumps(summary, indent=2))
        temporary.replace(directory/"summary.json")
