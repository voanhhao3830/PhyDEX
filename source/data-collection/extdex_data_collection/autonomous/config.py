"""Pre-launch configuration and dependency diagnostics."""
from dataclasses import dataclass, fields
from pathlib import Path
import importlib.util
import math
import sys
import shutil
import yaml


@dataclass(frozen=True)
class ManualGraspConfig:
    """One insertion-tip pose in the object's local frame (metres and unit directions)."""
    position: tuple[float, float, float] = (0.0, 0.0, 0.03)
    approach: tuple[float, float, float] = (0.0, 0.0, -1.0)
    closing: tuple[float, float, float] = (0.0, 1.0, 0.0)
    width: float = 0.065

    def __post_init__(self):
        for name in ("position", "approach", "closing"):
            values = getattr(self, name)
            if len(values) != 3 or not all(math.isfinite(v) for v in values):
                raise ValueError(f"manual_grasp.{name} must contain three finite numbers")
        a, c = self.approach, self.closing
        if not math.isclose(sum(v*v for v in a), 1.0, abs_tol=1e-6) or not math.isclose(
                sum(v*v for v in c), 1.0, abs_tol=1e-6) or abs(sum(x*y for x, y in zip(a, c))) > 1e-6:
            raise ValueError("Manual approach and closing directions must be perpendicular unit vectors")
        if not math.isfinite(self.width) or not 0 < self.width <= 0.085:
            raise ValueError("Manual grasp width must be in (0, 0.085] metres")


@dataclass(frozen=True)
class GraspGenXConfig:
    """Local inference worker, using the released Robotiq 2F-85 description."""
    python: str = ".local/graspgenx-env/bin/python"
    checkpoint_dir: str = ".local/GraspGenX/ext/graspgenx_checkpoints/release"
    assets_dir: str = ".local/GraspGenX/ext/gripper_descriptions/gripper_descriptions/assets"
    planner: str = "graspmoe"
    num_grasps: int = 200
    threshold: float = 0.5
    max_points: int = 2048
    max_tilt_degrees: float = 180.0
    collision_distance: float = 0.003
    timeout: float = 180.0

    def __post_init__(self):
        if self.planner not in ("diffusion", "graspmoe"):
            raise ValueError("graspgenx.planner must be diffusion or graspmoe")
        if type(self.num_grasps) is not int or self.num_grasps < 1:
            raise ValueError("graspgenx.num_grasps must be a positive integer")
        if type(self.max_points) is not int or self.max_points < 32:
            raise ValueError("graspgenx.max_points must be an integer >= 32")
        for name, low, high in (("threshold", 0, 1), ("max_tilt_degrees", 0, 180),
                                 ("collision_distance", 0, 0.05)):
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"graspgenx.{name} must be in [{low}, {high}]")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("graspgenx.timeout must be finite and positive")


@dataclass(frozen=True)
class GraspRankingConfig:
    """Optional success-reference prior; an empty bank preserves existing selection."""
    reference_bank: str = ""
    weight: float = 0.5
    position_scale_m: float = 0.01
    angle_scale_deg: float = 30.0
    support_prior: float = 3.0

    def __post_init__(self):
        if not isinstance(self.reference_bank, str):
            raise ValueError("grasp_ranking.reference_bank must be a path string")
        if not math.isfinite(self.weight) or not 0 <= self.weight <= 1:
            raise ValueError("grasp_ranking.weight must be in [0, 1]")
        for name in ("position_scale_m", "angle_scale_deg", "support_prior"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"grasp_ranking.{name} must be finite and positive")


@dataclass(frozen=True)
class CollectionConfig:
    task: str = "ExtDex-Inertial-ThrowObject-Sphere-v0"
    checkpoint: str = ""
    anygrasp_sdk_dir: str = ""
    output_dir: str = "datasets/autonomous/throw_sphere"
    num_episodes: int = 10
    # When set, keep sampling conditions until this many successful episodes
    # have been recorded; num_episodes no longer limits the condition count.
    success_target: int | None = None
    max_attempts: int = 5
    seed: int = 0
    action_hz: float = 240.0
    export_lerobot: bool = True
    lerobot_only: bool = False  # Skip native HDF5 and diagnostic thumbnails.
    save_thumbnails: bool = True
    lerobot_hz: int | None = None  # None preserves every physics step.
    capture_profile: str = "full"  # "training": left/right/wrist + front perception at LeRobot rate.
    camera_sync_render_only: bool = False
    record_front_camera: bool = True  # Front depth can remain available for grasp perception.
    record_tiled_cameras: bool = False  # One tiled render product per view for large parallel batches.
    record_image_height: int | None = None
    record_image_width: int | None = None
    grasp_observation: str = 'depth'  # 'geometry' filters cached grasps using authored scene geometry.
    task_prompt: str = "Pick up the object and throw it into the target box."
    target_asset_id: str | None = None
    target_pool: tuple[str, ...] = ()
    destination_count: int = 1
    destination_pool: tuple[str, ...] = ()  # Candidate identities for the full container group.
    destination_goal_index: int | None = None  # Left-to-right rank in the container group.
    destination_layout: str = 'forward_supported_ranked_v1'
    destination_anchor_radius_m: float = .35
    destination_forward_span_m: float = .15
    destination_pair_lateral_limit_m: float = .20
    destination_require_payload_fit: bool = False  # Selection only; preserves saved success criteria.
    destination_payload_margin_m: float = .005
    destination_payload_fit_mode: str = 'any_orientation_half_depth_v1'
    target_position_range_m: float = 0.0  # Supported XY jitter per scene batch.
    target_random_anchor: bool = False
    target_motion_amplitude_range_m: tuple[float, float] | None = None  # Moving-target tasks; per scene batch.
    target_motion_period_range_s: tuple[float, float] | None = None
    source_random_anchor: bool = False
    target_yaw_range_deg: float = 0.0
    instruction_name_style: str = 'catalog'  # 'plain' omits nonvisual catalog variant numbers.
    distractor_count_range: tuple[int, int] = (0, 0)
    distractor_min_gap_m: float = .10
    distractor_manifest: str | None = None
    distractor_layout: str = "counter"
    pickup_forward_range_m: tuple[float, float] = (.25, .75)
    source_pickup_forward_range_m: tuple[float, float] | None = None
    source_pickup_maximum_xy_radius_m: float | None = None
    pickup_lateral_range_m: tuple[float, float] = (-.65, .65)
    pickup_yaw_range_deg: float = 180.0  # Scene-batch source yaw around its resting orientation.
    pickup_maximum_xy_radius_m: float = .80
    container_success_mode: str = 'strict'  # center_overlap allows protrusion and oversized objects.
    instruction_variant: int = 0
    source_sphere_diameter: float | None = None
    source_object_name: str | None = None
    ft_window_s: float = 2.0
    ft_history_hz: int | None = None  # None preserves the native wrench history rate.
    # Empty selects the task's wrist body. Each named body supplies one 6-axis wrench.
    ft_body_names: tuple[str, ...] = ()
    release_delay: float = 0.05
    # One measured timing calibration per grasp, followed by fixed-timing aim correction.
    adaptive_release_timing: bool = False
    # Pilot: measured finite finger patches constrain the closed-gripper swing.
    grip_aware_throw: bool = False
    record_grip_diagnostics: bool = False
    grip_force_margin: float = 0.8
    lift_height: float = 0.30
    grasp_contact_mode: str = "inner_fingers"  # Opt-in relaxed mode also accepts inner knuckles on both sides.
    position_jitter: float = 0.05
    mass_range: tuple[float, float] = (0.01, 0.25)
    # Independent of mass/position randomization; source-body local XYZ offsets.
    com_range_m: float = 0.0
    # Geometry mode uses per-axis collision dimensions instead of com_range_m.
    com_mode: str = 'fixed'
    com_size_fraction: float = 0.15
    com_max_offset_m: float = 0.015
    # Source-only opt-in using target_object.friction_scale_range in the shared DR YAML.
    object_friction_randomization: bool = False
    # Source-only mass/inertia scaling using target_object.mass_scale_range in the DR YAML.
    object_mass_randomization: bool = False
    # Source-only XY/world-yaw jitter from the shared YAML, with counter support.
    object_pose_randomization: bool = False
    target_sampling: str = 'asset'  # category: uniform eligible category, then uniform variant
    # Independent collection overrides; do not enable legacy absolute mass sampling.
    robot_state_randomization: bool = False
    robot_joint_position_range_rad: float = 0.09
    camera_randomization: bool = False
    camera_position_range_m: float = 0.05
    camera_fov_range_deg: float = 5.0
    lighting_randomization: bool = False
    light_intensity_scale_range: tuple[float, float] = (0.5, 1.5)
    # Compound tasks use an assembly-wide scale, independent of the global DR YAML.
    compound_mass_scale_range: tuple[float, float] = (0.5, 1.5)
    compound_friction_scale_range: tuple[float, float] = (0.8, 1.2)
    # Coherent whole-assembly placement; rejected if its footprint leaves the counter.
    compound_position_range_m: float = 0.0
    compound_yaw_range_deg: float = 0.0
    # False leaves the object's mass and resting pose exactly as the scene and its
    # domain randomization produced them, and ignores mass_range/position_jitter.
    # The recorded condition is then read back from the simulator after each reset,
    # so the dataset still says what was actually thrown.
    randomize_conditions: bool = True
    # Release-timing sensitivity penalty, and the minimum |vz|/|vxy| arrival slope
    # at the target. Both trade throw accuracy against optimizer feasibility.
    timing_weight: float = 0.01
    arrival_ratio: float = 1.0
    # False throws straight from the lifted pose in one motion, as the reference
    # throw_ball oracle does. True first optimizes a stationary preparation posture
    # and reaches it through a loaded cuRobo move, which is a local addition.
    use_preparation: bool = True
    # False removes the sphere-cover clearance rows from the throw NLP, matching the
    # reference planner, which has no collision geometry at all. cuRobo still validates
    # every returned trajectory, so this only stops the solver fighting a nonsmooth
    # constraint; it does not remove the collision check.
    use_collision_constraint: bool = True
    # "curobo" plans collision-checked grasp/lift motion and validates the throw.
    # "hybrid" tries collision-checked direct IK first, then lazy cuRobo fallback.
    # "ik" replaces both with inverse kinematics plus a quintic, as the reference
    # oracle does: faster and never rejected, but nothing avoids obstacles and the
    # task's own contact checks are the only guard.
    motion_source: str = "curobo"
    ik_pickup_collision_check: bool = False  # Check open-gripper approach paths without cuRobo.
    # Opt-in until matched physical collection validates throughput and success.
    curobo_cuda_graph: bool = False
    # Native optimization penalty only; hard self-collision checks remain enabled.
    curobo_self_collision_opt: bool = True
    pickup_reliability: bool = False  # Slower pickup, longer settling, explicit reselection/start checks.
    motion_settle_timeout_s: float = 2.0  # Simulated endpoint tracking time; keeps the same error tolerance.
    planning_budget_s: float = 0.0  # Cumulative planning per attempt; zero disables. Checked between operations.
    # "dfols" runs derivative-free least squares over the two target-offset
    # components, one physical throw per evaluation, with the warm start and
    # release delay frozen for the solve. "proportional" feeds back half the
    # measured opening error. Both reset to the fixed initial scene and replay
    # pickup actions; optimizer initialization remains fixed. Optional release
    # calibration starts a fresh proportional correction at the adopted aim.
    correction_method: str = "proportional"
    correction_points: int = 5
    correction_restarts: bool = False
    grasp_source: str = "anygrasp"
    visualize_grasps: bool = False
    manual_grasp: ManualGraspConfig | None = None
    graspgenx: GraspGenXConfig = GraspGenXConfig()
    grasp_ranking: GraspRankingConfig = GraspRankingConfig()
    grasp_selection: str = "seeded"
    grasp_diversity_position_m: float = 0.01
    grasp_diversity_angle_deg: float = 20.0
    # Optional object-local grasp cache and measured-state throw bank.
    grasp_bank_dir: str = ""
    grasp_bank_mode: str = "off"  # build: populate before collection; reuse: filter after spawn
    grasp_aware_spawn: bool = False
    grasp_spawn_max_poses: int = 16
    grasp_spawn_max_candidates: int = 8
    grasp_spawn_settle_s: float = .5
    throw_bank_path: str = ""
    throw_bank_mode: str = "off"  # build: optimize/validate; reuse: reliable retrieval + fallback
    throw_bank_min_trials: int = 3
    throw_bank_min_success_rate: float = 0.8
    throw_bank_target_radius_m: float = 0.05
    throw_bank_selection: str = 'reliability'  # balanced random sampling is opt-in
    throw_bank_backend: str = 'native'
    throw_bank_fallback: bool = True
    throw_bank_online_update: bool = False
    # Matching tolerances for observed successes, not validated coverage claims.
    throw_bank_mass_relative_tolerance: float = 0.05
    throw_bank_com_tolerance_m: float = 0.002
    throw_bank_friction_tolerance: float = 0.025

    def validate_banks(self):
        if self.source_pickup_forward_range_m is not None:
            values = self.source_pickup_forward_range_m
            if len(values) != 2 or not all(math.isfinite(v) for v in values) or not 0 < values[0] < values[1]:
                raise ValueError('source_pickup_forward_range_m must be a positive increasing finite pair')
        if self.source_pickup_maximum_xy_radius_m is not None:
            value = self.source_pickup_maximum_xy_radius_m
            if not math.isfinite(value) or value <= 0:
                raise ValueError('source_pickup_maximum_xy_radius_m must be positive and finite')
        if not math.isfinite(self.motion_settle_timeout_s) or self.motion_settle_timeout_s < .25:
            raise ValueError('motion_settle_timeout_s must be finite and at least .25 s')
        if self.throw_bank_backend not in ('native', 'physical_cem') or not isinstance(self.throw_bank_fallback, bool):
            raise ValueError('Invalid throw bank backend or fallback setting')
        if self.throw_bank_backend == 'physical_cem' and self.throw_bank_mode == 'build':
            raise ValueError('Physical CEM bank building is not included in the release pipeline')
        if self.throw_bank_backend == 'physical_cem' and self.throw_bank_mode != 'off' and (self.use_preparation or self.grip_aware_throw):
            raise ValueError('Physical CEM banks require direct rigid throws without grip-aware optimization')
        for kind in ("grasp", "throw"):
            mode = getattr(self, kind + "_bank_mode")
            path = self.grasp_bank_dir if kind == "grasp" else self.throw_bank_path
            if mode not in ("off", "build", "reuse") or (mode != "off" and not path):
                raise ValueError(f"Invalid {kind} bank mode or missing path")
        if not isinstance(self.ik_pickup_collision_check, bool):
            raise ValueError('ik_pickup_collision_check must be a boolean')
        if self.ik_pickup_collision_check and self.motion_source != 'ik':
            raise ValueError('ik_pickup_collision_check requires motion_source=ik')
        if not isinstance(self.grasp_aware_spawn, bool):
            raise ValueError('grasp_aware_spawn must be boolean')
        for name in ('grasp_spawn_max_poses', 'grasp_spawn_max_candidates'):
            if type(getattr(self,name)) is not int or getattr(self,name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not math.isfinite(self.grasp_spawn_settle_s) or self.grasp_spawn_settle_s < .25:
            raise ValueError('grasp_spawn_settle_s must be finite and at least .25 s')
        if self.grasp_aware_spawn and (self.grasp_source != 'graspgenx' or self.grasp_bank_mode != 'reuse'
                or self.grasp_observation != 'geometry' or self.motion_source != 'ik'):
            raise ValueError('grasp_aware_spawn requires cached geometry GraspGenX and batched IK execution')
        if self.grasp_bank_mode != "off" and self.grasp_source != "graspgenx":
            raise ValueError("The object-local grasp bank requires graspgenx")
        if type(self.throw_bank_min_trials) is not int or self.throw_bank_min_trials < 1:
            raise ValueError("throw_bank_min_trials must be positive")
        if not 0 < self.throw_bank_min_success_rate <= 1:
            raise ValueError("throw_bank_min_success_rate must be in (0, 1]")
        if not math.isfinite(self.throw_bank_target_radius_m) or self.throw_bank_target_radius_m < 0:
            raise ValueError("throw_bank_target_radius_m must be finite and nonnegative")
        if self.throw_bank_selection not in ('reliability', 'balanced'):
            raise ValueError('throw_bank_selection must be reliability or balanced')
        if self.throw_bank_mode != 'off' and self.correction_method != 'proportional':
            raise ValueError('Initial bank integration requires proportional correction')

    def __post_init__(self):
        if self.throw_bank_mode != "off":
            raise ValueError("Release collection uses SLSQP; throw_bank_mode must be off")
        dimensions = (self.record_image_height, self.record_image_width)
        if self.grasp_contact_mode not in ('inner_fingers', 'fingers_or_inner_knuckles'):
            raise ValueError('Unknown grasp_contact_mode')
        if any(value is not None for value in dimensions) and not all(
                type(value) is int and value > 0 for value in dimensions):
            raise ValueError('record_image_height and record_image_width must both be positive integers')
        if self.grasp_observation not in ('depth', 'geometry'):
            raise ValueError('grasp_observation must be depth or geometry')
        if self.grasp_observation == 'geometry' and (
                (self.grasp_source != 'cylinder' and (self.grasp_source != 'graspgenx' or self.grasp_bank_mode != 'reuse'))
                or self.capture_profile not in ('training', 'physics') or self.visualize_grasps):
            raise ValueError('Geometry grasp observation requires cylinder grasps or cached GraspGenX reuse, training/physics capture, and no depth-based grasp visualization')
        if not isinstance(self.throw_bank_online_update, bool):
            raise ValueError('throw_bank_online_update must be a boolean')
        if self.throw_bank_online_update and (self.throw_bank_backend != 'physical_cem'
                or self.throw_bank_mode != 'reuse' or not self.throw_bank_fallback):
            raise ValueError('Online success caching requires physical_cem reuse with optimization fallback')
        for name in ('throw_bank_mass_relative_tolerance', 'throw_bank_com_tolerance_m',
                     'throw_bank_friction_tolerance'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        self.validate_banks()
        if not isinstance(self.grip_aware_throw, bool) or not isinstance(self.record_grip_diagnostics, bool):
            raise ValueError('grip flags must be booleans')
        if not math.isfinite(self.grip_force_margin) or not 0 < self.grip_force_margin <= 1:
            raise ValueError('grip_force_margin must be in (0, 1]')
        if self.grip_aware_throw and self.use_preparation:
            raise ValueError('grip_aware_throw currently requires use_preparation=False')
        if not isinstance(self.curobo_cuda_graph, bool):
            raise ValueError("curobo_cuda_graph must be a boolean")
        if not isinstance(self.adaptive_release_timing, bool):
            raise ValueError('adaptive_release_timing must be a boolean')
        if self.adaptive_release_timing and (self.correction_method != 'proportional' or
                not math.isfinite(self.release_delay) or not .005 <= self.release_delay <= .2):
            raise ValueError('adaptive_release_timing requires proportional correction and release_delay in [0.005, 0.2]')
        if not isinstance(self.curobo_self_collision_opt, bool):
            raise ValueError("curobo_self_collision_opt must be a boolean")
        if not self.curobo_self_collision_opt and self.motion_source != "curobo":
            raise ValueError("curobo_self_collision_opt=False requires motion_source: curobo")
        if self.curobo_cuda_graph and self.motion_source != "curobo":
            raise ValueError("curobo_cuda_graph currently requires motion_source: curobo")
        if not math.isfinite(self.planning_budget_s) or self.planning_budget_s < 0:
            raise ValueError('planning_budget_s must be finite and nonnegative')
        if not isinstance(self.pickup_reliability, bool):
            raise ValueError("pickup_reliability must be a boolean")
        if not math.isfinite(self.com_range_m) or self.com_range_m < 0:
            raise ValueError('com_range_m must be finite and nonnegative')
        if self.com_mode not in ('fixed', 'geometry'):
            raise ValueError('com_mode must be fixed or geometry')
        if not math.isfinite(self.com_size_fraction) or not 0 < self.com_size_fraction <= .5:
            raise ValueError('com_size_fraction must be finite and in (0, 0.5]')
        if not math.isfinite(self.com_max_offset_m) or self.com_max_offset_m <= 0:
            raise ValueError('com_max_offset_m must be finite and positive')
        if not isinstance(self.object_friction_randomization, bool):
            raise ValueError('object_friction_randomization must be a boolean')
        if not isinstance(self.object_mass_randomization, bool):
            raise ValueError('object_mass_randomization must be a boolean')
        if not isinstance(self.object_pose_randomization, bool):
            raise ValueError('object_pose_randomization must be a boolean')
        if self.target_sampling not in ('asset', 'category'):
            raise ValueError('target_sampling must be asset or category')
        if (self.target_motion_amplitude_range_m is None) != (self.target_motion_period_range_s is None):
            raise ValueError('target_motion amplitude and period ranges must be set together')
        for name in ('target_motion_amplitude_range_m', 'target_motion_period_range_s'):
            value = getattr(self, name)
            if value is not None and not (len(value) == 2 and all(math.isfinite(v) for v in value)
                                          and 0 < value[0] <= value[1]):
                raise ValueError(f'{name} must be a positive nondecreasing finite pair')
        if type(self.destination_count) is not int or self.destination_count not in (1, 2, 3):
            raise ValueError('destination_count must be 1, 2 or 3')
        if self.destination_goal_index is not None and (
                type(self.destination_goal_index) is not int
                or not 0 <= self.destination_goal_index < self.destination_count):
            raise ValueError('destination_goal_index must be a valid left-to-right rank')
        if self.destination_count > 1 and not self.destination_pool:
            raise ValueError('Multiple destinations require a catalog target pool')
        if self.destination_layout not in ('forward_supported_ranked_v1', 'original_neighborhood_v2', 'equal_range_pair_v1'):
            raise ValueError('Unknown destination_layout')
        if self.destination_layout == 'equal_range_pair_v1' and self.destination_count != 2:
            raise ValueError('Equal-range layout requires exactly two destinations')
        if type(self.destination_require_payload_fit) is not bool:
            raise ValueError('destination_require_payload_fit must be a boolean')
        if self.destination_payload_fit_mode not in ('any_orientation_half_depth_v1', 'flat_full_depth_v2'):
            raise ValueError('Unknown destination_payload_fit_mode')
        if not math.isfinite(self.destination_payload_margin_m) or self.destination_payload_margin_m < 0:
            raise ValueError('destination_payload_margin_m must be finite and nonnegative')
        for name in ('destination_anchor_radius_m', 'destination_forward_span_m',
                     'destination_pair_lateral_limit_m', 'pickup_maximum_xy_radius_m'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('pickup_forward_range_m', 'pickup_lateral_range_m'):
            values = getattr(self, name)
            if len(values) != 2 or not all(math.isfinite(x) for x in values) or values[0] >= values[1]:
                raise ValueError(f'{name} must be two finite increasing bounds')
        if self.pickup_forward_range_m[0] <= 0:
            raise ValueError('Pickup region must stay in front of the robot')
        if self.destination_count > 1 and (self.target_pool or self.target_position_range_m
                                          or self.target_random_anchor or self.target_yaw_range_deg):
            raise ValueError('Multiple destinations use destination_pool and their shared forward-lane layout')
        if self.destination_pool and (self.destination_count == 1
                or len(set(self.destination_pool)) != len(self.destination_pool)
                or any(not isinstance(x, str) or not x.startswith('target_object/') for x in self.destination_pool)):
            raise ValueError('destination_pool requires multiple destinations and distinct catalog IDs')
        if self.destination_count > 1 and (self.container_success_mode != 'center_overlap'
                                          or self.instruction_name_style != 'plain'):
            raise ValueError('Multiple destinations require center_overlap and plain instruction names')
        for name in ('robot_state_randomization', 'camera_randomization', 'lighting_randomization'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{name} must be a boolean')
        for name in ('robot_joint_position_range_rad', 'camera_position_range_m', 'camera_fov_range_deg'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.object_pose_randomization and self.randomize_conditions:
            raise ValueError('object_pose_randomization requires randomize_conditions=False')
        if self.object_mass_randomization and self.randomize_conditions:
            raise ValueError('object_mass_randomization requires randomize_conditions=False; '
                             'absolute condition masses would overwrite relative mass scaling')
        for name in ('compound_mass_scale_range', 'compound_friction_scale_range', 'light_intensity_scale_range'):
            bounds = getattr(self, name)
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
                    or not 0 < bounds[0] <= bounds[1]):
                raise ValueError(f'{name} requires two finite positive ordered values')
        for name, maximum in (('compound_position_range_m', .1), ('compound_yaw_range_deg', 180.)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f'{name} must be in [0, {maximum}]')
        if self.container_success_mode not in ('strict', 'center_overlap'):
            raise ValueError('container_success_mode must be strict or center_overlap')
        if not math.isfinite(self.target_position_range_m) or not 0 <= self.target_position_range_m <= .3:
            raise ValueError('target_position_range_m must be in [0, 0.3]')
        if not isinstance(self.target_random_anchor, bool):
            raise ValueError('target_random_anchor must be a boolean')
        if not isinstance(self.source_random_anchor, bool):
            raise ValueError('source_random_anchor must be a boolean')
        if self.source_random_anchor and not (self.object_pose_randomization or
                self.compound_position_range_m or self.compound_yaw_range_deg):
            raise ValueError('source_random_anchor requires object_pose_randomization')
        if not math.isfinite(self.target_yaw_range_deg) or not 0 <= self.target_yaw_range_deg <= 180:
            raise ValueError('target_yaw_range_deg must be in [0, 180]')
        if (self.target_random_anchor or self.target_yaw_range_deg) and not (self.target_pool or self.target_asset_id):
            raise ValueError('Target anchor/yaw randomization requires a catalog target')
        if self.instruction_name_style not in ('catalog', 'plain'):
            raise ValueError('instruction_name_style must be catalog or plain')
        if self.distractor_layout not in ("counter", "shared_pickup"):
            raise ValueError("Unknown distractor_layout")
        if self.distractor_layout == "shared_pickup" and not (
                self.object_pose_randomization or self.compound_position_range_m or self.compound_yaw_range_deg):
            raise ValueError("shared_pickup requires object_pose_randomization")
        if not math.isfinite(self.pickup_yaw_range_deg) or not 0 <= self.pickup_yaw_range_deg <= 180:
            raise ValueError("pickup_yaw_range_deg must be in [0, 180]")
        bounds = self.distractor_count_range
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or any(type(v) is not int for v in bounds) or not 0 <= bounds[0] <= bounds[1] <= 5):
            raise ValueError('distractor_count_range requires two ordered integers in [0, 5]')
        if bounds[1] and (bounds[0] < 3 or not self.distractor_manifest):
            raise ValueError('Enabled distractors require 3–5 objects and distractor_manifest')
        if not math.isfinite(self.distractor_min_gap_m) or self.distractor_min_gap_m < .10:
            raise ValueError('distractor_min_gap_m must be at least 0.10 m')
        if self.target_position_range_m and not (self.target_pool or self.target_asset_id):
            raise ValueError('Target position randomization requires a catalog target')
        if self.target_pool and self.target_asset_id is not None:
            raise ValueError('Specify target_pool or target_asset_id, not both')
        if isinstance(self.target_pool, str) or len(set(self.target_pool)) != len(self.target_pool) or any(
                not isinstance(x, str) or not x.startswith('target_object/') for x in self.target_pool):
            raise ValueError('target_pool must contain distinct target_object asset IDs')
        if self.instruction_variant not in range(4):
            raise ValueError('instruction_variant must be 0, 1, 2, or 3')
        if self.target_asset_id is not None and not self.target_asset_id.startswith('target_object/'):
            raise ValueError('target_asset_id must identify an objects_new/target_object model')
        if self.source_sphere_diameter is not None and (self.target_asset_id is None or
                not math.isfinite(self.source_sphere_diameter) or not .015 <= self.source_sphere_diameter <= .08):
            raise ValueError('source_sphere_diameter requires a catalog target and a diameter in [0.015, 0.08] m')
        if self.source_object_name is not None and not self.source_object_name.strip():
            raise ValueError('source_object_name must be nonempty')
        for name in ("camera_sync_render_only", "record_front_camera", "record_tiled_cameras", "save_thumbnails"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if self.capture_profile not in ("full", "training", "physics"):
            raise ValueError("capture_profile must be full, training or physics")
        if self.capture_profile == 'physics' and (self.export_lerobot or self.lerobot_only
                or (self.grasp_source != 'manual' and self.grasp_observation != 'geometry')
                or self.visualize_grasps):
            raise ValueError('physics capture requires manual or cached geometry grasps, native HDF5, no LeRobot export and no grasp visualization')
        if self.capture_profile == "training" and self.lerobot_hz is None:
            raise ValueError("training capture_profile requires lerobot_hz")
        if self.success_target is not None and (type(self.success_target) is not int or self.success_target < 1):
            raise ValueError("success_target must be a positive integer or null")
        if not isinstance(self.lerobot_only, bool) or (self.lerobot_only and not self.export_lerobot):
            raise ValueError("lerobot_only requires export_lerobot")
        if not isinstance(self.export_lerobot, bool):
            raise ValueError("export_lerobot must be a boolean")
        if self.lerobot_hz is not None and (type(self.lerobot_hz) is not int or self.lerobot_hz <= 0):
            raise ValueError("lerobot_hz must be a positive integer or null")
        if not isinstance(self.task_prompt, str) or not self.task_prompt.strip():
            raise ValueError("task_prompt must be nonempty text")
        if not math.isfinite(self.ft_window_s) or self.ft_window_s <= 0:
            raise ValueError("ft_window_s must be finite and positive")
        if (not isinstance(self.ft_body_names, (list, tuple))
                or any(not isinstance(name, str) or not name for name in self.ft_body_names)
                or len(set(self.ft_body_names)) != len(self.ft_body_names)):
            raise ValueError("ft_body_names must contain unique body names")
        if not isinstance(self.visualize_grasps, bool):
            raise ValueError("visualize_grasps must be a boolean")
        if self.correction_method not in ("proportional", "dfols"):
            raise ValueError("correction_method must be proportional or dfols")
        if self.correction_points not in (3, 5):
            raise ValueError("correction_points must be 3 or 5")
        if not isinstance(self.correction_restarts, bool):
            raise ValueError("correction_restarts must be a boolean")
        if self.correction_method == "dfols" and self.max_attempts < self.correction_points:
            raise ValueError(
                f"DFO-LS needs max_attempts >= correction_points ({self.correction_points}); "
                "a smaller budget is spent entirely on the initial model")
        if self.motion_source not in ("curobo", "hybrid", "ik"):
            raise ValueError("motion_source must be curobo, hybrid or ik")
        if self.motion_source == "ik" and self.use_collision_constraint:
            raise ValueError("motion_source: ik has no collision geometry; set use_collision_constraint: false")
        if self.grasp_source not in ("anygrasp", "manual", "graspgenx", "cylinder"):
            raise ValueError("grasp_source must be anygrasp, manual, graspgenx, or cylinder")
        if not isinstance(self.graspgenx, GraspGenXConfig):
            raise ValueError("Invalid graspgenx configuration")
        if not isinstance(self.grasp_ranking, GraspRankingConfig):
            raise ValueError("Invalid grasp_ranking configuration")
        if self.grasp_selection not in ("seeded", "confidence_diverse"):
            raise ValueError("grasp_selection must be seeded or confidence_diverse")
        if (not math.isfinite(self.grasp_diversity_position_m) or self.grasp_diversity_position_m <= 0
                or not math.isfinite(self.grasp_diversity_angle_deg)
                or not 0 < self.grasp_diversity_angle_deg <= 180):
            raise ValueError("Grasp diversity requires positive distance and an angle in (0, 180]")
        if self.grasp_selection != "seeded" and self.grasp_ranking.reference_bank:
            raise ValueError("Choose confidence diversity or success-reference ranking, not both")
        if self.grasp_selection != "seeded" and self.grasp_source == "manual":
            raise ValueError("Confidence diversity requires detected grasp candidates")
        if self.grasp_ranking.reference_bank and self.grasp_source == "manual":
            raise ValueError("Success re-ranking requires detected grasp candidates")
        if self.grasp_source == "manual" and not isinstance(self.manual_grasp, ManualGraspConfig):
            raise ValueError("Manual mode requires an explicit manual_grasp definition")
        if self.grasp_source != "manual" and self.manual_grasp is not None:
            raise ValueError("manual_grasp is only valid with grasp_source: manual")
        if any(type(value) is not int for value in (self.num_episodes, self.max_attempts, self.seed)) or self.seed < 0:
            raise ValueError("Episode/attempt counts and seed must be integers; seed must be nonnegative")
        if self.num_episodes < 1 or self.max_attempts < 1:
            raise ValueError("Episode and attempt counts must be positive")
        if self.ft_history_hz is not None and (type(self.ft_history_hz) is not int or self.ft_history_hz < 1):
            raise ValueError("ft_history_hz must be a positive integer or None")
        values = (self.action_hz, self.release_delay, self.lift_height,
                  self.position_jitter, self.timing_weight, self.arrival_ratio, *self.mass_range)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Collection settings must be finite")
        if self.action_hz <= 0 or self.release_delay < 0 or self.position_jitter < 0:
            raise ValueError("Invalid cadence, delay, or jitter")
        if not isinstance(self.randomize_conditions, bool):
            raise ValueError("randomize_conditions must be a boolean")
        if not isinstance(self.use_preparation, bool) or not isinstance(self.use_collision_constraint, bool):
            raise ValueError("use_preparation and use_collision_constraint must be booleans")
        if self.timing_weight < 0 or self.arrival_ratio < 0:
            raise ValueError("timing_weight and arrival_ratio must be nonnegative")
        if self.lift_height <= 0:
            raise ValueError("lift_height must be positive")
        if len(self.mass_range) != 2 or not 0 < self.mass_range[0] <= self.mass_range[1]:
            raise ValueError("Invalid mass range")

    @classmethod
    def load(cls, path, *, object=None, destination=None, scene=None):
        from .task_selection import resolve_selection
        values = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(resolve_selection(values, object=object, destination=destination, scene=scene))

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown collection settings: {sorted(unknown)}")
        if values.get("manual_grasp") is not None:
            manual = values["manual_grasp"]
            if not isinstance(manual, dict) or set(manual) - {f.name for f in fields(ManualGraspConfig)}:
                raise ValueError("Invalid or unknown manual_grasp settings")
            values["manual_grasp"] = ManualGraspConfig(**manual)
        if "graspgenx" in values:
            settings = values["graspgenx"]
            if not isinstance(settings, dict) or set(settings) - {f.name for f in fields(GraspGenXConfig)}:
                raise ValueError("Invalid or unknown graspgenx settings")
            values["graspgenx"] = GraspGenXConfig(**settings)
        if "grasp_ranking" in values:
            settings = values["grasp_ranking"]
            if not isinstance(settings, dict) or set(settings) - {f.name for f in fields(GraspRankingConfig)}:
                raise ValueError("Invalid or unknown grasp_ranking settings")
            values["grasp_ranking"] = GraspRankingConfig(**settings)
        return cls(**values)


def command_interval(physics_dt, action_hz):
    ratio = 1 / (physics_dt * action_hz)
    if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-7):
        raise ValueError("Command frequency must divide physics frequency exactly")
    return round(ratio)


def configure_anygrasp_imports(sdk_dir=""):
    """Expose an explicit SDK directory, or the repository-local SDK if uninstalled.

    The licensed binary locates its license beside itself. Do not change the
    working directory: output/checkpoint paths belong to the caller.
    """
    if sdk_dir:
        path = Path(sdk_dir).expanduser().resolve()
        if not path.is_dir() or not any(path.glob("gsnet*.so")):
            raise ValueError(f"AnyGrasp SDK directory must contain gsnet*.so: {path}")
    elif importlib.util.find_spec("gsnet") is None:
        path = Path(__file__).resolve().parents[2] / ".local/anygrasp_sdk/grasp_detection"
        if not path.is_dir():
            return
    else:
        return
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def dependencies(config):
    errors = []
    if config.grasp_ranking.reference_bank and not Path(config.grasp_ranking.reference_bank).expanduser().is_file():
        errors.append(f"Missing grasp reference bank: {config.grasp_ranking.reference_bank}")
    modules = ("isaaclab", "torch", "scipy", "curobo")
    if config.visualize_grasps:
        modules += ("plotly",)
    if config.export_lerobot:
        modules += ("lerobot",)
    if config.grasp_source == "anygrasp":
        try:
            configure_anygrasp_imports(config.anygrasp_sdk_dir)
        except ValueError as exc:
            errors.append(str(exc))
        modules += ("gsnet", "MinkowskiEngine", "pointnet2", "graspnetAPI", "open3d")
    for module in modules:
        if importlib.util.find_spec(module) is None:
            errors.append(f"Missing module: {module}")
    if config.grasp_source == "anygrasp" and (not config.checkpoint or not Path(config.checkpoint).is_file()):
        errors.append("Set checkpoint to an accessible AnyGrasp model file")
    if config.grasp_source == "graspgenx":
        settings = config.graspgenx
        if shutil.which(str(Path(settings.python).expanduser())) is None:
            errors.append(f"GraspGenX Python not executable: {settings.python}; run scripts/autonomous/setup_graspgenx.sh")
        for side in ("gen", "dis"):
            directory = Path(settings.checkpoint_dir).expanduser() / side
            if not (directory / "config.yaml").is_file() or not any(directory.glob("*.pth")):
                errors.append(f"Missing GraspGenX config/weights: {directory}")
        hand = Path(settings.assets_dir).expanduser() / "x_grippers/robotiq_2f_85"
        for name in ("config.json", "coll_mesh.obj"):
            if not (hand / name).is_file():
                errors.append(f"Missing Robotiq 2F-85 asset: {hand / name}")
    return errors
