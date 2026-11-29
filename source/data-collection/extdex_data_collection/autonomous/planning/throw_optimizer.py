# Adapted from IsaacLab-Extrinsic-Dexterity. See ../REFERENCE_LICENSE.txt and the repository README for provenance.
"""CUDA rigid-body trajectory optimization for the ThrowObject autonomous planner."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.optimize import Bounds, least_squares, minimize

from extdex_data_collection.autonomous.planning.dynamics import SerialArmModel
from extdex_data_collection.autonomous.objects.target_motion import TargetMotion, interception_state
from extdex_data_collection.autonomous.runtime.profiling import stage


class PlanningFailure(RuntimeError):
    """Release planning could not produce a converged, verified trajectory."""


@dataclass(frozen=True)
class JointTrajectory:
    """Physics-rate desired states and absolute-position drive commands."""

    position: torch.Tensor
    velocity: torch.Tensor
    acceleration: torch.Tensor
    commands: torch.Tensor
    release_step: int
    flight_time: float
    parameters: np.ndarray
    planning_seconds: float
    opening_step: int | None = None


@dataclass
class PlannerCaptureResources:
    """Own one device's workspace and pools for one live evaluator at a time.

    The tiny owner graphs are retained without replay so each pool remains valid
    after a planning graph closes. Value and derivative captures use separate
    pools, and a new evaluator starts only after its predecessor releases both.
    """

    stream: torch.cuda.Stream
    value_pool_owner: torch.cuda.CUDAGraph
    jacobian_pool_owner: torch.cuda.CUDAGraph
    pool_buffers: tuple[torch.Tensor, torch.Tensor]
    is_in_use: bool = False

    @classmethod
    def create(cls, device: torch.device) -> PlannerCaptureResources:
        stream = torch.cuda.Stream(device=device)
        owners = (torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph())
        buffers = []
        torch.cuda.synchronize(device)
        # PyTorch requires a live graph owner while a shared capture pool is reused.
        with torch.cuda.stream(stream):
            for owner in owners:
                owner.capture_begin(capture_error_mode="global")
                try:
                    buffers.append(torch.zeros((), device=device))
                finally:
                    owner.capture_end()
        torch.cuda.current_stream(device).wait_stream(stream)
        return cls(stream, owners[0], owners[1], (buffers[0], buffers[1]))


class CudaPlanEvaluator:
    """Cache SLSQP values and forward derivatives using fixed-shape CUDA graphs.

    The callable and all tensors it closes over must remain unchanged during this
    evaluator's lifetime. Inputs are NumPy parameter vectors; returned CPU arrays
    remain stable after later evaluations. Each collocation grid needs its own
    evaluator because its output shape and captured phase tensor differ. Close each
    evaluator before constructing the next on the same device. A shared stream and
    allocation pools bound cuBLAS workspaces and graph buffers across plans.
    """

    capture_resources: dict[torch.device, PlannerCaptureResources] = {}

    def __init__(self, evaluate: Callable[[torch.Tensor], torch.Tensor], sample: torch.Tensor) -> None:
        if sample.device.type != "cuda":
            raise ValueError("The autonomous planner evaluator requires a CUDA parameter tensor")
        self.input = sample.detach().clone()
        differentiate = torch.func.jacfwd(evaluate)
        current = torch.cuda.current_stream(sample.device)
        resources = self.capture_resources.get(sample.device)
        if resources is None:
            resources = PlannerCaptureResources.create(sample.device)
            self.capture_resources[sample.device] = resources
        if resources.is_in_use:
            raise RuntimeError("Close the previous CUDA plan evaluator before reusing this device's capture pools")
        self.resources = resources
        stream = resources.stream
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                evaluate(self.input)
                differentiate(self.input)
        current.wait_stream(stream)
        self.value_graph = torch.cuda.CUDAGraph()
        self.jacobian_graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize(sample.device)
        # Reuse allocator caches and keep Kit-wide garbage collection out of each plan.
        with torch.cuda.stream(stream):
            self.value_graph.capture_begin(pool=resources.value_pool_owner.pool(), capture_error_mode="global")
            try:
                self.output = evaluate(self.input)
            finally:
                self.value_graph.capture_end()
            self.jacobian_graph.capture_begin(pool=resources.jacobian_pool_owner.pool(), capture_error_mode="global")
            try:
                self.derivative = differentiate(self.input)
            finally:
                self.jacobian_graph.capture_end()
        current.wait_stream(stream)
        self.cached_x: np.ndarray | None = None
        self.cached_values: np.ndarray | None = None
        self.cached_jacobian: np.ndarray | None = None
        resources.is_in_use = True

    def values(self, x: np.ndarray) -> np.ndarray:
        if self.input is None:
            raise RuntimeError("Cannot evaluate a closed CUDA graph")
        if self.cached_x is None or not np.array_equal(x, self.cached_x):
            self.input.copy_(torch.from_numpy(x))
            self.value_graph.replay()
            self.cached_values = self.output.detach().cpu().numpy()
            self.cached_x = x.copy()
            self.cached_jacobian = None
        return self.cached_values

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        self.values(x)
        if self.cached_jacobian is None:
            self.jacobian_graph.replay()
            self.cached_jacobian = self.derivative.detach().cpu().numpy()
        return self.cached_jacobian

    def close(self) -> None:
        """Release captured graphs and GPU buffers while retaining returned CPU arrays."""
        if self.input is None:
            return
        self.value_graph.reset()
        self.jacobian_graph.reset()
        self.output = self.derivative = self.input = None
        self.resources.is_in_use = False


def aggregate_minimum(values: torch.Tensor, rho: float) -> torch.Tensor:
    """Kreisselmeier-Steinhauser lower bound on ``values.amin(0)``, keeping later axes.

    A quintic sampled at n collocation points yields n nearly parallel rows per
    constraint, so the active set at a solution is far larger than the 14-20
    variables can support independently. SQP then solves a rank-deficient
    subproblem and its line search stalls. Collapsing the sample axis into one
    smooth row per constraint removes that degeneracy. The result never exceeds
    the true minimum, so satisfying it satisfies every sample; the gap is at most
    log(samples near the minimum)/rho.
    """
    return -torch.logsumexp(-rho * values, dim=0) / rho


def average_drive_commands(commands: torch.Tensor, interval: int) -> torch.Tensor:
    """Project planned targets onto upcoming constant-command intervals.

    Each row averages the next ``interval`` native-step targets. The collector
    selects rows on its action clock and holds them. Extending the final target
    covers the last partial interval. This uses only the offline candidate plan.
    """
    if interval == 1:
        return commands
    extended = torch.cat((commands, commands[-1:].expand(interval - 1, -1)))
    cumulative = torch.cat((torch.zeros_like(commands[:1]), extended.cumsum(dim=0)))
    return (cumulative[interval:] - cumulative[:-interval]) / interval


def quintic_segment(
    start_position: torch.Tensor,
    start_velocity: torch.Tensor,
    end_position: torch.Tensor,
    end_velocity: torch.Tensor,
    duration: torch.Tensor,
    phase: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a joint-space quintic with zero acceleration at both ends.

    Joint vectors have shape (6,), duration is a scalar in seconds, and phase is
    a vector in [0, 1]. Outputs have shape (len(phase), 6), in rad, rad/s, rad/s².
    """
    delta = end_position - start_position
    start_tangent, end_tangent = duration * start_velocity, duration * end_velocity
    c3 = 10 * delta - 6 * start_tangent - 4 * end_tangent
    c4 = -15 * delta + 8 * start_tangent + 7 * end_tangent
    c5 = 6 * delta - 3 * start_tangent - 3 * end_tangent
    s = phase[:, None]
    position = start_position + start_tangent * s + c3 * s**3 + c4 * s**4 + c5 * s**5
    velocity = (start_tangent + 3 * c3 * s**2 + 4 * c4 * s**3 + 5 * c5 * s**4) / duration
    acceleration = (6 * c3 * s + 12 * c4 * s**2 + 20 * c5 * s**3) / duration.square()
    return position, velocity, acceleration


class ThrowPlanner:
    """Solve a small constrained release problem using CUDA derivatives and SLSQP.

    Coordinates are robot-root-relative. The model follows the scene's gravity
    flags and assumes a rigid grasp until release, followed by drag-free flight.
    Link-origin clearance is a coarse planning constraint; the physical rollout
    decides whether contact, tracking, release, and box containment are valid.
    """

    def __init__(
        self,
        model: SerialArmModel,
        *,
        joint_limits: torch.Tensor,
        velocity_limits: torch.Tensor,
        effort_limits: torch.Tensor,
        stiffness: torch.Tensor,
        damping: torch.Tensor,
        table_height: float,
        payload_radius: float,
        control_dt: float,
        action_update_interval: int = 1,
        collision_geometry=None,
        timing_weight: float = 0.01,
        arrival_ratio: float = 1.0,
        aggregate_rho: float = 100.0,
        collision_beta: float = 500.0,
        flight_wall=None,
        grip_constraint=None,
        payload_vertices_in_wrist=None,
    ) -> None:
        self.model = model
        reference = model.reference_joint_positions
        self.joint_limits = joint_limits.to(reference)
        self.velocity_limits = velocity_limits.to(reference) * 0.9
        self.effort_limits = effort_limits.to(reference) * 0.9
        self.stiffness = stiffness.to(reference)
        self.damping = damping.to(reference)
        if torch.any(self.stiffness <= 0) or control_dt <= 0:
            raise ValueError("The autonomous planner requires positive position-drive stiffness and control_dt")
        self.table_height = table_height
        self.payload_radius = payload_radius
        self.payload_vertices_in_wrist = (None if payload_vertices_in_wrist is None
                                          else payload_vertices_in_wrist.to(reference))
        self.control_dt = control_dt
        self.action_update_interval = action_update_interval
        self.collision_geometry = collision_geometry
        self.flight_wall = flight_wall
        self.grip_constraint = grip_constraint
        if flight_wall is not None and (bool((model.gravity[:2] != 0).any()) or model.gravity[2] >= 0):
            raise ValueError("Wall crossing requires downward gravity without horizontal acceleration")
        if timing_weight < 0 or arrival_ratio < 0:
            raise ValueError("Release timing weight and arrival ratio must be nonnegative")
        if aggregate_rho < 0 or collision_beta < 0:
            raise ValueError("Constraint aggregation and collision smoothing factors must be nonnegative")
        self.timing_weight = timing_weight
        self.arrival_ratio = arrival_ratio
        self.aggregate_rho = aggregate_rho
        self.collision_beta = collision_beta

    def inverse_kinematics(
        self,
        point_position: torch.Tensor,
        point_in_wrist: torch.Tensor,
        start_position: torch.Tensor,
        wrist_rotation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Find a nearby arm pose for a TCP position and optional wrist orientation."""
        return solve_inverse_kinematics(self.model, self.joint_limits, point_position,
                                        point_in_wrist, start_position, wrist_rotation)


    def _violated_constraint(self, values):
        """Name the constraint block holding the minimum of a failed solve."""
        spec = getattr(self, "_row_spec", None)
        if not spec or sum(size for _, size in spec) != values.numel():
            return "constraint block unknown"
        index = int(values.argmin())
        start = 0
        for name, size in spec:
            if index < start + size:
                return f"worst row: {name}"
            start += size
        return "constraint block unknown"

    def payload_bottom(self, q, held_position):
        """Support height of the frozen measured assembly, or the primitive sphere."""
        if self.payload_vertices_in_wrist is None:
            return held_position[:, 2] - self.payload_radius
        position, rotation = self.model.forward(q)
        heights = position[:, 2, None] + rotation[:, 2, :] @ self.payload_vertices_in_wrist.T
        # Keep the existing conservative COM clearance as well as checking the
        # measured assembly; internal motion can change its support during flight.
        return torch.minimum(heights.amin(-1), held_position[:, 2] - self.payload_radius)

    def drive_commands(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
        *,
        payload_mass: torch.Tensor,
        point_in_wrist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compensate the existing PD drive through its absolute-position action.

        The action interface sets zero target velocity, so Kd * desired velocity
        and rigid-body inverse-dynamics torque are included in the position offset.
        PhysX tracking remains the authority; no direct effort or velocity is injected.
        """
        torque = self.model.inverse_dynamics(position, velocity, acceleration, payload_mass, point_in_wrist)
        return position + (torque + self.damping * velocity) / self.stiffness, torque

    @stage("throw_optimization")
    def plan(
        self,
        *,
        start_position: torch.Tensor,
        start_velocity: torch.Tensor,
        point_in_wrist: torch.Tensor,
        payload_mass: float,
        opening_position: torch.Tensor,
        target_motion: TargetMotion | None = None,
        aperture=None,
        hole=None,
        dart=None,
        warm_start: np.ndarray | None = None,
        release_delay: float = 0.05,
        fixed_duration: float | None = None,
        optimize_start: bool = False,
        start_anchor: float = 0.005,
        verify_only: bool = False,
    ) -> JointTrajectory:
        """Optimize release pose, velocity, motion duration, and time to the opening.

        ``target_motion`` is stamped at the start of arm execution. Arrival is
        predicted at throw duration + flight time, including during the final
        release-clock solve. Simulator time must not advance between planning
        and execution. Arrival slope and timing cost use target-relative speed.

        With ``optimize_start``, six additional parameters choose a stationary
        preparation posture. The caller must reach it through collision-checked
        motion and replan from the measured state before executing the throw.
        Nothing here constrains that reaching motion, so a caller whose planner
        rejects the posture should re-solve with a larger ``start_anchor``, which
        weights the posture toward the current joint positions.
        Seventeen collocation points initially bound joint position, speed, torque,
        drive command, table clearance, and the arrival slope at the target. The
        objective also penalizes how far the landing point moves per second of
        release-timing error. If physics-step verification fails,
        refine to 33, 65, and finally every physics step while optimizing duration.
        If the first initialization fails, try one higher, forward release
        pose with its ballistic velocity. Both attempts use the same objective and
        verification; an infeasible plan raises instead of returning a demo.
        """
        started = time.perf_counter()
        if verify_only and (warm_start is None or optimize_start):
            raise ValueError("Bank verification requires 14 parameters and a measured fixed start")
        reference = self.model.reference_joint_positions
        q0, qd0 = start_position.to(reference), start_velocity.to(reference)
        if optimize_start:
            qd0 = torch.zeros_like(qd0)
        point = point_in_wrist.to(reference)
        mass = reference.new_tensor(payload_mass)
        target = opening_position.to(reference)
        motion = None if target_motion is None else target_motion.to(reference)
        dart = None if dart is None else dart.to(reference)
        gate = None if aperture is None else aperture.to(reference)
        if hole is not None:
            # Aim compensation belongs to the nominal flight model. Task scoring
            # always uses the unchanged physical opening in the environment.
            hole = replace(hole.to(reference), center=target)
        if gate is not None and (bool((self.model.gravity[:2] != 0).any()) or self.model.gravity[2] >= 0):
            raise ValueError("Aperture crossing requires downward gravity without horizontal acceleration")
        moving_body_ids = torch.nonzero(self.model.body_depths >= 3, as_tuple=False).flatten()
        collision_margin = None
        if self.collision_geometry is not None:
            initial_clearance = self.collision_geometry.clearance(q0).detach()
            if not torch.isfinite(initial_clearance).all() or (initial_clearance < 0).any():
                raise PlanningFailure("Throw starts in collision in the calibrated sphere model")
            # Preserve a small gap without making an already-close valid start infeasible.
            collision_margin = initial_clearance.clamp(max=0.002) / 2

        def evaluate(x: torch.Tensor, phase: torch.Tensor, aggregate: bool = True) -> torch.Tensor:
            initial = x[14:20] if optimize_start else q0
            q, qd, qdd = quintic_segment(initial, qd0, x[:6], x[6:12], x[12], phase)
            commands, torques = self.drive_commands(q, qd, qdd, payload_mass=mass, point_in_wrist=point)
            release_position, release_velocity = self.model.point_state(x[:6], x[6:12], point)
            flight_position = release_position + release_velocity * x[13] + 0.5 * self.model.gravity * x[13].square()
            if dart is not None:
                flight_position = dart.state(self.model, x[:6], x[6:12], point, x[13])[0]
            flight_velocity = release_velocity + self.model.gravity * x[13]
            arrival_target, target_velocity = interception_state(target, x[12], x[13], motion)
            relative_velocity = flight_velocity - target_velocity
            # Shifting the detach instant by dt moves the landing point by
            # (release_velocity + release_acceleration * flight_time) * dt. The quintic
            # ends at zero joint acceleration, so qdd[-1] leaves the centripetal and
            # Coriolis terms, which are what a rotating arm cannot avoid.
            # The target also moves during that timing error.
            release_acceleration = self.model.point_acceleration(x[:6], x[6:12], qdd[-1], point)
            timing_sensitivity = release_velocity + release_acceleration * x[13] - target_velocity
            held_position, _ = self.model.point_state(q, qd, point)
            bodies, _ = self.model.body_poses(q)
            moving_body_height = bodies[:, moving_body_ids, 2]
            low, high = self.joint_limits.unbind(-1)
            # Every row is scaled to O(1) so that one feasibility tolerance means the
            # same thing everywhere. The height rows were previously raw metres, two
            # orders of magnitude below the dimensionless rows, which let the solver
            # trade a real table collision against a negligible limit margin.
            names = ["joint lower", "joint upper", "command lower", "command upper",
                     "joint velocity", "joint torque", "payload table clearance",
                     "link table clearance"]
            per_sample = [
                (q - low - 0.01) / 2,
                (high - 0.01 - q) / 2,
                (commands - low - 0.01) / 2,
                (high - 0.01 - commands) / 2,
                1 - (qd / self.velocity_limits).square(),
                1 - (torques / self.effort_limits).square(),
                # Cover the measured 44.4 mm tracking dip plus 15 mm of nominal gap.
                ((self.payload_bottom(q, held_position) - self.table_height - 0.06) / 0.05)[:, None],
                (moving_body_height - self.table_height - 0.06) / 0.05,
            ]
            if self.grip_constraint is not None:
                wrench = self.model.payload_wrench(q, qd, qdd, point, mass)
                grip_rows = self.grip_constraint.margins(wrench)
                # Match the actual gripper-open command, including its one-step
                # convention. Opening/force decay is deliberately not modeled.
                open_time = x[12]-(round(release_delay/self.control_dt)+1)*self.control_dt
                closed = phase*x[12] <= open_time
                per_sample.append(torch.where(closed[:,None], grip_rows, torch.ones_like(grip_rows)))
                names.append('grip friction and wrench balance')
            if self.collision_geometry is not None:
                # Scale metres to match the other dimensionless constraints. A softmin
                # keeps the closest-pair switch differentiable; cuRobo and the exact
                # clearance below still verify every returned sample.
                beta = self.collision_beta if aggregate else None
                per_sample.append(
                    (self.collision_geometry.clearance(q, beta=beta) - collision_margin) / 0.05)
                names.append("collision clearance")
            if self.flight_wall is not None:
                per_sample.append((self.flight_wall.held_clearance(held_position, self.payload_radius)/.1)[:, None])
                names.append("held cube before wall")
            if gate is not None:
                per_sample.append((gate.held_clearance(held_position, phase*x[12], self.payload_radius)/.05)[:, None])
                names.append("held cube versus moving cover")
            if dart is not None:
                _, held_rotation = self.model.forward(q)
                held_axis = held_rotation @ dart.axis_in_wrist
                per_sample.append(((target[0]-held_position[:,0]-dart.tip_length*held_axis[:,0]-.04)/.1)[:,None])
                names.append("held dart before target")
                per_sample.append(((q[:,4]-dart.minimum_wrist_2)/.5)[:,None])
                names.append("dart wrist posture")
            if aggregate and self.aggregate_rho:
                rows = [aggregate_minimum(block, self.aggregate_rho) for block in per_sample]
            else:
                rows = [block.flatten() for block in per_sample]
            # Names travel with the rows: the collision block is conditional, so a
            # fixed list would mislabel every row after it when it is absent.
            if hole is not None:
                terminal = hole.constraints(release_position, release_velocity, x[13], self.model.gravity)
                terminal_names = [("hole release side", 1), ("hole inward speed", 1),
                    ("hole entry after release", 1), ("hole entry before aim", 1),
                    ("hole exit after aim", 1), ("hole swept clearance", 9)]
            elif dart is None:
                terminal = torch.stack(((-relative_velocity[2]-.2)/5.,
                    (relative_velocity[2].square()-self.arrival_ratio**2*relative_velocity[:2].square().sum())/10.))
                terminal_names = [("descent at target",1),("arrival slope",1)]
            else:
                terminal = dart.constraints(self.model,x[:6],x[6:12],point,x[13],target)
                terminal_names = [("dart release before board",1),("dart forward impact",1),
                    ("dart tip-first axis",1),("dart impact alignment",1),
                    ("dart launch alignment",1),("dart release spin",1),("dart flight rotation",1),("dart release wrist posture",1)]
            self._row_spec = [(n,int(r.numel())) for n,r in zip(names,rows)]+terminal_names
            inequalities = torch.cat([row.flatten() for row in rows]+[terminal])
            if self.flight_wall is not None:
                wall_rows = self.flight_wall.constraints(release_position, release_velocity,
                                                        x[13], self.payload_radius, self.model.gravity)
                self._row_spec += [("wall release side", 1), ("wall forward speed", 1),
                                   ("wall upward launch", 1), ("wall crossed before landing", 1),
                                   ("wall flight clearance", 2)]
                inequalities = torch.cat((inequalities, wall_rows))
            if gate is not None:
                gate_rows = gate.constraints(release_position, release_velocity, x[12], x[13],
                                             self.payload_radius, self.model.gravity, motion)
                self._row_spec += [("release above aperture", 1), ("aperture entered after release", 1),
                                   ("aperture cleared before box arrival", 1),
                                   ("solid sliding wall edge clearance", gate.fractions.numel()),
                                   ("exposed gap inside moving box", 2*gate.fractions.numel())]
                inequalities = torch.cat((inequalities, gate_rows))
            objective = (
                0.02 * (qd / self.velocity_limits).square().mean()
                + 0.003 * qdd.square().mean()
                + 0.01 * (x[:6] - initial).square().sum()
                + start_anchor * (initial - q0).square().sum()
                + 0.03 * x[12]
                + self.timing_weight * timing_sensitivity.square().sum()
            )
            return torch.cat((objective.reshape(1), flight_position - arrival_target, inequalities))

        low, high = self.joint_limits.detach().cpu().numpy().T
        speed = self.velocity_limits.detach().cpu().numpy()
        lower = np.concatenate((low + 0.01, -speed, [0.3, 0.05 if dart is not None else 0.15]))
        upper = np.concatenate((high - 0.01, speed, [2.5, 1.2]))
        if optimize_start:
            lower = np.concatenate((lower, low + 0.01))
            upper = np.concatenate((upper, high - 0.01))
        if fixed_duration is not None:
            if not np.isfinite(fixed_duration) or not lower[12] <= fixed_duration <= upper[12]:
                raise ValueError("fixed_duration must be within the throw-duration bounds [0.3, 2.5] s")
            if not np.isclose(fixed_duration / self.control_dt, round(fixed_duration / self.control_dt),
                              rtol=0, atol=1e-7):
                raise ValueError("fixed_duration must be an integer number of physics steps")
            lower[12] = upper[12] = fixed_duration

        def release_seed(seed_position: torch.Tensor) -> np.ndarray:
            release_q = self.inverse_kinematics(seed_position, point, q0)
            flight = 0.55
            duration = 1.2 if fixed_duration is None else fixed_duration
            seed_target, _ = interception_state(target, duration, flight, motion)
            desired_velocity = (seed_target - seed_position - 0.5 * self.model.gravity * flight**2) / flight
            release_qd = torch.linalg.lstsq(self.model.jacobian(release_q, point)[:3], desired_velocity).solution
            seed = np.concatenate((release_q.cpu().numpy(), release_qd.cpu().numpy(), [duration, flight]))
            return np.concatenate((seed, q0.cpu().numpy())) if optimize_start else seed

        def seed_toward_target(reach: float, height: float) -> torch.Tensor:
            """A release point `reach` metres along the horizontal bearing to the target.

            The bearing matters: these were literals assuming the target lay on the
            root frame's +x axis, which silently seeds the throw backwards for a
            robot whose heading puts the destination elsewhere. With the target on
            +x this reproduces the original constants exactly.
            """
            bearing = target[:2] / target[:2].norm().clamp_min(1e-6)
            seed_position = target.new_zeros(3)
            seed_position[:2] = bearing * reach
            seed_position[2] = height
            if gate is not None:
                seed_position[2] = max(height, float(gate.center[2])+gate.thickness/2+
                                       self.payload_radius+gate.margin+.04)
            if self.flight_wall is not None:
                seed_position[0] = torch.minimum(seed_position[0],
                    self.flight_wall.faces(self.payload_radius, target)[0]-self.flight_wall.launch_margin-.03)
                seed_position[2] = max(height, self.flight_wall.center[2]+
                    self.flight_wall.size[2]/2+self.payload_radius+self.flight_wall.clearance+.06)
            return seed_position

        if warm_start is None:
            seed = (dart.initial_parameters(self.model,self.joint_limits,self.velocity_limits,q0,point,target)
                    if dart is not None else release_seed(seed_toward_target(0.8, 0.4)))
        else:
            seed = np.asarray(warm_start, dtype=np.float64).copy()
            count = 20 if optimize_start else 14
            if seed.shape != (count,) or not np.isfinite(seed).all():
                raise ValueError(f"A warm start must contain {count} finite trajectory parameters")
        if verify_only:
            # Rebuild from the measured held pose. No optimizer, state teleport,
            # relaxed limits, or command-clock rounding is allowed on this path.
            if (seed < lower).any() or (seed > upper).any():
                raise PlanningFailure("Bank candidate exceeds parameter bounds")
            release_step = round(seed[12] / self.control_dt)
            open_step = release_step - round(release_delay / self.control_dt) - 1
            if (not np.isclose(seed[12], release_step*self.control_dt, atol=1e-9, rtol=0)
                    or open_step < 0 or open_step % self.action_update_interval):
                raise PlanningFailure("Bank release is not aligned with the current command clock")
            x = reference.new_tensor(seed)
            dense_phase = torch.linspace(0, 1, release_step+1, device=reference.device, dtype=reference.dtype)
            checked = evaluate(x, dense_phase, aggregate=False).detach()
            if (not torch.isfinite(checked).all() or checked[1:4].norm().item() > .003
                    or checked[4:].min().item() < -.002):
                raise PlanningFailure("Bank candidate failed dense dynamics/landing verification")
            q, qd, qdd = quintic_segment(q0, qd0, x[:6], x[6:12], x[12], dense_phase)
            if self.collision_geometry is not None and not bool((self.collision_geometry.clearance(q) >= 0).all()):
                raise PlanningFailure("Bank candidate failed dense collision verification")
            commands, _ = self.drive_commands(q, qd, qdd, payload_mass=mass, point_in_wrist=point)
            return JointTrajectory(position=q, velocity=qd, acceleration=qdd, commands=commands,
                release_step=release_step, flight_time=float(seed[13]), parameters=seed,
                planning_seconds=time.perf_counter()-started)
        for initialization in range(2):
            if initialization == 1:
                if dart is not None:
                    print(f"Dart release initialization retry: {result.message}; "
                          f"tip error={checked[1:4].norm().item():.4f} m; "
                          f"{self._violated_constraint(checked[4:])}", flush=True)
                # A low release seed can stall where the held-object gap and five
                # terminal joint-speed limits are active. Try one higher, forward
                # IK pose to enter a different feasible arm configuration.
                seed = (dart.initial_parameters(self.model,self.joint_limits,self.velocity_limits,q0,point,target,seed=713)
                        if dart is not None else release_seed(seed_toward_target(0.9, 0.55)))
            seed = np.clip(seed, lower, upper)
            release_step = None
            for collocation_count in (17, 33, 65, None):
                if collocation_count is None:
                    # Use the verification grid when coarser samples miss an extremum.
                    assert release_step is not None
                    collocation_count = release_step + 1
                phases = torch.linspace(0, 1, collocation_count, device=reference.device, dtype=reference.dtype)
                evaluator = CudaPlanEvaluator(lambda x: evaluate(x, phases), reference.new_tensor(seed))
                try:
                    # Keep duration free to satisfy torque peaks exposed by finer grids before quantization.
                    result = minimize(
                        lambda x: evaluator.values(x)[0],
                        seed,
                        method="SLSQP",
                        jac=lambda x: evaluator.jacobian(x)[0],
                        bounds=Bounds(lower, upper),
                        constraints=(
                            {
                                "type": "eq",
                                "fun": lambda x: evaluator.values(x)[1:4],
                                "jac": lambda x: evaluator.jacobian(x)[1:4],
                            },
                            {
                                "type": "ineq",
                                "fun": lambda x: evaluator.values(x)[4:],
                                "jac": lambda x: evaluator.jacobian(x)[4:],
                            },
                        ),
                        options={"maxiter": 100, "ftol": 1e-7},
                    )
                finally:
                    evaluator.close()
                x = reference.new_tensor(result.x)
                release_step = (
                    round(fixed_duration / self.control_dt)
                    if fixed_duration is not None
                    else int(np.ceil(result.x[12] / self.control_dt))
                )
                x[12] = release_step * self.control_dt
                dense_phase = torch.linspace(0, 1, release_step + 1, device=reference.device, dtype=reference.dtype)
                # Verification must see every sample and the exact clearance, never the
                # smooth lower bounds the solver optimizes against.
                checked = evaluate(x, dense_phase, aggregate=False).detach()
                verified = result.success and checked[1:4].norm().item() <= 0.003 and checked[4:].min().item() >= -0.002
                if verified and self.collision_geometry is not None:
                    initial = x[14:20] if optimize_start else q0
                    dense_q, _, _ = quintic_segment(initial, qd0, x[:6], x[6:12], x[12], dense_phase)
                    verified = bool((self.collision_geometry.clearance(dense_q) >= 0).all())
                # A coarse solve can hit its iteration/line-search limit near a
                # torque extremum between samples. Refine that candidate too;
                # previously this discarded it before the denser constraints
                # could move it to a feasible solution.
                if verified or not np.isfinite(result.x).all():
                    break
                seed = x.cpu().numpy()
            if verified:
                break
        if fixed_duration is None and result.success and (self.action_update_interval > 1 or not verified):
            # Select an opening tick, then solve again with its release endpoint
            # fixed. Even at native action rate, rounding a converged continuous
            # duration can move a torque/collision extremum across its limit.
            # Re-solving is bounded: a fixed-duration call never enters here.
            delay_steps = round(release_delay / self.control_dt)
            minimum_tick = int(np.ceil((0.3 / self.control_dt - delay_steps - 1) / self.action_update_interval))
            maximum_tick = int(np.floor((2.5 / self.control_dt - delay_steps - 1) / self.action_update_interval))
            opening_tick = np.clip(
                round((release_step - delay_steps - 1) / self.action_update_interval), minimum_tick, maximum_tick
            )
            duration = (opening_tick * self.action_update_interval + delay_steps + 1) * self.control_dt
            trajectory = self.plan(
                start_position=start_position,
                start_velocity=start_velocity,
                point_in_wrist=point_in_wrist,
                payload_mass=payload_mass,
                opening_position=opening_position,
                target_motion=target_motion,
                aperture=aperture,
                hole=hole,
                dart=dart,
                warm_start=x.cpu().numpy(),
                release_delay=release_delay,
                fixed_duration=duration,
                optimize_start=optimize_start,
                start_anchor=start_anchor,
            )
            return replace(trajectory, planning_seconds=time.perf_counter() - started)
        if not verified:
            raise PlanningFailure(
                f"Throw optimization failed: {result.message}; opening error={checked[1:4].norm().item():.4f} m;"
                f" minimum constraint={checked[4:].min().item():.4f}"
                f" ({self._violated_constraint(checked[4:])})"
            )
        initial = x[14:20] if optimize_start else q0
        q, qd, qdd = quintic_segment(initial, qd0, x[:6], x[6:12], x[12], dense_phase)
        commands, _ = self.drive_commands(q, qd, qdd, payload_mass=mass, point_in_wrist=point)
        return JointTrajectory(
            position=q,
            velocity=qd,
            acceleration=qdd,
            commands=commands,
            release_step=release_step,
            flight_time=float(result.x[13]),
            parameters=x.cpu().numpy(),
            planning_seconds=time.perf_counter() - started,
        )


def solve_inverse_kinematics(model, joint_limits, point_position, point_in_wrist,
                             start_position, wrist_rotation=None):
    """Bounded least-squares IK for a TCP position and optional wrist orientation.

    Shared by the throw planner and the planner-free IK motion path, so both
    resolve a pose the same way. Raises PlanningFailure if the position error
    exceeds 3 mm or a requested orientation is off by more than 0.03 rad.
    """
    start_position = start_position.to(model.reference_joint_positions)
    point_position = point_position.to(start_position)
    point_in_wrist = point_in_wrist.to(start_position)

    def residual(q: torch.Tensor) -> torch.Tensor:
        position, rotation = model.forward(q)
        errors = [position + rotation @ point_in_wrist - point_position]
        if wrist_rotation is not None:
            errors.append(0.15 * (rotation - wrist_rotation.to(q)).flatten())
        errors.append(0.001 * (q - start_position))
        return torch.cat(errors)

    def evaluate(q: np.ndarray) -> np.ndarray:
        return residual(start_position.new_tensor(q)).detach().cpu().numpy()

    def jacobian(q: np.ndarray) -> np.ndarray:
        return torch.func.jacfwd(residual)(start_position.new_tensor(q)).detach().cpu().numpy()

    bounds = joint_limits.to(start_position).detach().cpu().numpy()
    result = least_squares(
        evaluate,
        start_position.detach().cpu().numpy(),
        jac=jacobian,
        bounds=(bounds[:, 0] + 0.01, bounds[:, 1] - 0.01),
        max_nfev=80,
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
    )
    if not result.success or np.linalg.norm(result.fun[:3]) > 0.003:
        raise PlanningFailure(f"Grasp/release IK failed: {result.message}; position error={result.fun[:3]}")
    solved = start_position.new_tensor(result.x)
    if wrist_rotation is not None:
        _, rotation = model.forward(solved)
        cosine = ((rotation.T @ wrist_rotation.to(rotation)).trace() - 1) / 2
        angle = torch.acos(cosine.clamp(-1, 1)).item()
        if angle > 0.03:
            raise PlanningFailure(f"Grasp IK orientation error {angle:.4f} rad exceeds 0.03 rad")
    return solved
