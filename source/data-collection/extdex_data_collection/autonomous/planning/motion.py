"""cuRobo v0.7.6 adapter, calibrated to the live articulation instead of a different UR5 asset."""
from pathlib import Path
from dataclasses import replace
import itertools
import xml.etree.ElementTree as ET
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from extdex_data_collection.autonomous.planning.collision import CollisionGeometry, joint_frames
from extdex_data_collection.autonomous.runtime.profiling import measure, stage


def _numbers(values):
    return " ".join(str(float(v)) for v in values)


@stage("robot_geometry_export")
def export_robot(model, robot, joint_names, directory, *, geometry_file=None, env_id=0):
    """Export a six-joint calibrated chain and conservative USD collider spheres.

    At the measured reference angles, each joint frame has +Z along its measured
    axis and its origin at the measured anchor. Fixed rotations cancel those angles.
    Finger geometry is frozen at export: rebuild after changing the grasp.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    import isaaclab.sim as sim
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tree = ET.Element("robot", name="calibrated_ur5e")
    ET.SubElement(tree, "link", name="base")
    anchors = model.joint_origins.cpu().numpy()
    axes = model.joint_axes.cpu().numpy()
    frames = joint_frames(axes)
    qref = model.reference_joint_positions.cpu().numpy()
    ids = list(model.arm_joint_ids)
    limits = robot.data.joint_pos_limits[env_id, ids].cpu().numpy()
    speeds = robot.data.joint_vel_limits[env_id, ids].cpu().numpy()
    efforts = robot.data.joint_effort_limits[env_id, ids].cpu().numpy()
    for i, name in enumerate(joint_names):
        ET.SubElement(tree, "link", name=f"link{i+1}")
        joint = ET.SubElement(tree, "joint", name=name, type="revolute")
        ET.SubElement(joint, "parent", link="base" if i == 0 else f"link{i}")
        ET.SubElement(joint, "child", link=f"link{i+1}")
        parent_rotation = frames[i-1] if i else np.eye(3)
        offset = parent_rotation.T @ (anchors[i] - (anchors[i-1] if i else 0))
        origin_rotation = parent_rotation.T @ frames[i] @ Rotation.from_rotvec([0, 0, -qref[i]]).as_matrix()
        rpy = Rotation.from_matrix(origin_rotation).as_euler("xyz")
        ET.SubElement(joint, "origin", xyz=_numbers(offset), rpy=_numbers(rpy))
        ET.SubElement(joint, "axis", xyz="0 0 1")
        ET.SubElement(joint, "limit", lower=str(limits[i, 0]), upper=str(limits[i, 1]),
                      velocity=str(speeds[i]), effort=str(efforts[i]))
    for name in ("wrist", "payload"):
        ET.SubElement(tree, "link", name=name)
        joint = ET.SubElement(tree, "joint", name=f"{name}_fixed", type="fixed")
        ET.SubElement(joint, "parent", link="link6" if name == "wrist" else "wrist")
        ET.SubElement(joint, "child", link=name)
        offset = frames[-1].T @ (model.wrist_position.cpu().numpy() - anchors[-1]) if name == "wrist" else np.zeros(3)
        rpy = Rotation.from_matrix(frames[-1].T @ model.wrist_rotation.cpu().numpy()).as_euler("xyz") if name == "wrist" else np.zeros(3)
        ET.SubElement(joint, "origin", xyz=_numbers(offset), rpy=_numbers(rpy))
    path = directory / "robot.urdf"
    ET.ElementTree(tree).write(path, encoding="unicode")

    stage = sim.get_current_stage()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_,
        UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
    bounds = []
    for index, depth in enumerate(model.body_depths.tolist()):
        if depth == 0:
            continue  # fixed base/table mounting contact
        prim = stage.GetPrimAtPath(robot.root_physx_view.link_paths[env_id][index])
        # Bound each authored collision shape in the actor frame. A union of
        # visuals can enclose large empty gaps when USD reads back moving
        # gripper transforms, creating false self/table collisions.
        shapes = []
        descendants = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        for child in descendants:
            if child != prim and child.HasAPI(UsdPhysics.RigidBodyAPI):
                descendants.PruneChildren()
                continue
            # This robot also authors CollisionAPI on Xform parents of meshes.
            if child.HasAPI(UsdPhysics.CollisionAPI):
                if UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get():
                    shapes.append(bbox.ComputeRelativeBound(child, prim).ComputeAlignedRange())
                    descendants.PruneChildren()
        if not shapes:
            # Retain a conservative visual cover for collision-less attachments
            # rather than silently omitting them from motion validation.
            shapes = [bbox.ComputeUntransformedBound(prim).ComputeAlignedRange()]
        # Tile the bounding box. Each sphere encloses one tile including its corners.
        # Coarse 4 cm cells overhang slender fingers enough to report a table
        # collision after a valid closure. Keep the same conservative cover,
        # with finer cells for the wrist/gripper near intended contact.
        cell_size = 0.025 if depth == 6 else 0.04
        for box in shapes:
            low, high = np.array(box.GetMin()), np.array(box.GetMax())
            if not np.isfinite([low, high]).all() or np.any(high < low):
                raise ValueError(f"Cannot bound robot collision geometry: {prim.GetPath()}")
            counts = np.maximum(1, np.ceil((high-low)/cell_size).astype(int))
            if np.prod(counts) > 2000:
                raise ValueError(f"Unexpectedly large collision bounds: {prim.GetPath()}")
            bounds.append((index, depth, low, high, cell_size))
    # USD readback can change the aligned bounds (notably with particle scenes).
    # Stay below cuRobo's hard limit by coarsening the cover, never dropping
    # geometry. Every tile's corners remain enclosed by its sphere.
    scale = 1.0
    def tile_counts(low, high, size):
        return np.maximum(1, np.ceil((high-low)/(size*scale)).astype(int))
    while 1 + sum(int(np.prod(tile_counts(lo, hi, size))) for _, _, lo, hi, size in bounds) >= 1024:
        scale *= 1.1
    if scale > 1.0:
        print(f"Collision sphere cover spacing scaled by {scale:.3f} to fit cuRobo; full bounds retained", flush=True)
    if geometry_file is not None:
        # Optional benchmark artifact: the same conservative collider bounds,
        # expressed in calibrated link frames, for testing native sphere fitters.
        import json
        geometry = []
        for index, depth, low, high, cell_size in bounds:
            rotation = frames[depth-1].T @ model.body_rotations[index].cpu().numpy()
            center = frames[depth-1].T @ (model.body_rotations[index].cpu().numpy() @ ((low+high)/2)
                     + model.body_positions[index].cpu().numpy() - anchors[depth-1])
            xyzw = Rotation.from_matrix(rotation).as_quat()
            geometry.append(dict(link=f"link{depth}", dims=(high-low).tolist(),
                                 pose=np.concatenate((center, xyzw[3:], xyzw[:3])).tolist(),
                                 original_spheres=int(np.prod(tile_counts(low, high, cell_size)))))
        Path(geometry_file).write_text(json.dumps(geometry, indent=2) + "\n")
    spheres = {f"link{i}": [] for i in range(1, 7)}
    for index, depth, low, high, cell_size in bounds:
        counts = tile_counts(low, high, cell_size)
        cell = (high-low)/counts
        radius = max(0.001, np.linalg.norm(cell)/2)
        rotation = model.body_rotations[index].cpu().numpy()
        position = model.body_positions[index].cpu().numpy()
        for grid in itertools.product(*(range(n) for n in counts)):
            center = low + (np.array(grid)+0.5)*cell
            local = frames[depth-1].T @ (rotation @ center + position - anchors[depth-1])
            spheres[f"link{depth}"].append({"center": local.tolist(), "radius": float(radius)})
    spheres["payload"] = [{"center": [0., 0., 0.], "radius": -1.0}]
    # cuRobo 0.7.6 aborts in its CUDA kernel at 1024 spheres. Report the
    # incompatible geometry in Python so the run can close its recording.
    if sum(len(values) for values in spheres.values()) >= 1024:
        raise ValueError("Calibrated robot needs fewer than 1024 collision spheres for cuRobo 0.7.6")
    links = list(spheres)
    ignores = {f"link{i}": [f"link{j}" for j in range(i+1, min(7, i+3))] for i in range(1, 7)}
    ignores["link6"].append("payload")  # intended gripper/object contact
    return {"kinematics": {"urdf_path": str(path.resolve()), "base_link": "base", "ee_link": "wrist",
        "collision_link_names": links, "collision_spheres": spheres,
        "collision_sphere_buffer": 0.0, "self_collision_ignore": ignores,
        "self_collision_buffer": {name: 0.0 for name in links},
        "use_global_cumul": True,
        "cspace": {"joint_names": joint_names, "retract_config": qref.tolist(),
                   "null_space_weight": [1.]*6, "cspace_distance_weight": [1.]*6,
                   "max_acceleration": 12.0, "max_jerk": 500.0}}}


class MotionPlanner:
    @stage("motion_planner_setup")
    def __init__(self, model, robot, context, directory, dt, *, robot_config=None, use_cuda_graph=False,
                 self_collision_opt=True, env_id=0):
        try:
            from curobo.types.base import TensorDeviceType
            from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
            from curobo.geom.types import WorldConfig
        except ImportError as exc:
            raise RuntimeError("Install cuRobo v0.7.6 and its compiled CUDA extensions; see the repository README") from exc
        self.names = context.arm_joint_names
        self.tensor = TensorDeviceType(device=model.reference_joint_positions.device)
        config = robot_config if robot_config is not None else export_robot(model, robot, self.names, directory, env_id=env_id)
        self.robot_collision_geometry = CollisionGeometry.from_config(model, config, context.collision_world())
        self.collision_geometry = self.robot_collision_geometry
        self.generator = MotionGen(MotionGenConfig.load_from_robot_config(
            config, WorldConfig.from_dict(context.collision_world()), self.tensor,
            interpolation_dt=dt, use_cuda_graph=use_cuda_graph,
            self_collision_opt=self_collision_opt, self_collision_check=True,
            collision_cache={"obb": 16}))
        print(f"cuRobo settings: use_cuda_graph={use_cuda_graph}, "
              f"self_collision_opt={self_collision_opt}, self_collision_check=True", flush=True)
        self.dt = dt
        # Refuse a robot-model frame or ordering mismatch before attempting motion.
        from curobo.types.state import JointState
        reference = model.reference_joint_positions.float()
        q = torch.stack((reference, reference + .02, reference - .02))
        state = self.generator.compute_kinematics(JointState.from_position(q, joint_names=self.names))
        from isaaclab.utils.math import matrix_from_quat
        positions, rotations = model.forward(q.double())
        if (state.ee_pose.position.reshape(-1, 3)-positions).norm(dim=-1).max() > 1e-4 or not torch.allclose(
                matrix_from_quat(state.ee_pose.quaternion.reshape(-1, 4)).double(), rotations, atol=1e-4):
            raise RuntimeError("cuRobo calibrated wrist frame differs from PhysX")
        spheres = state.robot_spheres.reshape(3, -1, 4)
        active = spheres[0, :, 3] > 0
        if not torch.allclose(self.collision_geometry.positions(q.double()),
                              spheres[:, active, :3].double(), atol=1e-4, rtol=0):
            raise RuntimeError("Throw collision-sphere frames differ from cuRobo")

    @stage("motion_plan")
    def plan(self, q, position, rotation, *, vertical_only=False):
        from curobo.types.math import Pose
        from curobo.types.state import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
        if getattr(self, "precheck_start", False):
            try:
                self.validate(q[None])
            except MotionFailure as exc:
                raise MotionFailure(f"cuRobo start state rejected before solving: {exc}") from exc
        xyzw = Rotation.from_matrix(np.asarray(rotation)).as_quat()
        quat = np.concatenate((xyzw[3:], xyzw[:3]))
        goal = Pose(position=self.tensor.to_device(np.asarray(position))[None],
                    quaternion=self.tensor.to_device(quat)[None])
        # cuRobo retains the first query's start/retract tensors and overwrites
        # them on later queries. Never lend it a caller-owned state or a view of
        # an already planned path (e.g. pregrasp[-1]).
        start = JointState.from_position(
            q.to(device=self.tensor.device, dtype=torch.float32).clone()[None], joint_names=self.names)
        options = {}
        if vertical_only:
            from curobo.rollout.cost.pose_cost import PoseCostMetric
            options["pose_cost_metric"] = PoseCostMetric(
                hold_partial_pose=True,
                hold_vec_weight=self.tensor.to_device([1., 1., 1., 1., 1., 0.]),
                project_to_goal_frame=False)
        with measure("curobo_solver"):
            result = self.generator.plan_single(start, goal, MotionGenPlanConfig(max_attempts=4, **options))
        if not bool(result.success.item()):
            raise MotionFailure(f"cuRobo could not plan motion: {result.status}")
        trajectory = result.get_interpolated_plan().get_ordered_joint_state(self.names)
        self.validate(trajectory.position)
        return trajectory.position.detach().to(q.device).clone()

    def attach_payload(self, center_in_wrist, radius):
        sphere = self.tensor.to_device([*center_in_wrist, radius]).reshape(1, 4)
        self.generator.kinematics.kinematics_config.attach_object(sphere_tensor=sphere, link_name="payload")
        self.collision_geometry = self.robot_collision_geometry.with_payload(center_in_wrist, radius)

    def plan_joints(self, q, goal):
        """Reach an optimizer-selected preparation posture with the loaded robot."""
        from curobo.types.state import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
        start = JointState.from_position(q.to(device=self.tensor.device, dtype=torch.float32).clone()[None], joint_names=self.names)
        if getattr(self, "precheck_start", False):
            self.validate(q[None])
        target = JointState.from_position(goal.to(device=self.tensor.device, dtype=torch.float32).clone()[None], joint_names=self.names)
        with measure("curobo_solver"):
            result = self.generator.plan_single_js(start, target, MotionGenPlanConfig(max_attempts=4))
        if not bool(result.success.item()):
            raise MotionFailure(f"cuRobo could not plan preparation: {result.status}")
        trajectory = result.get_interpolated_plan().get_ordered_joint_state(self.names)
        self.validate(trajectory.position)
        return trajectory.position.detach().to(q.device).clone()

    def detach_payload(self):
        self.generator.kinematics.kinematics_config.detach_object(link_name="payload")
        self.collision_geometry = self.robot_collision_geometry

    @stage("curobo_validation")
    def validate(self, positions):
        from curobo.types.state import JointState
        state = JointState.from_position(positions.to(device=self.tensor.device, dtype=torch.float32), joint_names=self.names)
        feasible = self.generator.check_constraints(state).feasible.reshape(-1)
        if not bool(feasible.all()):
            first = int(torch.nonzero(~feasible, as_tuple=False)[0, 0])
            sample = JointState.from_position(state.position[first:first+1], joint_names=self.names)
            spheres = self.generator.compute_kinematics(sample).robot_spheres[:, None]
            rollout = self.generator.ik_solver.rollout_fn
            violations = []
            if bool((rollout.primitive_collision_constraint.forward(spheres) > 0).any()):
                violations.append("world collision")
            if bool((rollout.robot_self_collision_constraint.forward(spheres) > 0).any()):
                violations.append("self collision")
            reason = ", ".join(violations) or "joint-position limits"
            detail = ""
            if "self collision" in violations:
                # Name the pair and its margin so a conservative-cover rejection is
                # distinguishable from a real overlap.
                worst = self.collision_geometry.worst_self_pair(
                    positions[first].to(self.collision_geometry.model.reference_joint_positions))
                if worst is not None:
                    detail = f"; closest pair {worst[0]}/{worst[1]} at {worst[2]*1000:.1f} mm"
            raise MotionFailure(
                f"Trajectory violates cuRobo {reason} at sample {first}/{len(positions)}{detail}")


class IKMotion:
    """Planner-free motion: inverse kinematics plus a joint-space quintic.

    This is how the reference oracle moves - it has no motion planner, no
    collision geometry and no post-solve validation, so neither a cuRobo
    TRAJOPT_FAIL nor a conservative sphere-cover rejection can occur. Nothing
    here avoids obstacles: the task's own forbidden-contact and out-of-bounds
    checks decide whether a motion was acceptable, after the fact. It mirrors
    the MotionPlanner interface so the collector does not branch.
    """

    def __init__(self, model, robot, context, directory, dt, *, max_joint_speed=0.8,
                 min_seconds=0.8, max_seconds=3.0):
        from extdex_data_collection.autonomous.planning.throw_optimizer import solve_inverse_kinematics
        self._solve_ik = solve_inverse_kinematics
        self.model = model
        self.names = context.arm_joint_names
        self.joint_limits = robot.data.joint_pos_limits[0, list(model.arm_joint_ids)]
        self.dt = dt
        self.max_joint_speed = max_joint_speed
        self.min_seconds = min_seconds
        self.max_seconds = max_seconds
        # MotionPlanner.plan targets the wrist pose itself, so IK resolves the wrist
        # origin rather than an offset tool point.
        self.point_in_wrist = model.reference_joint_positions.new_zeros(3)
        # The collector reads this to decide whether to build collision constraint
        # rows; a planner-free path deliberately has none.
        self.collision_geometry = None

    def _segment(self, start, goal):
        """Rest-to-rest quintic whose duration keeps the fastest joint under budget."""
        from extdex_data_collection.autonomous.planning.throw_optimizer import quintic_segment
        start = start.to(self.model.reference_joint_positions)
        goal = goal.to(start)
        travel = float((goal - start).abs().max())
        seconds = min(self.max_seconds, max(self.min_seconds, travel / self.max_joint_speed))
        steps = max(1, round(seconds / self.dt))
        phase = torch.linspace(0, 1, steps + 1, device=start.device, dtype=start.dtype)
        positions, _, _ = quintic_segment(start, torch.zeros_like(start), goal,
                                          torch.zeros_like(goal), start.new_tensor(seconds), phase)
        return positions[1:].detach()

    def plan(self, q, position, rotation, *, vertical_only=False):
        if vertical_only:
            start, _ = self.model.forward(q.to(self.model.reference_joint_positions))
            target = start.new_tensor(np.asarray(position))
            count = max(1, int(torch.ceil((target-start).norm()/.01)))
            segments = []
            for fraction in torch.linspace(0, 1, count+1, device=start.device)[1:]:
                segment = self.plan(q, (start+fraction*(target-start)).cpu().numpy(), rotation)
                segments.append(segment)
                q = segment[-1]
            return torch.cat(segments)
        goal = self._solve_ik(self.model, self.joint_limits,
                              self.model.reference_joint_positions.new_tensor(np.asarray(position)),
                              self.point_in_wrist,
                              q.to(self.model.reference_joint_positions),
                              self.model.reference_joint_positions.new_tensor(np.asarray(rotation)))
        return self._segment(q, goal)

    def plan_joints(self, q, goal):
        return self._segment(q, goal)

    def validate(self, positions):
        """No-op: the reference executes its throw without a collision check."""

    def attach_payload(self, center_in_wrist, radius):
        """No-op: there is no planner-side collision model to attach to."""

    def detach_payload(self):
        """No-op counterpart to attach_payload."""


class CollisionCheckedIKMotion(IKMotion):
    """Batched IK's open-gripper paths with calibrated world/self collision checks.

    No cuRobo solver or source-pose mutation is used. The live arm/finger geometry
    is exported for this environment, so compound payloads need no rigid spawn gate.
    """
    def __init__(self, model, robot, context, directory, dt, *, env_id=0):
        super().__init__(model, robot, context, directory, dt)
        config = export_robot(model, robot, self.names, directory, env_id=env_id)
        self.collision_geometry = replace(CollisionGeometry.from_config(model, config,
            context.collision_world()), pair_chunk=16384)
        self.joint_limits = robot.data.joint_pos_limits[env_id, list(model.arm_joint_ids)]

    @torch.no_grad()
    def validate(self, positions):
        q = positions.to(self.model.reference_joint_positions)
        limits = self.joint_limits.to(q)
        if not torch.isfinite(q).all() or (q < limits[:, 0]).any() or (q > limits[:, 1]).any():
            raise MotionFailure('IK pickup path violates joint limits or is nonfinite')
        for samples in (q[::16], q):
            for chunk in samples.split(64):
                clearance = self.collision_geometry.clearance(chunk)
                bad = ~torch.isfinite(clearance) | (clearance < 0)
                if bad.any():
                    row, kind = map(int, torch.nonzero(bad)[0])
                    margin = float(clearance[row, kind])
                    label = 'world' if kind == 0 else 'self'
                    raise MotionFailure(
                        f'IK pickup path has {label} collision: clearance {margin*1000:.1f} mm')

    def _segment(self, start, goal):
        path = super()._segment(start, goal)
        self.validate(torch.cat((start.to(path)[None],path)))
        return path


class MotionFailure(RuntimeError):
    """Expected infeasible trajectory, recorded as an attempt failure."""


class InvalidPickup(MotionFailure):
    """The loaded starting pose is infeasible; retry with a different pickup."""


class HybridMotion(IKMotion):
    """Collision-checked direct IK motion with lazy cuRobo obstacle avoidance.

    Geometry is calibrated to the current fingers, as in MotionPlanner. Every
    physics sample is checked against the same sphere cover, including payload
    geometry after attachment. A failed cuRobo instance is discarded because its
    retained solver state can affect subsequent queries.
    """

    @stage("hybrid_setup")
    def __init__(self, model, robot, context, directory, dt):
        super().__init__(model, robot, context, directory, dt)
        self.robot, self.context, self.directory = robot, context, directory
        self.robot_config = export_robot(model, robot, self.names, directory)
        self.robot_collision_geometry = CollisionGeometry.from_config(
            model, self.robot_config, context.collision_world())
        self.collision_geometry = self.robot_collision_geometry
        self.velocity_limits = robot.data.joint_vel_limits[0, list(model.arm_joint_ids)].to(
            model.reference_joint_positions).clamp(max=self.max_joint_speed)
        self.allow_fallback = True
        self._fallback = None
        self._payload = None

    def _smooth_path(self, knots):
        # A single C2 spline follows the lift waypoints. A quintic time law makes
        # both ends stationary without stopping at every Cartesian waypoint.
        values = torch.stack(knots).detach().cpu().numpy()
        spline = CubicSpline(np.linspace(0, 1, len(values)), values, bc_type="natural")

        def evaluate(phase):
            u = 10*phase**3 - 15*phase**4 + 6*phase**5
            du = (30*phase**2 - 60*phase**3 + 30*phase**4)[:, None]
            ddu = (60*phase - 180*phase**2 + 120*phase**3)[:, None]
            dddu = (60 - 360*phase + 360*phase**2)[:, None]
            first, second, third = spline(u, 1), spline(u, 2), spline(u, 3)
            return (spline(u), first*du, second*du**2 + first*ddu,
                    third*du**3 + 3*second*du*ddu + first*dddu)

        _, velocity, acceleration, jerk = evaluate(np.linspace(0, 1, 2001))
        limits = self.velocity_limits.cpu().numpy()
        seconds = max(self.min_seconds, 1.01 * max(
            float(np.max(np.abs(velocity)/limits)),
            float(np.sqrt(np.max(np.abs(acceleration))/12.0)),
            float(np.cbrt(np.max(np.abs(jerk))/500.0))))
        steps = int(np.ceil(seconds/self.dt))
        seconds = steps*self.dt
        positions, velocity, acceleration, jerk = evaluate(np.linspace(0, 1, steps+1))
        if (np.any(np.abs(velocity)/seconds > limits + 1e-6)
                or np.any(np.abs(acceleration)/seconds**2 > 12.0 + 1e-6)
                or np.any(np.abs(jerk)/seconds**3 > 500.0 + 1e-6)):
            raise MotionFailure("Direct IK path exceeds motion limits")
        path = self.model.reference_joint_positions.new_tensor(positions)
        self.validate(path)
        return path[1:]

    @stage("hybrid_validation")
    @torch.no_grad()
    def validate(self, positions):
        q = positions.to(self.model.reference_joint_positions)
        if (not bool(torch.isfinite(q).all()) or bool((q < self.joint_limits[:, 0]).any())
                or bool((q > self.joint_limits[:, 1]).any())):
            raise MotionFailure("Trajectory contains non-finite values or violates joint limits")
        # Larger pair batches suit value-only validation; the throw optimizer
        # retains smaller chunks for its much larger derivative tensors.
        geometry = replace(self.collision_geometry, pair_chunk=16384)
        for begin in range(0, len(q), 64):
            clearance = geometry.clearance(q[begin:begin+64])
            invalid = ~torch.isfinite(clearance) | (clearance < 0)
            if bool(invalid.any()):
                sample, kind = torch.nonzero(invalid, as_tuple=False)[0].tolist()
                reason = "world collision" if kind == 0 else "self collision"
                raise MotionFailure(f"Direct path violates {reason} at sample {begin+sample}/{len(q)}")

    def _curobo(self):
        if self._fallback is None:
            self._fallback = MotionPlanner(self.model, self.robot, self.context, self.directory,
                                           self.dt, robot_config=self.robot_config)
            if self._payload is not None:
                self._fallback.attach_payload(*self._payload)
        return self._fallback

    @stage("hybrid_plan")
    def plan(self, q, position, rotation, *, vertical_only=False):
        from extdex_data_collection.autonomous.planning.throw_optimizer import PlanningFailure
        try:
            with measure("direct_ik"):
                q = q.to(self.model.reference_joint_positions)
                target = q.new_tensor(np.asarray(position))
                orientation = q.new_tensor(np.asarray(rotation))
                start, _ = self.model.forward(q)
                count = max(1, int(torch.ceil((target-start).norm()/.01))) if vertical_only else 1
                knots = [q]
                for fraction in np.linspace(0, 1, count+1)[1:]:
                    knots.append(self._solve_ik(self.model, self.joint_limits,
                        start + fraction*(target-start), self.point_in_wrist, knots[-1], orientation))
                path = self._smooth_path(knots)
                if vertical_only:
                    positions, rotations = self.model.forward(path)
                    direction = target-start
                    fraction = ((positions-start)*direction).sum(-1) / direction.square().sum().clamp_min(1e-12)
                    deviation = (positions-start-fraction[:, None]*direction).norm(dim=-1)
                    cosine = ((rotations.transpose(-1, -2) @ orientation).diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2
                    if bool((deviation > .003).any()) or bool((torch.acos(cosine.clamp(-1, 1)) > .03).any()):
                        raise MotionFailure("Direct lift leaves the Cartesian clearance corridor")
                return path
        except (MotionFailure, PlanningFailure) as exc:
            if not self.allow_fallback:
                raise
            print(f"Direct IK rejected; using cuRobo: {exc}", flush=True)
        with measure("curobo_fallback"):
            try:
                return self._curobo().plan(q, position, rotation, vertical_only=vertical_only)
            except MotionFailure:
                self._fallback = None
                raise

    def plan_joints(self, q, goal):
        try:
            return self._smooth_path([q.to(self.model.reference_joint_positions),
                                      goal.to(self.model.reference_joint_positions)])
        except MotionFailure:
            if not self.allow_fallback:
                raise
        with measure("curobo_fallback"):
            try:
                return self._curobo().plan_joints(q, goal)
            except MotionFailure:
                self._fallback = None
                raise

    def attach_payload(self, center_in_wrist, radius):
        self._payload = (center_in_wrist, radius)
        self.collision_geometry = self.robot_collision_geometry.with_payload(center_in_wrist, radius)
        if self._fallback is not None:
            self._fallback.attach_payload(center_in_wrist, radius)

    def detach_payload(self):
        self._payload = None
        self.collision_geometry = self.robot_collision_geometry
        if self._fallback is not None:
            self._fallback.detach_payload()


def validate_pickup_start(planner, position):
    """Check the measured loaded pose separately from the proposed throw path."""
    try:
        planner.validate(position[None])
    except MotionFailure as exc:
        raise InvalidPickup(f"Loaded pickup pose is invalid; reselect grasp: {exc}") from exc


def validate_lift_geometry(model, positions, object_in_wrist, rotation_in_wrist, spec, world,
                           *, pickup_supports=(), support_vertices=()):
    """Verify the held object during lift-off, allowing its initial table support contact.

    A bounding sphere around a cuboid intersects the table even at a valid resting
    pose. Use rotated primitive extents for this contact transition, then enable
    the conservative attached sphere after lift-off.
    """
    q = positions.to(model.reference_joint_positions)
    wrist_pos, wrist_rotation = model.forward(q)
    centers = wrist_pos + (wrist_rotation @ object_in_wrist.to(q)).squeeze(-1)
    rotations = wrist_rotation @ rotation_in_wrist.to(q)
    for name, obstacle in world["cuboid"].items():
        center = q.new_tensor(obstacle["pose"][:3])
        half = q.new_tensor(obstacle["dims"])/2
        box_rotation = q.new_tensor(Rotation.from_quat(
            np.asarray(obstacle["pose"])[[4, 5, 6, 3]]).as_matrix())
        local_centers = (centers-center) @ box_rotation
        extents = spec.half_extents(box_rotation.T @ rotations)
        if name in ("table", "work_surface"):
            if len(support_vertices):
                # Empty bounding-box corners can project below the actual head
                # when it leans in the cradle. A convex hull gives the exact
                # mesh support height against a plane, even for a compound mesh.
                vertices = q.new_tensor(support_vertices)
                heights = (box_rotation.T @ rotations)[:, 2, :] @ vertices.T
                bottom = local_centers[:, 2] + heights.amin(-1)
            else:
                bottom = local_centers[:, 2]-extents[:, 2]
            if (bottom < half[2]-0.001).any():
                raise MotionFailure("Held object penetrates its support during planned lift")
        else:
            low, high = local_centers-extents, local_centers+extents
            penetration = torch.minimum(high, half)-torch.maximum(low, -half)
            overlap = (penetration > 0).all(-1)
            if name in pickup_supports and overlap[0]:
                # The conservative object envelope can touch a pickup cradle
                # while its actual head sits inside the opening. Permit exiting
                # that initial contact, but never deeper entry, lowering, or a
                # second collision after clearing the fixture.
                deeper = (penetration > penetration[0] + .001).any(-1)
                lowered = centers[:, 2] < centers[0, 2] - .001
                cleared = (~overlap).to(torch.int64).cumsum(0) > 0
                if (overlap & (deeper | lowered | cleared)).any():
                    raise MotionFailure(f"Held object penetrates pickup support {name} during planned lift")
                continue
            if overlap.any():
                raise MotionFailure(f"Held object intersects {name} during planned lift")
