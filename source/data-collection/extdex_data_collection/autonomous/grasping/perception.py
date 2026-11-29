"""RGB-D projection and grasp detection in explicit camera/robot frames."""
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Grasp:
    position: np.ndarray
    rotation: np.ndarray
    width: float
    depth: float
    score: float


def manual_grasp_pose(config):
    """Represent a user-defined object-local tip pose in the common Grasp convention."""
    approach, closing = np.asarray(config.approach), np.asarray(config.closing)
    rotation = np.column_stack((approach, closing, np.cross(approach, closing)))
    # Manual position already specifies the insertion tip; do not add insertion depth.
    return Grasp(np.asarray(config.position, dtype=float), rotation, config.width, 0.0, 1.0)


def centered_cylinder_grasps(position, rotation):
    """Top-down pinches across the horizontal tennis can, independent of its roll.

    The three pad-center targets avoid the end caps of the pinned 159 mm can.
    The calibrated wrist-to-pad offset is supplied by configure_environment.
    """
    approach = np.array([0., 0., -1.])
    axis = np.asarray(rotation)[:, 2]
    closing = np.cross(approach, axis)
    if np.linalg.norm(closing) < .1:
        return []  # This policy does not handle upright cans.
    closing /= np.linalg.norm(closing)
    frame = np.column_stack((approach, closing, np.cross(approach, closing)))
    return [Grasp(np.asarray(position) + axis*z, frame.copy(), .08, 0., 1.)
            for z in (0., -.025, .025)]


def depth_cloud(depth, intrinsics):
    """Project image-plane depth in metres into ROS optical (+Z forward) coordinates."""
    depth = np.asarray(depth).squeeze(-1) if np.asarray(depth).ndim == 3 else np.asarray(depth)
    k = np.asarray(intrinsics)
    if depth.ndim != 2 or k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Expected HxW depth and finite calibrated 3x3 intrinsics")
    v, u = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0) & (depth < 6)
    z = depth[valid]
    points = np.stack(((u[valid]-k[0, 2])*z/k[0, 0], (v[valid]-k[1, 2])*z/k[1, 1], z), -1)
    return points.astype(np.float32)


def transform_points(points, rotation, translation):
    return np.asarray(points) @ np.asarray(rotation).T + np.asarray(translation)


def object_mask(points_world, object_position, object_rotation, size, shape, tolerance=0.004,
                *, local_z_min=None):
    """Use task geometry to identify target pixels; keep full scene points for collision filtering."""
    local = (points_world - object_position) @ object_rotation
    if shape == "sphere":
        mask = np.linalg.norm(local, axis=-1) <= size[0]/2 + tolerance
    elif shape == "cylinder":
        mask = ((np.linalg.norm(local[:, :2], axis=-1) <= size[0]/2 + tolerance)
                & (np.abs(local[:, 2]) <= size[2]/2 + tolerance))
    else:
        mask = (np.abs(local) <= np.asarray(size)/2 + tolerance).all(-1)
    if local_z_min is not None:
        mask &= local[:, 2] >= local_z_min
    return mask


def grasp_wrist_pose(grasp, camera_rotation, camera_position, grasp_to_wrist, tcp_offset):
    """Convert the common insertion-tip frame to the robot wrist-link target."""
    approach = grasp.rotation[:, 0]
    tip = grasp.position + grasp.depth * approach
    rotation = camera_rotation @ grasp.rotation @ np.asarray(grasp_to_wrist)
    position = camera_rotation @ tip + camera_position - rotation @ np.asarray(tcp_offset)
    return position, rotation


def create_grasp_detector(config, device="cuda:0"):
    if config.grasp_source in ("manual", "cylinder"):
        return None
    if config.grasp_source == "anygrasp":
        return AnyGraspDetector(config.checkpoint)
    if config.grasp_source == "graspgenx":
        from extdex_data_collection.autonomous.grasping.graspgenx import GraspGenXDetector
        return GraspGenXDetector(config.graspgenx, device=device, seed=config.seed,
                                 validate_model=config.grasp_bank_mode != 'reuse')
    raise ValueError(f"Unknown grasp source: {config.grasp_source}")


def record_grasp_detection(recorder, config, detector):
    """Keep backend provenance and model candidates for diagnosis/review."""
    import torch
    recorder.episode.add("autonomous/grasp_source_id", torch.tensor(
        {"anygrasp": 0, "manual": 1, "graspgenx": 2, "cylinder": 3}[config.grasp_source]))
    if config.grasp_source == "graspgenx" and detector.last_prediction is not None:
        for name, value in detector.last_prediction.items():
            recorder.episode.add(f"autonomous/graspgenx/{name}", torch.from_numpy(value.copy()))


def observe_grasps(env, ctx, robot, config, detector, env_id=0):
    """Return grasps and their source-frame transform into the robot root frame."""
    from isaaclab.utils.math import matrix_from_quat
    i = env_id
    root_rotation = matrix_from_quat(robot.data.root_quat_w[i]).cpu().numpy()
    root_position = robot.data.root_pos_w[i].cpu().numpy()
    obj = ctx.object.data
    if config.grasp_source == "cylinder":
        rotation = matrix_from_quat(obj.root_quat_w[i]).cpu().numpy()
        position = obj.root_pos_w[i].cpu().numpy()
        return (centered_cylinder_grasps(position, rotation), root_rotation.T,
                -root_rotation.T @ root_position)
    if config.grasp_source == "manual":
        rotation = matrix_from_quat(obj.root_quat_w[i]).cpu().numpy()
        position = obj.root_pos_w[i].cpu().numpy()
        return ([manual_grasp_pose(config.manual_grasp)], root_rotation.T @ rotation,
                root_rotation.T @ (position-root_position))
    if config.grasp_observation == 'geometry':
        from .object_bank import cached_grasps, geometry_grasp_cloud
        rotation = matrix_from_quat(obj.root_quat_w[i]).cpu().numpy()
        position = obj.root_pos_w[i].cpu().numpy()
        points, mask = geometry_grasp_cloud(detector.object_bank['surface_points'],
            ctx.collision_world(), root_position, rotation, position)
        other_bodies = detector.object_bank.get('other_bodies', ())
        if other_bodies:
            states = ctx.states()[i]
            obstacles = [transform_points(local, matrix_from_quat(states[j, 3:7]).cpu().numpy(),
                                          states[j, :3].cpu().numpy()) for j, local in other_bodies]
            obstacles = np.concatenate(obstacles).astype(np.float32)
            points = np.concatenate((points, obstacles))
            mask = np.concatenate((mask, np.zeros(len(obstacles), dtype=bool)))
        grasps = cached_grasps(detector, points, mask, rotation, position)
        return grasps, root_rotation.T, -root_rotation.T @ root_position
    camera = env.scene[ctx.camera_name].data
    points = depth_cloud(camera.output["distance_to_image_plane"][i].cpu().numpy(),
                         camera.intrinsic_matrices[i].cpu().numpy())
    rotation = matrix_from_quat(camera.quat_w_ros[i]).cpu().numpy()
    position = camera.pos_w[i].cpu().numpy()
    world_points = transform_points(points, rotation, position)
    mask = object_mask(world_points, obj.root_pos_w[i].cpu().numpy(),
                       matrix_from_quat(obj.root_quat_w[i]).cpu().numpy(), ctx.spec.size, ctx.spec.shape,
                       local_z_min=getattr(env.cfg, "grasp_local_z_min", None))
    if config.grasp_source == "graspgenx":
        # GraspMoE's top-down candidates need a Z-up frame; camera +Z is optical.
        if getattr(config, 'grasp_bank_mode', 'off') != 'off':
            from .object_bank import cached_grasps
            grasps = cached_grasps(detector, world_points, mask,
                matrix_from_quat(obj.root_quat_w[i]).cpu().numpy(), obj.root_pos_w[i].cpu().numpy())
            return grasps, root_rotation.T, -root_rotation.T @ root_position
        return detector.predict(world_points, mask), root_rotation.T, -root_rotation.T @ root_position
    return detector.predict(points, mask), root_rotation.T @ rotation, root_rotation.T @ (position-root_position)


class AnyGraspDetector:
    """Adapter for the documented July 2026 create_detector SDK API."""
    def __init__(self, checkpoint, max_width=0.085, gripper_height=0.03):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"AnyGrasp checkpoint does not exist: {checkpoint}")
        try:
            from gsnet import create_detector
        except ImportError as exc:
            raise RuntimeError("Install the licensed AnyGrasp SDK exposing gsnet.create_detector; see the repository README") from exc
        self.max_width = max_width
        self.detector = create_detector(Namespace(checkpoint_path=str(checkpoint),
            max_gripper_width=max_width, gripper_height=gripper_height))
        if self.detector is None:
            raise RuntimeError("AnyGrasp initialization failed; inspect the SDK license result above. "
                               "The license must match this machine and be in license/ beside gsnet.so")

    def predict(self, points, target_mask, limit=20):
        points = np.asarray(points, dtype=np.float32)
        mask = np.asarray(target_mask, dtype=bool)
        if points.ndim != 2 or points.shape[1] != 3 or mask.shape != (len(points),):
            raise ValueError("Point cloud and target mask have incompatible shapes")
        # The SDK treats an all-false mask as no steering. Never accidentally grasp the table.
        if mask.sum() < 20:
            return []
        group = self.detector.get_grasp(points, {"region_steering": mask, "collision_detection": True})
        if group is None or len(group) == 0:
            return []
        group = group.nms().sort_by_score()
        return [Grasp(np.asarray(g.translation), np.asarray(g.rotation_matrix), float(g.width),
                      float(g.depth), float(g.score)) for g in group[:limit]
                if 0 < g.width <= self.max_width and np.isfinite(g.translation).all()
                and np.isfinite(g.rotation_matrix).all()]
