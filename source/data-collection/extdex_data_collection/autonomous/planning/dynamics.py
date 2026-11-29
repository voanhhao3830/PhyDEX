# Adapted from IsaacLab-Extrinsic-Dexterity. See ../REFERENCE_LICENSE.txt and the repository README for provenance.
"""Differentiable rigid-arm dynamics calibrated from the active ThrowObject articulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.assets import Articulation


def _matvec(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def _skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*vector.shape[:-1], 3, 3)


@dataclass(frozen=True)
class ChainState:
    """Root-frame transforms after each joint and the current revolute axes/anchors."""

    rotations: torch.Tensor
    translations: torch.Tensor
    axes: torch.Tensor
    origins: torch.Tensor


@dataclass(frozen=True)
class SerialArmModel:
    """Six-revolute-joint model with gripper links fixed at their calibration configuration.

    All tensors use CUDA float64, SI units, and the robot root-link frame. Joint inputs
    have shape (..., 6); point inputs have shape (3,) or (..., 3). The calibration is
    independent of later articulation state updates. Recalibrate after changing robot
    mass properties or the held gripper configuration. Contact,
    joint friction, and drive dynamics are outside this rigid grasp model; PhysX must
    validate the resulting commanded trajectories.
    """

    reference_joint_positions: torch.Tensor
    joint_axes: torch.Tensor
    joint_origins: torch.Tensor
    wrist_position: torch.Tensor
    wrist_rotation: torch.Tensor
    body_positions: torch.Tensor
    body_centers: torch.Tensor
    body_rotations: torch.Tensor
    body_inertias: torch.Tensor
    body_masses: torch.Tensor
    body_depths: torch.Tensor
    body_gravity: torch.Tensor
    gravity: torch.Tensor
    armature: torch.Tensor
    arm_joint_ids: tuple[int, ...]
    wrist_body_id: int
    payload_inertia_wrist: torch.Tensor | None = None

    @classmethod
    def from_articulation(
        cls, robot: Articulation, env_id: int = 0, *, arm_joint_names: list[str], wrist_body_name: str,
        planning_device: str | None = None,
    ) -> SerialArmModel:
        """Read live poses/inertias and USD joint anchors without moving the robot.

        The articulation must have current state/Jacobian buffers. A separate CUDA
        planning_device supports CPU state buffers required by particle readback.
        USD localPos1 is in the joint's child actor frame;
        PhysX angular Jacobian columns identify each signed revolute axis. Link COM
        inertias from get_inertias are expressed in the actor frame, as documented
        by Isaac Lab ArticulationData.default_inertia.
        """
        # The numerical model remains importable for CUDA tests without starting Kit.
        from pxr import UsdPhysics

        import isaaclab.sim as sim_utils
        from isaaclab.utils.math import matrix_from_quat

        target_device = torch.device(planning_device or robot.device)
        if not robot.is_fixed_base or target_device.type != "cuda":
            raise ValueError("ThrowObject planning requires a fixed-base articulation and CUDA planning device")
        arm_ids, names = robot.find_joints(arm_joint_names, preserve_order=True)
        if len(arm_ids) != 6 or names != arm_joint_names:
            raise ValueError(f"Expected six ordered arm joints {arm_joint_names}, found {names}")
        wrist_ids, _ = robot.find_bodies(wrist_body_name)
        if len(wrist_ids) != 1:
            raise ValueError(f"Expected one {wrist_body_name} body, found {wrist_ids}")
        wrist_id = wrist_ids[0]
        q_reference = robot.data.joint_pos[env_id, arm_ids].detach().to(dtype=torch.float64).clone()
        root_rotation = matrix_from_quat(robot.data.root_link_quat_w[env_id].to(dtype=torch.float64))
        root_position = robot.data.root_link_pos_w[env_id].to(dtype=torch.float64)
        body_position_w = robot.data.body_link_pos_w[env_id].to(dtype=torch.float64)
        body_rotation_w = matrix_from_quat(robot.data.body_link_quat_w[env_id].to(dtype=torch.float64))
        body_positions = _matvec(root_rotation.T, body_position_w - root_position)
        body_rotations = root_rotation.T @ body_rotation_w
        centers = _matvec(root_rotation.T, robot.data.body_com_pos_w[env_id].to(dtype=torch.float64) - root_position)

        jacobians = robot.root_physx_view.get_jacobians()[env_id][..., arm_ids].to(dtype=torch.float64)
        # Fixed-base PhysX Jacobians omit the root body, which has no arm ancestors.
        angular = torch.cat((torch.zeros_like(jacobians[:1, 3:, :]), jacobians[:, 3:, :]), dim=0)
        angular = root_rotation.T @ angular
        axes = angular[wrist_id].T
        if not torch.allclose(axes.norm(dim=-1), torch.ones_like(q_reference), atol=1e-5, rtol=0.0):
            raise ValueError("Wrist Jacobian does not describe six unit revolute axes; refresh articulation buffers")
        axes = axes / axes.norm(dim=-1, keepdim=True)
        ancestors = angular.norm(dim=-2) > 0.5
        depths = ancestors.sum(dim=-1)
        expected_ancestors = torch.arange(6, device=robot.device) < depths[:, None]
        if not torch.equal(ancestors, expected_ancestors):
            raise ValueError("Robot arm bodies do not form the expected ordered serial chain")

        stage = sim_utils.get_current_stage()
        joint_paths = robot.root_physx_view.dof_paths[env_id]
        body_paths = robot.root_physx_view.link_paths[env_id]
        origins = []
        for joint_id in arm_ids:
            joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(joint_paths[joint_id]))
            if not joint:
                raise ValueError(f"Expected a revolute joint at {joint_paths[joint_id]}")
            child_paths = joint.GetBody1Rel().GetTargets()
            if len(child_paths) != 1 or str(child_paths[0]) not in body_paths:
                raise ValueError(f"Cannot identify the articulation child body for {joint.GetPath()}")
            child_id = body_paths.index(str(child_paths[0]))
            local_position = q_reference.new_tensor(tuple(joint.GetLocalPos1Attr().Get()))
            origins.append(body_positions[child_id] + _matvec(body_rotations[child_id], local_position))

        gravity_world = q_reference.new_tensor(sim_utils.SimulationContext.instance().cfg.gravity)
        gravity = _matvec(root_rotation.T, gravity_world)
        gravity_enabled = ~robot.root_physx_view.get_disable_gravities()[env_id].to(
            device=robot.device, dtype=torch.bool
        )
        model = cls(
            reference_joint_positions=q_reference,
            joint_axes=axes.detach().clone(),
            joint_origins=torch.stack(origins).detach(),
            wrist_position=body_positions[wrist_id].detach().clone(),
            wrist_rotation=body_rotations[wrist_id].detach().clone(),
            body_positions=body_positions.detach().clone(),
            body_centers=centers.detach().clone(),
            body_rotations=body_rotations.detach().clone(),
            body_inertias=robot.root_physx_view.get_inertias()[env_id].to(q_reference).reshape(-1, 3, 3).clone(),
            body_masses=robot.root_physx_view.get_masses()[env_id].to(q_reference).clone(),
            body_depths=depths,
            body_gravity=gravity_enabled[:, None] * gravity,
            gravity=gravity,
            armature=robot.data.joint_armature[env_id, arm_ids].to(q_reference).clone(),
            arm_joint_ids=tuple(arm_ids),
            wrist_body_id=wrist_id,
        )
        calibration_values = (
            model.reference_joint_positions,
            model.joint_origins,
            model.body_centers,
            model.body_inertias,
            model.body_masses,
        )
        if not all(torch.isfinite(value).all() for value in calibration_values):
            raise ValueError("Non-finite articulation calibration; inspect the live robot before planning")
        if target_device != torch.device(robot.device):
            from dataclasses import fields, replace
            model = replace(model, **{field.name: getattr(model, field.name).to(target_device)
                for field in fields(model) if isinstance(getattr(model, field.name), torch.Tensor)})
        return model

    def _chain(self, q: torch.Tensor) -> ChainState:
        if q.shape[-1] != 6 or q.device != self.joint_axes.device or q.dtype != self.joint_axes.dtype:
            raise ValueError("Joint positions must have shape (..., 6) and the model's CUDA float64 dtype/device")
        identity = torch.eye(3, device=q.device, dtype=q.dtype)
        rotation = identity.expand(*q.shape[:-1], 3, 3)
        translation = torch.zeros((*q.shape[:-1], 3), device=q.device, dtype=q.dtype)
        rotations, translations = [rotation], [translation]
        axes, origins = [], []
        for index in range(6):
            axis = self.joint_axes[index]
            origin = self.joint_origins[index]
            axes.append(_matvec(rotation, axis))
            origins.append(_matvec(rotation, origin) + translation)
            angle = (q[..., index] - self.reference_joint_positions[index])[..., None, None]
            skew_axis = _skew(axis)
            relative_rotation = identity + angle.sin() * skew_axis + (1 - angle.cos()) * (skew_axis @ skew_axis)
            translation = translation + _matvec(rotation, origin - _matvec(relative_rotation, origin))
            rotation = rotation @ relative_rotation
            rotations.append(rotation)
            translations.append(translation)
        return ChainState(
            rotations=torch.stack(rotations, dim=-3),
            translations=torch.stack(translations, dim=-2),
            axes=torch.stack(axes, dim=-2),
            origins=torch.stack(origins, dim=-2),
        )

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return wrist actor position (..., 3) and rotation matrix (..., 3, 3)."""
        chain = self._chain(q)
        rotation = chain.rotations[..., -1, :, :]
        position = _matvec(rotation, self.wrist_position) + chain.translations[..., -1, :]
        return position, rotation @ self.wrist_rotation

    def body_poses(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return actor-origin poses (..., bodies, 3) and (..., bodies, 3, 3) in root coordinates."""
        chain = self._chain(q)
        rotations = chain.rotations[..., self.body_depths, :, :]
        positions = _matvec(rotations, self.body_positions) + chain.translations[..., self.body_depths, :]
        return positions, rotations @ self.body_rotations

    def jacobian(self, q: torch.Tensor, point_in_wrist: torch.Tensor) -> torch.Tensor:
        """Return the root-frame geometric point Jacobian (..., 6, 6), linear rows first."""
        chain = self._chain(q)
        reference_point = self.wrist_position + _matvec(self.wrist_rotation, point_in_wrist)
        point = _matvec(chain.rotations[..., -1, :, :], reference_point) + chain.translations[..., -1, :]
        linear = torch.linalg.cross(chain.axes, point[..., None, :] - chain.origins)
        return torch.cat((linear.transpose(-2, -1), chain.axes.transpose(-2, -1)), dim=-2)

    def point_state(
        self, q: torch.Tensor, qd: torch.Tensor, point_in_wrist: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return held point position and linear velocity, both shaped (..., 3)."""
        chain = self._chain(q)
        reference_point = self.wrist_position + _matvec(self.wrist_rotation, point_in_wrist)
        point = _matvec(chain.rotations[..., -1, :, :], reference_point) + chain.translations[..., -1, :]
        linear = torch.linalg.cross(chain.axes, point[..., None, :] - chain.origins)
        return point, (linear * qd[..., :, None]).sum(dim=-2)

    def point_acceleration(
        self, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor, point_in_wrist: torch.Tensor
    ) -> torch.Tensor:
        """Return the held point's linear acceleration (..., 3) in root coordinates.

        This is the same velocity-product term ``inverse_dynamics`` builds for the
        payload body, evaluated on its own. Every joint is an ancestor of a
        wrist-held point, so no ancestor mask is needed. With ``qdd`` zero the
        result is the centripetal/Coriolis acceleration alone.
        """
        chain = self._chain(q)
        reference_point = self.wrist_position + _matvec(self.wrist_rotation, point_in_wrist)
        point = _matvec(chain.rotations[..., -1, :, :], reference_point) + chain.translations[..., -1, :]
        offsets = point[..., None, :] - chain.origins
        linear = torch.linalg.cross(chain.axes, offsets)
        point_velocity = (linear * qd[..., :, None]).sum(dim=-2)

        joint_motion = chain.axes * qd[..., :, None]
        parent_angular_velocity = joint_motion.cumsum(dim=-2) - joint_motion
        axis_rates = torch.linalg.cross(parent_angular_velocity, chain.axes)

        joint_offsets = chain.origins[..., :, None, :] - chain.origins[..., None, :, :]
        preceding_joints = torch.ones((6, 6), device=q.device, dtype=torch.bool).tril(diagonal=-1)
        origin_jacobians = torch.linalg.cross(chain.axes[..., None, :, :], joint_offsets) * preceding_joints[..., None]
        origin_velocities = (origin_jacobians * qd[..., None, :, None]).sum(dim=-2)

        relative_velocities = point_velocity[..., None, :] - origin_velocities
        linear_rates = torch.linalg.cross(axis_rates, offsets) + torch.linalg.cross(chain.axes, relative_velocities)
        return (linear * qdd[..., :, None] + linear_rates * qd[..., :, None]).sum(dim=-2)

    def payload_wrench(self, q, qd, qdd, point_in_wrist, mass):
        """Required contact force and COM torque, expressed in the wrist frame."""
        chain = self._chain(q)
        rotation = chain.rotations[..., -1, :, :] @ self.wrist_rotation
        motion = chain.axes * qd[..., :, None]
        parent_omega = motion.cumsum(dim=-2) - motion
        axis_rates = torch.linalg.cross(parent_omega, chain.axes)
        omega = _matvec(rotation.transpose(-2, -1), motion.sum(dim=-2))
        alpha = _matvec(rotation.transpose(-2, -1),
                        (chain.axes*qdd[..., :, None] + axis_rates*qd[..., :, None]).sum(dim=-2))
        force = _matvec(rotation.transpose(-2, -1),
                        mass*(self.point_acceleration(q, qd, qdd, point_in_wrist)-self.gravity))
        inertia = self.payload_inertia_wrist
        if inertia is None:
            raise ValueError('Grip constraints require measured payload inertia')
        torque = _matvec(inertia, alpha) + torch.linalg.cross(omega, _matvec(inertia, omega))
        return torch.cat((force, torque), dim=-1)

    def inverse_dynamics(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        qdd: torch.Tensor,
        payload_mass: torch.Tensor,
        point_in_wrist: torch.Tensor,
    ) -> torch.Tensor:
        """Return required joint torques (..., 6), including a held rigid payload.

        Payload mass is in kg and broadcasts to q.shape[:-1]. Robot/gripper gravity
        follows per-body PhysX flags; payload gravity remains enabled. Finger motion
        and release contact forces must be checked by the execution simulator.
        """
        chain = self._chain(q)
        rotations = chain.rotations[..., self.body_depths, :, :]
        centers = _matvec(rotations, self.body_centers) + chain.translations[..., self.body_depths, :]
        body_rotations = rotations @ self.body_rotations
        inertias = body_rotations @ self.body_inertias @ body_rotations.transpose(-2, -1)
        reference_payload = self.wrist_position + _matvec(self.wrist_rotation, point_in_wrist)
        payload_center = _matvec(chain.rotations[..., -1, :, :], reference_payload) + chain.translations[..., -1, :]
        centers = torch.cat((centers, payload_center[..., None, :]), dim=-2)
        depths = torch.cat((self.body_depths, self.body_depths.new_full((1,), 6)))
        ancestors = (torch.arange(6, device=q.device) < depths[:, None])[..., None]

        offsets = centers[..., :, None, :] - chain.origins[..., None, :, :]
        linear = torch.linalg.cross(chain.axes[..., None, :, :], offsets) * ancestors
        angular = chain.axes[..., None, :, :] * ancestors
        velocities = (linear * qd[..., None, :, None]).sum(dim=-2)
        angular_velocities = (angular * qd[..., None, :, None]).sum(dim=-2)

        joint_motion = chain.axes * qd[..., :, None]
        parent_angular_velocity = joint_motion.cumsum(dim=-2) - joint_motion
        axis_rates = torch.linalg.cross(parent_angular_velocity, chain.axes)
        joint_offsets = chain.origins[..., :, None, :] - chain.origins[..., None, :, :]
        preceding_joints = torch.ones((6, 6), device=q.device, dtype=torch.bool).tril(diagonal=-1)
        origin_jacobians = torch.linalg.cross(chain.axes[..., None, :, :], joint_offsets) * preceding_joints[..., None]
        origin_velocities = (origin_jacobians * qd[..., None, :, None]).sum(dim=-2)
        relative_velocities = velocities[..., :, None, :] - origin_velocities[..., None, :, :]
        linear_rates = (
            torch.linalg.cross(axis_rates[..., None, :, :], offsets)
            + torch.linalg.cross(chain.axes[..., None, :, :], relative_velocities)
        ) * ancestors
        accelerations = (linear * qdd[..., None, :, None] + linear_rates * qd[..., None, :, None]).sum(dim=-2)
        angular_accelerations = (
            (chain.axes * qdd[..., :, None] + axis_rates * qd[..., :, None])[..., None, :, :] * ancestors
        ).sum(dim=-2)

        masses = torch.cat(
            (self.body_masses.expand(*q.shape[:-1], -1), payload_mass.expand(q.shape[:-1])[..., None]), dim=-1
        )
        gravity = torch.cat((self.body_gravity, self.gravity[None]), dim=0)
        forces = masses[..., :, None] * (accelerations - gravity)
        body_angular_velocity = angular_velocities[..., :-1, :]
        moments = _matvec(inertias, angular_accelerations[..., :-1, :]) + torch.linalg.cross(
            body_angular_velocity, _matvec(inertias, body_angular_velocity)
        )
        payload_moment = torch.zeros_like(payload_center)
        if self.payload_inertia_wrist is not None:
            _, wrist_rotation = self.forward(q)
            payload_inertia = wrist_rotation @ self.payload_inertia_wrist.to(q) @ wrist_rotation.transpose(-2, -1)
            omega = angular_velocities[..., -1, :]
            payload_moment = _matvec(payload_inertia, angular_accelerations[..., -1, :]) + torch.linalg.cross(
                omega, _matvec(payload_inertia, omega)
            )
        moments = torch.cat((moments, payload_moment[..., None, :]), dim=-2)
        torques = (linear * forces[..., :, None, :] + angular * moments[..., :, None, :]).sum(dim=(-3, -1))
        return torques + self.armature * qdd
