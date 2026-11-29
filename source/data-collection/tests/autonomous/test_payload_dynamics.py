from dataclasses import replace
import torch
from extdex_data_collection.autonomous.planning.dynamics import SerialArmModel


def coaxial_model():
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    return SerialArmModel(reference_joint_positions=torch.zeros(6, dtype=torch.float64),
        joint_axes=t([[0, 0, 1]]*6), joint_origins=t([[0, 0, 0]]*6),
        wrist_position=t([0, 0, 0]), wrist_rotation=torch.eye(3, dtype=torch.float64),
        body_positions=t([[0, 0, 0]]*6), body_centers=t([[0, 0, 0]]*6),
        body_rotations=torch.eye(3, dtype=torch.float64).repeat(6, 1, 1),
        body_inertias=torch.zeros((6, 3, 3), dtype=torch.float64), body_masses=t([0]*6),
        body_depths=torch.arange(1, 7), body_gravity=t([[0, 0, 0]]*6), gravity=t([0, -9.81, 0]),
        armature=t([0]*6), arm_joint_ids=tuple(range(6)), wrist_body_id=5)


def test_payload_rotational_inertia_contributes_joint_torque():
    model = coaxial_model()
    model = replace(model, payload_inertia_wrist=torch.diag(torch.tensor([.02, .03, .04], dtype=torch.float64)))
    q = torch.zeros(6, dtype=torch.float64)
    acceleration = q.clone()
    acceleration[0] = 2.0
    torque = model.inverse_dynamics(q, q, acceleration, q.new_tensor(0), q.new_zeros(3))
    torch.testing.assert_close(torque, torch.full_like(q, .08))


def test_payload_mass_gravity_uses_measured_com_offset():
    model = coaxial_model()
    q = torch.zeros(6, dtype=torch.float64)
    torque = model.inverse_dynamics(q, q, q, q.new_tensor(.5), q.new_tensor([.2, 0, 0]))
    torch.testing.assert_close(torque, torch.full_like(q, .5*.2*9.81))


def test_point_jacobian_matches_finite_difference():
    model = coaxial_model()
    q = torch.full((6,), .1, dtype=torch.float64)
    point = q.new_tensor([.2, .1, .05])
    derivative = torch.func.jacrev(lambda x: model.point_state(x, torch.zeros_like(x), point)[0])(q)
    torch.testing.assert_close(derivative, model.jacobian(q, point)[:3])


def articulated_model():
    """Varied axes and origins, so joint-origin motion contributes to acceleration."""
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    axes = torch.nn.functional.normalize(
        t([[0, 0, 1.], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]]), dim=-1)
    origins = t([[0, 0, .1], [0, 0, .25], [.3, 0, .25], [.5, 0, .25], [.6, 0, .25], [.7, 0, .25]])
    return SerialArmModel(reference_joint_positions=torch.zeros(6, dtype=torch.float64),
        joint_axes=axes, joint_origins=origins, wrist_position=t([.75, 0, .25]),
        wrist_rotation=torch.eye(3, dtype=torch.float64),
        body_positions=torch.zeros((6, 3), dtype=torch.float64),
        body_centers=torch.zeros((6, 3), dtype=torch.float64),
        body_rotations=torch.eye(3, dtype=torch.float64).repeat(6, 1, 1),
        body_inertias=torch.zeros((6, 3, 3), dtype=torch.float64), body_masses=t([0.]*6),
        body_depths=torch.arange(1, 7), body_gravity=torch.zeros((6, 3), dtype=torch.float64),
        gravity=t([0, 0, -9.81]), armature=t([0.]*6), arm_joint_ids=tuple(range(6)), wrist_body_id=5)


def test_point_acceleration_matches_finite_difference():
    model = articulated_model()
    point = torch.tensor([.03, -.02, .05], dtype=torch.float64)
    q = torch.tensor([.3, -.5, .7, -.2, .4, .1], dtype=torch.float64)
    qd = torch.tensor([1.5, -2.0, .8, 1.1, -.6, 2.2], dtype=torch.float64)
    qdd = torch.tensor([2.0, 1.0, -3.0, .5, -1.5, .9], dtype=torch.float64)

    def velocity(dt):
        return model.point_state(q + qd*dt + .5*qdd*dt*dt, qd + qdd*dt, point)[1]

    h = 1e-6
    torch.testing.assert_close(model.point_acceleration(q, qd, qdd, point),
                               (velocity(h) - velocity(-h)) / (2*h), atol=1e-7, rtol=1e-6)


def test_point_acceleration_is_centripetal_when_joint_acceleration_is_zero():
    """A single joint spinning at constant rate pulls the point toward its axis."""
    model = articulated_model()
    point = torch.zeros(3, dtype=torch.float64)
    q = torch.zeros(6, dtype=torch.float64)
    qd = torch.zeros(6, dtype=torch.float64)
    qd[0] = 3.0  # base yaw about +z through the origin
    acceleration = model.point_acceleration(q, qd, torch.zeros_like(q), point)
    position, _ = model.point_state(q, qd, point)
    radius = position.clone()
    radius[2] = 0
    torch.testing.assert_close(acceleration, -qd[0].square() * radius)


def test_point_acceleration_broadcasts_over_a_trajectory():
    model = articulated_model()
    point = torch.tensor([.03, -.02, .05], dtype=torch.float64)
    q = torch.rand((7, 6), dtype=torch.float64)
    qd = torch.rand((7, 6), dtype=torch.float64)
    qdd = torch.rand((7, 6), dtype=torch.float64)
    batched = model.point_acceleration(q, qd, qdd, point)
    assert batched.shape == (7, 3)
    torch.testing.assert_close(batched[3], model.point_acceleration(q[3], qd[3], qdd[3], point))
