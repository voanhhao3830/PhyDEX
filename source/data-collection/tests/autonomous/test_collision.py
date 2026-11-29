from types import SimpleNamespace

import numpy as np
import torch

from extdex_data_collection.autonomous.planning.collision import CollisionGeometry, collision_pairs, sphere_box_clearance


class CoaxialChain:
    reference_joint_positions = torch.zeros(6, dtype=torch.float64)
    joint_axes = torch.tensor([[0., 0., 1.]]*6, dtype=torch.float64)
    joint_origins = torch.zeros((6, 3), dtype=torch.float64)
    wrist_position = torch.tensor([.3, 0., 0.], dtype=torch.float64)
    wrist_rotation = torch.eye(3, dtype=torch.float64)

    def _chain(self, q):
        angles = torch.cat((torch.zeros_like(q[..., :1]), q.cumsum(-1)), -1)
        c, s = angles.cos(), angles.sin()
        z, o = torch.zeros_like(c), torch.ones_like(c)
        rotations = torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(*angles.shape, 3, 3)
        return SimpleNamespace(rotations=rotations, translations=q.new_zeros((*angles.shape, 3)))


def geometry():
    config = {"kinematics": {"collision_spheres": {
        "link1": [{"center": [.2, 0., 0.], "radius": .01}],
        "link4": [{"center": [.4, 0., 0.], "radius": .01}],
        "payload": [{"center": [0., 0., 0.], "radius": -1.}]},
        "self_collision_ignore": {"link6": ["payload"]}}}
    world = {"cuboid": {"box": {"dims": [.2, .2, .2], "pose": [0., -1., 0., 1., 0., 0., 0.]}}}
    return CollisionGeometry.from_config(CoaxialChain(), config, world)


def test_box_distance_handles_rotated_faces_corners_and_inside():
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    rotation = t([[[0, -1, 0], [1, 0, 0], [0, 0, 1]]])
    clear = sphere_box_clearance(t([[0, 1.5, 0], [0, 0, 0], [.5, 1.4, 0]]),
        t([.1, .1, .1]), t([[0, 0, 0]]), rotation, t([[1, .2, .2]]))
    torch.testing.assert_close(clear[:, 0], t([.4, -.3, .4]))


def test_same_link_and_adjacent_link_pairs_are_excluded():
    pairs = collision_pairs(["link1", "link1", "link2", "link4"], {"link1": ["link2"]})
    assert pairs.T.tolist() == [[0, 3], [1, 3], [2, 3]]


def test_reference_spheres_move_with_their_joint_depth_and_payload():
    cover = geometry()
    q = cover.model.reference_joint_positions.clone()
    torch.testing.assert_close(cover.clearance(q), q.new_tensor([.49, .18]))
    q[3] = np.pi/2
    torch.testing.assert_close(cover.positions(q), q.new_tensor([[0., -.2, 0.], [.4, 0., 0.]]), atol=1e-12, rtol=0)
    loaded = cover.with_payload([0., 0., .2], .03)
    torch.testing.assert_close(loaded.positions(q)[-1], q.new_tensor([0., .3, .2]), atol=1e-12, rtol=0)
    assert cover.links == ("link1", "link4")  # attachment leaves the unloaded cover intact


def test_collision_clearance_derivative_matches_finite_difference():
    cover = geometry()
    q = torch.full((6,), .1, dtype=torch.float64)
    jac = torch.func.jacfwd(cover.clearance)(q)
    h = 1e-6
    numerical = torch.stack([(cover.clearance(q + h*unit) - cover.clearance(q - h*unit))/(2*h)
                             for unit in torch.eye(6, dtype=q.dtype)], -1)
    torch.testing.assert_close(jac, numerical, atol=1e-8, rtol=1e-6)


def test_chunked_pairs_preserve_the_full_minimum_for_batched_poses():
    from dataclasses import replace
    cover = geometry()
    links = ("link1",)*33 + ("link4",)*33
    q = cover.model.reference_joint_positions
    centers = torch.stack((torch.linspace(.1, .5, 66, dtype=q.dtype),
                           torch.linspace(.4, .1, 66, dtype=q.dtype), torch.zeros(66, dtype=q.dtype)), -1)
    cover = replace(cover, centers=centers, radii=q.new_full((66,), .001),
        depths=torch.tensor([1]*33 + [4]*33), links=links,
        pairs=torch.as_tensor(collision_pairs(links, {})))
    assert cover.pairs.shape[1] > 1024
    poses = torch.stack((q, q + .1))
    points = cover.positions(poses)
    i, j = cover.pairs
    expected = ((points[:, i] - points[:, j]).norm(dim=-1) - cover.radii[i] - cover.radii[j]).amin(-1)
    torch.testing.assert_close(cover.clearance(poses)[:, 1], expected)


def test_worst_self_pair_names_the_closest_links_and_their_margin():
    g = geometry()
    q = torch.zeros(6, dtype=torch.float64)
    a, b, margin = g.worst_self_pair(q)
    assert {a, b} == {"link1", "link4"}
    # Spheres sit at x=0.2 and x=0.4 on a coaxial chain, radius 0.01 each.
    exact = g.clearance(q)[..., 1]
    torch.testing.assert_close(exact.new_tensor(margin), exact.new_tensor(0.2 - 0.02))
    # It must agree with the exact minimum that clearance() reports.
    torch.testing.assert_close(exact.new_tensor(margin), exact)


def test_worst_self_pair_refuses_a_batch_rather_than_mixing_indices():
    import pytest
    g = geometry()
    with pytest.raises(ValueError, match="one configuration at a time"):
        g.worst_self_pair(torch.zeros((4, 6), dtype=torch.float64))


def test_worst_self_pair_is_chunk_invariant():
    from dataclasses import replace
    g = geometry()
    q = torch.full((6,), .3, dtype=torch.float64)
    assert g.worst_self_pair(q) == replace(g, pair_chunk=1).worst_self_pair(q)


def test_ik_motion_segment_is_rest_to_rest_and_respects_the_speed_budget():
    """IKMotion is the planner-free path; its quintic must start and end at rest."""
    from types import SimpleNamespace
    from extdex_data_collection.autonomous.planning.motion import IKMotion

    model = SimpleNamespace(reference_joint_positions=torch.zeros(6, dtype=torch.float64),
                            arm_joint_ids=tuple(range(6)))
    robot = SimpleNamespace(data=SimpleNamespace(
        joint_pos_limits=torch.tensor([[[-6.28, 6.28]]*6], dtype=torch.float64)))
    context = SimpleNamespace(arm_joint_names=[f"j{i}" for i in range(6)])
    motion = IKMotion(model, robot, context, None, 1/240)

    start = torch.zeros(6, dtype=torch.float64)
    goal = torch.tensor([0.8, 0., 0., 0., 0., 0.], dtype=torch.float64)
    path = motion._segment(start, goal)
    torch.testing.assert_close(path[-1], goal)
    # 0.8 rad at 0.8 rad/s budget is a 1 s move at 240 Hz.
    assert len(path) == 240
    # Rest-to-rest: the first and last steps move far less than the midpoint.
    steps = (path[1:] - path[:-1]).abs().max(dim=-1).values
    assert steps[0] < steps[len(steps)//2] and steps[-1] < steps[len(steps)//2]


def test_ik_motion_clamps_a_tiny_move_to_the_minimum_duration():
    from types import SimpleNamespace
    from extdex_data_collection.autonomous.planning.motion import IKMotion

    model = SimpleNamespace(reference_joint_positions=torch.zeros(6, dtype=torch.float64),
                            arm_joint_ids=tuple(range(6)))
    robot = SimpleNamespace(data=SimpleNamespace(
        joint_pos_limits=torch.tensor([[[-6.28, 6.28]]*6], dtype=torch.float64)))
    context = SimpleNamespace(arm_joint_names=[f"j{i}" for i in range(6)])
    motion = IKMotion(model, robot, context, None, 1/240)
    path = motion._segment(torch.zeros(6, dtype=torch.float64),
                           torch.full((6,), 1e-4, dtype=torch.float64))
    assert len(path) == round(0.8 * 240)
    assert motion.validate(path) is None and motion.collision_geometry is None


def hybrid_motion(cover):
    from extdex_data_collection.autonomous.planning.motion import HybridMotion
    motion = HybridMotion.__new__(HybridMotion)
    motion.model = cover.model
    motion.robot_collision_geometry = motion.collision_geometry = cover
    motion.joint_limits = torch.tensor([[-6.28, 6.28]]*6, dtype=torch.float64)
    motion.velocity_limits = torch.full((6,), .8, dtype=torch.float64)
    motion.min_seconds, motion.dt = .8, 1/240
    motion._fallback = motion._payload = None
    return motion


def test_hybrid_rejects_collision_between_clear_endpoints():
    from dataclasses import replace
    import pytest
    from extdex_data_collection.autonomous.planning.motion import MotionFailure
    cover = geometry()
    cover = replace(cover, box_centers=cover.centers.new_tensor([[.4, 0., 0.]]),
                    box_half_sizes=cover.centers.new_full((1, 3), .025))
    motion = hybrid_motion(cover)
    path = torch.zeros((129, 6), dtype=torch.float64)
    path[:, 3] = torch.linspace(0, np.pi, len(path), dtype=path.dtype)
    motion.validate(path[[0, -1]])
    with pytest.raises(MotionFailure, match="world collision"):
        motion.validate(path)


def test_hybrid_checks_attached_payload_and_clears_it_after_release():
    import pytest
    from extdex_data_collection.autonomous.planning.motion import MotionFailure
    motion = hybrid_motion(geometry())
    pose = torch.zeros((1, 6), dtype=torch.float64)
    motion.validate(pose)
    motion.attach_payload([-.3, -1., 0.], .03)
    with pytest.raises(MotionFailure, match="world collision"):
        motion.validate(pose)
    motion.detach_payload()
    motion.validate(pose)


def test_hybrid_waypoints_are_continuous_and_respect_motion_limits():
    motion = hybrid_motion(geometry())
    knots = torch.zeros((3, 6), dtype=torch.float64)
    knots[:, 0] = torch.tensor([0., .5, 1.])
    path = torch.cat((knots[:1], motion._smooth_path(list(knots))))
    torch.testing.assert_close(path[-1], knots[-1])
    velocity = torch.diff(path, dim=0)/motion.dt
    acceleration = torch.diff(velocity, dim=0)/motion.dt
    jerk = torch.diff(acceleration, dim=0)/motion.dt
    assert bool((velocity.abs() <= motion.velocity_limits).all())
    assert float(acceleration.abs().max()) <= 12
    assert float(jerk.abs().max()) <= 500
    assert float(velocity[[0, -1]].abs().max()) < .001
    middle = int((path[:, 0]-.5).abs().argmin())
    assert float(velocity[middle, 0]) > .5  # no stop at the interior lift waypoint
