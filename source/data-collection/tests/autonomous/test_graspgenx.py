"""CPU regression tests for GraspGenX frame conversion and worker isolation."""
from dataclasses import replace
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extdex_data_collection.autonomous.config import CollectionConfig, GraspGenXConfig, dependencies
from extdex_data_collection.autonomous.grasping.graspgenx import GraspGenXDetector, convert_grasps
from extdex_data_collection.autonomous.grasping.perception import grasp_wrist_pose


DESCRIPTION = {"fingertip": [0, 0, .136],
               "sweep_volume": {"extents": [.085, .032, .036], "offset": [0, 0, .13]}}


def test_cached_collision_filter_matches_dense_distances_without_gpu_allocation():
    from extdex_data_collection.autonomous.grasping.grasp_collision import collision_free_grasps
    rng = np.random.default_rng(82)
    scene = rng.normal(size=(100, 3))
    samples = rng.normal(size=(30, 3))
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    poses[:, :3, :3] = Rotation.random(5, random_state=rng).as_matrix()
    poses[:, :3, 3] = rng.normal(size=(5, 3))
    expected = []
    for pose in poses:
        world = samples@pose[:3, :3].T+pose[:3, 3]
        expected.append(np.linalg.norm(world[:, None]-scene, axis=-1).min() >= .2)
    np.testing.assert_array_equal(collision_free_grasps(scene, poses, samples, .2), expected)
    assert collision_free_grasps(np.empty((0, 3)), poses, samples, .2).all()
    pose = np.eye(4)[None]
    assert collision_free_grasps([[.2, 0, 0]], pose, [[0, 0, 0]], .2)[0]
    assert not collision_free_grasps([[.19, 0, 0]], pose, [[0, 0, 0]], .2)[0]


def test_geometry_cloud_preserves_object_and_samples_rotated_obstacle_surfaces():
    from extdex_data_collection.autonomous.grasping.object_bank import geometry_grasp_cloud
    root = np.array([4., -3., .2])
    center = np.array([.1, .05, .1])
    rotation = Rotation.from_euler('z', .6)
    box_rotation = Rotation.from_euler('z', -.4)
    q = box_rotation.as_quat()
    box = dict(dims=[.2, .1, .02], pose=[.1, .05, 0., q[3], *q[:3]])
    local = np.array([[0., 0., 0.], [.01, .02, .03]])
    points, mask = geometry_grasp_cloud(local, {'cuboid': {'support': box}}, root,
                                        rotation.as_matrix(), root+center)
    np.testing.assert_allclose(points[mask], local@rotation.as_matrix().T+root+center, atol=3e-7)
    assert (~mask).sum() > 100
    obstacle_local = (points[~mask]-root-np.array(box['pose'][:3]))@box_rotation.as_matrix()
    half = np.array(box['dims'])/2
    assert (np.abs(obstacle_local) <= half+1e-6).all()
    assert (np.abs(np.abs(obstacle_local)-half).min(axis=1) < 1e-6).all()


@pytest.mark.parametrize('profile', ['training', 'physics'])
def test_cached_geometry_grasps_need_no_camera_or_model_inference(monkeypatch, profile):
    import torch
    from extdex_data_collection.autonomous.grasping.perception import observe_grasps
    monkeypatch.setitem(sys.modules, 'isaaclab.utils.math', SimpleNamespace(
        matrix_from_quat=lambda q: torch.eye(3)))
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[0.,0,0],[5.,2.,0]]),
                                                 root_quat_w=torch.ones(2,4)))
    obj = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[0.,0,1],[5.1,2.,1]]),
                                               root_quat_w=torch.ones(2,4)))
    context = SimpleNamespace(object=obj, collision_world=lambda: {'cuboid': {}})
    env = SimpleNamespace(scene={})
    seen = []
    def predict(points, mask, limit, cached):
        seen.append((points, mask, cached))
        return ['cached_grasp']
    detector = SimpleNamespace(object_bank=dict(poses=np.eye(4)[None], scores=np.array([.9]),
        surface_points=np.zeros((64,3))), predict=predict)
    config = CollectionConfig(grasp_source='graspgenx', grasp_bank_mode='reuse', grasp_bank_dir='grasps',
        grasp_observation='geometry', capture_profile=profile, lerobot_hz=10,
        export_lerobot=profile == 'training', lerobot_only=False)
    grasps, _, translation = observe_grasps(env, context, robot, config, detector, env_id=1)
    assert grasps == ['cached_grasp'] and seen[0][1].all()
    np.testing.assert_allclose(seen[0][2][0][0,:3,3], [5.1,2.,1.], atol=1e-6)
    np.testing.assert_allclose(translation, [-5.,-2.,0.])


def test_compound_bank_uses_actual_root_link_and_separates_cache_identity(tmp_path):
    from extdex_data_collection.autonomous.grasping.object_bank import compound_grasp_body, bank_key
    geometry = SimpleNamespace(paths=['/Object/lid', '/Object/base'])
    env = SimpleNamespace(cfg=SimpleNamespace(object_geometry=geometry, payload_articulation=True),
        scene={'manipulated_object': SimpleNamespace(body_names=['base', 'lid'])})
    assert compound_grasp_body(env) == '/Object/base'
    env.cfg.payload_articulation = False
    assert compound_grasp_body(env) == '/Object/lid'
    detector = SimpleNamespace(settings=settings(tmp_path), description=DESCRIPTION)
    spawn = SimpleNamespace(size=(.1, .2, .3))
    assert bank_key(spawn, detector, body_path='/Object/base') != bank_key(spawn, detector, body_path='/Object/lid')


def test_base_to_tip_and_wrist_under_rotated_source_frame():
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [.3, .2, .1]).as_matrix()
    pose[:3, 3] = [.1, .2, .3]
    target = np.array([[-.02, 0, .13], [.02, 0, .13]]) @ pose[:3, :3].T + pose[:3, 3]
    grasp, = convert_grasps(pose[None], [.9], target, DESCRIPTION)
    source_rotation = Rotation.from_euler("z", .7).as_matrix()
    source_position = np.array([1, 2, 3])
    wrist, rotation = grasp_wrist_pose(grasp, source_rotation, source_position,
                                      [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], [0, 0, .14])
    expected = source_rotation @ (pose[:3, 3] - .004 * pose[:3, 2]) + source_position
    np.testing.assert_allclose(wrist, expected)
    np.testing.assert_allclose(rotation[:, 2], source_rotation @ pose[:3, 2])
    np.testing.assert_allclose(rotation[:, 1], source_rotation @ pose[:3, 0])
    assert grasp.width == pytest.approx(.044)
    assert grasp.depth == 0


def test_invalid_and_oversize_grasps_are_rejected_and_scores_sorted():
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    poses[2, 0, 3] = .1
    poses[3, 0, 0] = -1
    poses[4, 1, 3] = np.nan
    target = np.array([[-.02, 0, .13], [.02, 0, .13]])
    grasps = convert_grasps(poses, [.6, .8, .9, .95, .99], target, DESCRIPTION)
    assert [g.score for g in grasps] == [.8, .6]
    assert convert_grasps(poses[:1], [.9], target, DESCRIPTION, limit=0) == []
    with pytest.raises(ValueError):
        convert_grasps(poses, [.5], target, DESCRIPTION)


def test_empty_target_never_launches_worker():
    detector = GraspGenXDetector.__new__(GraspGenXDetector)
    detector._run = lambda *args: pytest.fail("No target must not invoke inference")
    assert detector.predict(np.ones((40, 3)), np.zeros(40, bool)) == []
    assert int(detector.last_prediction["target_point_count"]) == 0
    assert not bool(detector.last_prediction["inference_ran"])
    assert detector.predict(np.full((40, 3), np.nan), np.ones(40, bool)) == []
    with pytest.raises(ValueError, match="incompatible"):
        detector.predict(np.ones((40, 3)), np.ones(10, bool))


def settings(tmp_path):
    hand = tmp_path / "assets/x_grippers/robotiq_2f_85"
    hand.mkdir(parents=True)
    (hand / "config.json").write_text(json.dumps(DESCRIPTION))
    return GraspGenXConfig(python="/isolated/python", assets_dir=str(tmp_path / "assets"))


def test_cached_poses_filter_tilt_and_collisions_without_subprocess(tmp_path):
    detector = GraspGenXDetector(replace(settings(tmp_path), max_tilt_degrees=90.), seed=713, validate_model=False)
    detector._run = lambda *args: pytest.fail('Cached filtering must not start a subprocess')
    detector._gripper_collision_samples = lambda: np.zeros((1, 3))
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:2, :3, :3] = np.diag([1., -1., -1.])
    poses[1, 0, 3] = .2
    target = np.tile([.01, 0., -.13], (40, 1))
    cloud = np.concatenate([target, [[0., 0., 0.]]])
    detector.predict(cloud, [True]*40+[False], cached=(poses, np.array([.8, .9, .7])))
    prediction = detector.last_prediction
    # First downward pose collides; upward third pose violates the approach cone.
    np.testing.assert_allclose(prediction['poses'], poses[1:2])
    np.testing.assert_allclose(prediction['scores'], [.9])
    assert not prediction['inference_ran'] and prediction['bank_used']
    assert prediction['branches'].tolist() == [2] and detector.calls == 1
    assert int(prediction['bank_candidate_count']) == 3
    assert int(prediction['after_approach_filter_count']) == 2
    assert int(prediction['after_collision_filter_count']) == 1
    assert int(prediction['usable_grasp_count']) == 0  # Remaining pose cannot fit the target in its jaws.


def test_subprocess_receives_target_and_near_background_separately(tmp_path):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if "--input" in command:
            with np.load(command[command.index("--input") + 1]) as data:
                assert data["target"].shape == (40, 3)
                np.testing.assert_allclose(data["background"], [[.1, 0, .13]])
            np.savez(command[command.index("--output") + 1], poses=np.eye(4)[None], scores=[.9], branches=[0])
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    with patch("extdex_data_collection.autonomous.grasping.graspgenx.subprocess.run", side_effect=run):
        detector = GraspGenXDetector(settings(tmp_path), device="cuda:1", seed=12)
        cloud = np.concatenate([np.tile([.01, 0, .13], (40, 1)), [[.1, 0, .13], [99, 99, 99]]])
        assert len(detector.predict(cloud, [True]*40+[False]*2)) == 1
    assert calls[1][0] == "/isolated/python"
    assert calls[1][calls[1].index("--device") + 1] == "cuda:1"
    assert calls[1][calls[1].index("--seed") + 1] == "12"
    assert detector.last_prediction["target_points"].shape == (40, 3)


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("worker", 10),
                                    SimpleNamespace(returncode=1, stdout="", stderr="bad model")])
def test_worker_failures_are_not_manual_fallbacks(tmp_path, failure):
    with patch("extdex_data_collection.autonomous.grasping.graspgenx.subprocess.run") as run:
        if isinstance(failure, Exception):
            run.side_effect = failure
        else:
            run.return_value = failure
        with pytest.raises(RuntimeError, match="GraspGenX"):
            GraspGenXDetector(settings(tmp_path))


def test_dependencies_are_isolated_from_anygrasp(tmp_path):
    cfg = settings(tmp_path)
    (tmp_path / "assets/x_grippers/robotiq_2f_85/coll_mesh.obj").touch()
    for side in ("gen", "dis"):
        directory = tmp_path / "models" / side
        directory.mkdir(parents=True)
        (directory / "config.yaml").touch()
        (directory / "epoch_1.pth").touch()
    cfg = replace(cfg, checkpoint_dir=str(tmp_path / "models"))
    modules = []
    with patch("extdex_data_collection.autonomous.config.importlib.util.find_spec",
               side_effect=lambda name: modules.append(name) or object()), patch(
                   "extdex_data_collection.autonomous.config.shutil.which", return_value="python"):
        assert dependencies(CollectionConfig(grasp_source="graspgenx", graspgenx=cfg)) == []
    assert "gsnet" not in modules and "graspgenx" not in modules


@pytest.mark.parametrize("values", [{"num_grasps": 0}, {"max_points": 10}, {"planner": "manual"},
                                    {"threshold": float("nan")}, {"timeout": 0}, {"max_tilt_degrees": 181}])
def test_invalid_configuration(values):
    with pytest.raises(ValueError):
        GraspGenXConfig(**values)


def test_example_and_unknown_settings(tmp_path):
    config = CollectionConfig.load("configs/autonomous/collection.yaml")
    assert config.grasp_source == "graspgenx"
    assert config.motion_source in {"ik", "curobo", "hybrid"}
    path = tmp_path / "bad.yaml"
    path.write_text("graspgenx: {num_grasp: 4}\n")
    with pytest.raises(ValueError, match="unknown graspgenx"):
        CollectionConfig.load(path)


@pytest.mark.parametrize("local_z_min,expected_target", [(None, True), (.01, False)])
def test_observation_uses_requested_slot_and_returns_world_to_robot_transform(
        monkeypatch, local_z_min, expected_target):
    import torch
    from extdex_data_collection.autonomous.grasping.perception import observe_grasps
    root_rotation = Rotation.from_euler("z", .7).as_matrix()
    def matrix_from_quat(quat):
        return torch.tensor(root_rotation if quat[0] == 2 else np.eye(3), dtype=torch.float32)
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", SimpleNamespace(matrix_from_quat=matrix_from_quat))
    root = torch.tensor([[0., 0, 0], [2, 3, 0]])
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=root, root_quat_w=torch.tensor([[1], [2]])))
    obj = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[0., 0, 0], [2, 3, 1]]),
                                               root_quat_w=torch.ones((2, 1))))
    camera = SimpleNamespace(data=SimpleNamespace(
        output={"distance_to_image_plane": torch.ones((2, 1, 1, 1))},
        intrinsic_matrices=torch.eye(3).repeat(2, 1, 1),
        quat_w_ros=torch.ones((2, 1)), pos_w=root))
    env = SimpleNamespace(scene={"camera": camera}, cfg=SimpleNamespace(grasp_local_z_min=local_z_min))
    ctx = SimpleNamespace(object=obj, camera_name="camera", spec=SimpleNamespace(size=[.04]*3, shape="cuboid"))
    seen = []
    detector = SimpleNamespace(predict=lambda points, mask: seen.append((points, mask)) or [])
    _, rotation, translation = observe_grasps(env, ctx, robot, CollectionConfig(grasp_source="graspgenx"), detector, 1)
    np.testing.assert_allclose(seen[0][0], [[2, 3, 1]])
    assert seen[0][1].tolist() == [expected_target]
    np.testing.assert_allclose(rotation, root_rotation.T, atol=1e-7)
    np.testing.assert_allclose(translation, -root_rotation.T @ [2, 3, 0], atol=1e-6)
