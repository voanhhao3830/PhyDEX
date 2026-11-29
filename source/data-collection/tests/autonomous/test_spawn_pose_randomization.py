"""Supported spawn geometry, without simulator startup."""
import importlib.util
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extdex_data_collection.autonomous.config import CollectionConfig

PATH = Path(__file__).resolve().parents[3]/'ExtrinsicDexterity/ExtrinsicDexterity/envs/spawn_pose.py'
spec = importlib.util.spec_from_file_location('spawn_pose', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def settings():
    return dict(support_vertices=np.array(list(product([-.03, .03], [-.02, .02], [-.08, .08]))),
        surface_center=[0., 0., .8], surface_size=[.8, .6, .04],
        surface_rotation=[1., 0., 0., 0.], position_range_m=.1, yaw_range_deg=180.)


def test_seeded_poses_vary_xy_and_world_yaw_preserve_resting_orientation_and_support():
    resting = Rotation.from_euler('xyz', [90., 0., 35.], degrees=True)
    nominal = np.r_[.1, .05, .85, resting.as_quat()[[3, 0, 1, 2]]]
    cfg = settings()
    def sample():
        rng = np.random.default_rng(712)
        return [module.sample_supported_pose(rng, nominal, **cfg) for _ in range(20)]
    a, b = sample(), sample()
    np.testing.assert_allclose(np.array([p for p, _ in a]), np.array([p for p, _ in b]))
    assert np.ptp([p[0] for p, _ in a]) > .12
    assert np.ptp([p[1] for p, _ in a]) > .12
    assert np.ptp([yaw for _, yaw in a]) > 240
    for pose, yaw in a:
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
        expected = Rotation.from_euler('z', yaw, degrees=True)*resting
        np.testing.assert_allclose(rotation.as_matrix(), expected.as_matrix(), atol=1e-12)
        assert (np.abs(pose[:2]-nominal[:2]) <= .1).all()
        points = rotation.apply(cfg['support_vertices'])+pose[:3]
        assert points[:, 2].min() == pytest.approx(.821)
        assert (np.abs(points[:, :2]) <= np.array([.4, .3])-.002).all()


def test_counter_rejection_applies_to_full_rotated_hull():
    cfg = settings()
    surface = Rotation.from_euler('z', 30., degrees=True)
    cfg.update(surface_size=[.3, .25, .04], surface_rotation=surface.as_quat()[[3, 0, 1, 2]])
    rng = np.random.default_rng(3)
    for _ in range(30):
        pose, _ = module.sample_supported_pose(rng, [.1, .08, .9, 1., 0., 0., 0.], **cfg)
        points = Rotation.from_quat(pose[[4, 5, 6, 3]]).apply(cfg['support_vertices'])+pose[:3]
        local = surface.inv().apply(points-cfg['surface_center'])
        assert (np.abs(local[:, :2]) <= np.array(cfg['surface_size'][:2])/2-.002).all()


def test_impossible_spawn_fails_instead_of_placing_off_counter():
    cfg = settings(); cfg['surface_size']=[.01, .01, .04]
    with pytest.raises(ValueError, match='No supported source spawn'):
        module.sample_supported_pose(np.random.default_rng(1), [0., 0., 1., 1., 0., 0., 0.], **cfg)


def test_pose_randomization_is_independent_of_physics_and_legacy_position_override():
    cfg = CollectionConfig(randomize_conditions=False, object_pose_randomization=True,
        object_mass_randomization=True, object_friction_randomization=True, com_mode='geometry')
    assert cfg.object_pose_randomization and cfg.object_mass_randomization
    with pytest.raises(ValueError, match='object_pose_randomization requires'):
        CollectionConfig(object_pose_randomization=True, randomize_conditions=True)
