import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.grasping.perception import (
    centered_cylinder_grasps, create_grasp_detector, grasp_wrist_pose)


@pytest.mark.parametrize('yaw,roll', [(0, 0), (90, 135), (-60, 270)])
def test_can_roll_does_not_rotate_top_down_pinch(yaw, roll):
    rotation = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ Rotation.from_euler(
        'y', 90, degrees=True).as_matrix() @ Rotation.from_euler('z', roll, degrees=True).as_matrix()
    center = np.array([.5, -.1, .9565])
    grasps = centered_cylinder_grasps(center, rotation)
    mapping = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    for grasp in grasps:
        wrist, frame = grasp_wrist_pose(grasp, np.eye(3), np.zeros(3), mapping, (0., .0018, .15))
        np.testing.assert_allclose(frame[:, 2], [0., 0., -1.], atol=1e-12)
        assert abs(frame[:, 0] @ rotation[:, 2]) < 1e-12
        np.testing.assert_allclose(np.cross(grasp.position-center, rotation[:, 2]), 0., atol=1e-12)
        np.testing.assert_allclose(wrist + frame @ [0., .0018, .15], grasp.position)
        assert np.linalg.det(frame) == pytest.approx(1.)


def test_upright_can_is_not_given_horizontal_pinches():
    assert centered_cylinder_grasps(np.zeros(3), np.eye(3)) == []


def test_explicit_geometry_source_does_not_load_or_mislabel_model():
    cfg = CollectionConfig(grasp_source='cylinder', grasp_observation='geometry',
                           grasp_bank_mode='off', capture_profile='physics', export_lerobot=False)
    assert create_grasp_detector(cfg) is None
    with pytest.raises(ValueError):
        CollectionConfig(grasp_source='cylinder', grasp_bank_mode='reuse')


def test_batched_detection_waits_for_settling_even_after_fixed_half_second():
    import ast
    from copy import deepcopy
    from pathlib import Path
    from types import SimpleNamespace
    source = Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/collection/parallel.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'ParallelThrowingCollector')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare_grasps')
    namespace = dict(__name__='extdex_data_collection.autonomous.collection.parallel',
                     __package__='extdex_data_collection.autonomous.collection', deepcopy=deepcopy,
                     record_grasp_detection=lambda *args: None)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    observations = []
    def observe():
        observations.append(True)
        return [], np.eye(3), np.zeros(3)
    session = SimpleNamespace(finished=False, resumed=False, grasp_ready=False, cache={},
                              recorder=SimpleNamespace(step=10000, episode=SimpleNamespace(data={'autonomous': {}})),
                              observe_grasps=observe, config=None)
    collector = SimpleNamespace(config=SimpleNamespace(grasp_source='cylinder'),
                                env=SimpleNamespace(step_dt=1/960), detector=None)
    namespace['prepare_grasps'](collector, {0: session})
    assert observations == []
    session.grasp_ready = True
    namespace['prepare_grasps'](collector, {0: session})
    assert observations == [True]
    assert session.cache['grasps'][0] == []


@pytest.mark.parametrize('clearance,height,steps,expected', [
    (-.002, .96, 500, 'contents penetrated cavity by 2.000 mm'),
    (0., .61, 700, 'assembly fell below counter'),
    (0., .96, 28800, 'timeout at phase 0'),
])
def test_compound_failure_diagnostic_distinguishes_drop_from_penetration(clearance, height, steps, expected):
    import ast
    from pathlib import Path
    from types import SimpleNamespace as NS
    import torch
    source = Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/collection/parallel.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'ThrowSession')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'observe')
    namespace = dict(AttemptFailed=RuntimeError)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    ctx = NS(success=[False], failed=[True], status=lambda _: 'failed',
             minimum_clearance=[clearance], bounds=torch.tensor([[[0., 0., height]]*2]),
             progress=NS(detached=[False], elapsed=[steps]))
    session = NS(release_state=None, env_id=0, ctx=ctx,
                 env=NS(step_dt=1/960, cfg=NS(criteria=NS(table_height=.92, bounds_drop=.3, timeout_s=30))))
    with pytest.raises(RuntimeError, match=expected):
        namespace['observe'](session, 0)
