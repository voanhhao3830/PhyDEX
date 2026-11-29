"""Grasp inspection preserves frames, selection and failed-attempt provenance."""
import json
from types import SimpleNamespace
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from extdex_data_collection.autonomous.visualization.grasp_visualization import (
    candidate_poses_in_env, capture_grasp_scene, record_selected_grasp, gripper_lines,
    export_grasp_viewer, load_attempts,
)
from extdex_data_collection.autonomous.grasping.perception import Grasp


def test_source_and_robot_frames_include_insertion_depth():
    grasp = Grasp(np.array([.1, .2, .3]), np.eye(3), .05, .02, .9)
    source_r = Rotation.from_euler('y', 45, degrees=True).as_matrix()
    root_r = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    source_p, root_p = np.array([.3, -.2, .1]), np.array([2., -3., .7])
    pose = candidate_poses_in_env([grasp], source_r, source_p, root_r, root_p)[0]
    np.testing.assert_allclose(pose[:3, 3], root_r @ (source_r @ [.12, .2, .3]+source_p)+root_p)
    np.testing.assert_allclose(pose[:3, :3], root_r @ source_r)
    jaws = gripper_lines(pose, .05)
    np.testing.assert_allclose((jaws[0]+jaws[3])/2, pose[:3, 3])
    assert candidate_poses_in_env([], source_r, source_p, root_r, root_p).shape == (0, 4, 4)


def test_snapshot_and_selected_wrist_use_correct_parallel_slot(monkeypatch):
    monkeypatch.setitem(sys.modules, 'isaaclab.utils.math', SimpleNamespace(
        matrix_from_quat=lambda q: torch.eye(3)))
    origins = torch.tensor([[0., 0, 0], [8., 0, 0]])
    robot = SimpleNamespace(data=SimpleNamespace(root_quat_w=torch.ones((2, 4)),
        root_pos_w=origins+torch.tensor([2., 0, 0])))
    camera = SimpleNamespace(data=SimpleNamespace(
        intrinsic_matrices=torch.eye(3).repeat(2, 1, 1), quat_w_ros=torch.ones((2, 4)),
        pos_w=origins.clone(), output={
            'distance_to_image_plane': torch.tensor([[[[1.], [0.], [1.]]]]).repeat(2, 1, 1, 1),
            'rgb': torch.tensor([[[[10,20,30], [40,50,60], [70,80,90]]]], dtype=torch.uint8).repeat(2,1,1,1)}))
    ctx = SimpleNamespace(camera_name='camera', spec=SimpleNamespace(size=(.1,.1,.1),shape='sphere'),
        object=SimpleNamespace(data=SimpleNamespace(root_pos_w=origins+torch.tensor([0.,0,1.]),
                                                   root_quat_w=torch.ones((2,4)))))
    class Scene(dict):
        env_origins = origins
    env = SimpleNamespace(scene=Scene(camera=camera))
    grasp = Grasp(np.array([8.,0,1.]), np.eye(3), .05, 0., .8)
    # Grasp source is world; observation returns world-to-robot conversion.
    snapshot = capture_grasp_scene(env, ctx, robot, ([grasp], np.eye(3), np.array([-10.,0,0])), 1)
    np.testing.assert_allclose(snapshot['candidate_poses'][0,:3,3], [0,0,1])
    np.testing.assert_allclose(snapshot['target_points'], [[0,0,1]])
    values = {}
    recorder = SimpleNamespace(env=env, env_id=1, episode=SimpleNamespace(add=values.__setitem__))
    record_selected_grasp(recorder, robot, np.array([.1,0,.5]), np.eye(3), 0)
    np.testing.assert_allclose(values['autonomous/grasp_visualization/wrist_pose'][:3,3], [2.1,0,.5])
    assert int(values['autonomous/grasp_visualization/selected_index']) == 0


def dataset(tmp_path):
    path = tmp_path/'dataset.hdf5'
    with h5py.File(path, 'w') as f:
        for attempt in range(3):
            e = f.create_group(f'data/demo_{attempt}')
            e.attrs['success'] = False
            auto = e.create_group('autonomous')
            auto['condition_id'], auto['attempt_id'] = [0], [attempt]
            g = auto.create_group('grasp_visualization')
            count = 0 if attempt == 2 else 2
            values = dict(points=np.zeros((1,3)), colors=np.array([[20,30,40]]),
                          target_points=np.array([[0,0,.1]]), object_position=np.zeros(3),
                          candidate_poses=np.repeat(np.eye(4)[None], count, axis=0),
                          widths=np.full(count,.05), scores=np.full(count,.9))
            if attempt == 1:
                values.update(selected_index=np.array(1), wrist_pose=np.eye(4))
                auto['pickup_replayed'], auto['pickup_source_attempt'] = [True], [0]
            for key, value in values.items():
                g[key] = np.asarray(value)[None]
    (tmp_path/'summary.json').write_text(json.dumps({'attempts': [dict(
        condition_id=0,attempt_id=0,reason='No feasible approach </script>')]}))
    return path


def test_export_includes_failure_empty_detection_selection_and_replay(tmp_path):
    path = dataset(tmp_path)
    attempts = load_attempts(path)
    assert 'No grasp selected' in attempts[0]['detail']
    assert 'No feasible approach' in attempts[0]['detail']
    assert 'replayed from attempt 0' in attempts[1]['detail']
    assert '0 usable candidates' in attempts[2]['detail']
    selected = [t for t in attempts[1]['traces'] if t['name'].startswith('SELECTED')]
    assert len(selected) == 1 and selected[0]['name'].startswith('SELECTED 2')
    out = export_grasp_viewer(path)
    html = out.read_text()
    assert 'Plotly.react' in html and '/* ATTEMPT_DATA */' not in html
    assert 'No feasible approach </script>' not in html  # Stored text cannot inject HTML.
    assert 'No feasible approach \\u003c/script>' in html
    assert '/* PLOTLY_LIBRARY */' not in html
