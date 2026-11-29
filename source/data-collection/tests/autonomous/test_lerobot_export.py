"""Causal multi-rate export and real LeRobot writer/loader compatibility."""
from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.sensors.force_torque import window_samples
from extdex_data_collection.autonomous.recording.lerobot_export import (
    AutonomousLeRobotExporter, EpisodeWriter, camera_extrinsic, causal_history, export_stride,
)


def example():
    config = CollectionConfig(ft_window_s=.3)
    metadata = {"config": asdict(config), "step_dt": .1,
                "action_schema": "absolute_arm_joints_6_gripper_sign_v2",
                "robot_joint_names": ["joint_a", "joint_b"],
                "joint_names": [f"arm_{i}" for i in range(6)],
                "force_torque": {"body_names": ["left_wrist", "right_wrist"],
                                 "axes": ["fx", "fy", "fz", "tx", "ty", "tz"]},
                "camera_views": {"front": "camera"}, "primary_camera": "camera"}
    data = {"actions": torch.arange(28, dtype=torch.float32).reshape(4, 7),
            "timestamps": torch.arange(4, dtype=torch.float64)*.1,
            "obs": {"robot_joint_pos": torch.arange(8, dtype=torch.float32).reshape(4, 2),
                    "robot_joint_vel": torch.ones(4, 2),
                    "wrist_wrench": torch.arange(48, dtype=torch.float32).reshape(4, 2, 6),
                    "wrist_wrench_valid": torch.tensor([False, True, True, True])},
            "sensors": {"timestamps": torch.tensor([0., .2], dtype=torch.float64),
                        "rgb": torch.stack((torch.zeros(64, 64, 3, dtype=torch.uint8),
                                            torch.full((64, 64, 3), 255, dtype=torch.uint8))),
                        "intrinsics": torch.eye(3).repeat(2, 1, 1),
                        "position": torch.tensor([[1., 2., 3.], [4., 5., 6.]]),
                        "quaternion_ros": torch.tensor([[1., 0., 0., 0.]]*2)}}
    return metadata, SimpleNamespace(data=data, success=True)


class MemoryDataset:
    def __init__(self, **kwargs):
        self.root = kwargs["root"]
        (self.root/"meta").mkdir(parents=True)
        self.frames, self.saved = [], []
        self.fps = kwargs["fps"]

    def add_frame(self, frame, **kwargs):
        self.frames.append(({k: np.array(v, copy=True) for k, v in frame.items()}, kwargs))

    def save_episode(self):
        self.saved.append(self.frames)
        self.frames = []

    def stop_image_writer(self):
        pass


def test_each_episode_exports_its_actual_source_target_instruction(tmp_path):
    metadata, episode = example()
    exporter = AutonomousLeRobotExporter(tmp_path/'named_tasks', metadata, dataset_factory=MemoryDataset)
    for target, text in [('wooden_box', 'Pick up the can and throw it into the wooden box.'),
                         ('bean_bag_target', 'Pick up the ball and throw it through the top hole marked 50 on the bean bag target.')]:
        instruction = {'source_object_id': 'source/'+target, 'target_object_id': target, 'task_prompt': text,
                       'target_selection': {'candidates': {'small_box': {'eligible': False, 'reason': 'too_small'}}},
                       'source_geometry': {'size': [.04, .06, .1], 'mass': .2}}
        episode.data['autonomous'] = {'task_json_utf8': torch.tensor(
            [list(json.dumps(instruction).encode('utf-8'))], dtype=torch.uint8)}
        exporter.write_episode(episode, 'demo_'+target)
        assert all(kwargs['task'] == text for _, kwargs in exporter.dataset.saved[-1])
    notes = [json.loads(line) for line in (exporter.root/'meta/episode_annotations.jsonl').read_text().splitlines()]
    assert [n['target_object_id'] for n in notes] == ['wooden_box', 'bean_bag_target']
    assert all(n['target_selection'] == instruction['target_selection'] and n['source_geometry'] == instruction['source_geometry'] for n in notes)


def test_compound_physics_annotation_does_not_require_catalog_instruction(tmp_path):
    metadata, episode = example()
    compound = {'actual_mass_kg': .12, 'nominal_mass_kg': .175,
                'bodies': {'shell': {'com_offset_m': [.001, 0., 0.]}},
                'sampled': {'mass_scale': .12/.175}}
    episode.data['autonomous'] = {'compound_randomization_json_utf8': torch.tensor(
        [list(json.dumps(compound).encode())], dtype=torch.uint8)}
    exporter = AutonomousLeRobotExporter(tmp_path/'compound', metadata, dataset_factory=MemoryDataset)
    exporter.write_episode(episode, 'demo_0')
    annotation = json.loads((exporter.root/'meta/episode_annotations.jsonl').read_text())
    assert annotation['compound_randomization'] == compound


def test_state_render_provenance_keeps_original_measurements(tmp_path):
    metadata, episode = example()
    provenance = {'dataset': '/original/dataset.hdf5', 'episode': 'demo_3',
                  'physics_resimulated': False, 'observation_timing': 'pre-action'}
    metadata['image_render_source'] = provenance
    original = episode.data['obs']['wrist_wrench'].clone()
    exporter = AutonomousLeRobotExporter(tmp_path/'rendered', metadata, dataset_factory=MemoryDataset)
    exporter.write_episode(episode, 'demo_3')
    note = json.loads((exporter.root/'meta/episode_annotations.jsonl').read_text())
    schema = json.loads((exporter.root/'meta/recording_schema.json').read_text())
    assert note['image_render_source'] == schema['image_render_source'] == provenance
    np.testing.assert_array_equal(exporter.dataset.saved[0][-1][0]['observation.wrench'], original[-1])
    np.testing.assert_array_equal(episode.data['obs']['wrist_wrench'], original)


def test_history_uses_native_rate_and_never_leaks_between_episodes_or_resets():
    assert window_samples(2., 1/240) == 480
    samples = np.arange(60).reshape(5, 2, 6)
    valid = np.array([0, 1, 1, 0, 1])
    history, mask = causal_history(samples, valid, 2, 4)
    np.testing.assert_array_equal(mask, [0, 0, 1, 1])
    np.testing.assert_array_equal(history[-1], samples[2])
    assert not history[:2].any()
    history, mask = causal_history(samples, valid, 4, 4, reset_step=3)
    np.testing.assert_array_equal(mask, [0, 0, 0, 1])
    assert not history[:3].any()
    assert not causal_history(samples, valid, 0, 4)[0].any()


def test_camera_extrinsic_maps_environment_points_to_optical_coordinates():
    q = np.array([np.sqrt(.5), 0, 0, np.sqrt(.5)])
    transform = camera_extrinsic([1, 2, 3], q)
    np.testing.assert_allclose(transform @ [1, 3, 3, 1], [1, 0, 0, 1], atol=1e-6)
    with pytest.raises(ValueError, match="quaternion"):
        camera_extrinsic([0, 0, 0], [0, 0, 0, 0])


def test_export_keeps_actions_and_image_calibration_on_their_own_clocks(tmp_path):
    metadata, episode = example()
    exporter = AutonomousLeRobotExporter(tmp_path/"dataset", metadata, dataset_factory=MemoryDataset)
    exporter.write_episode(episode, "demo_7")
    exporter.write_episode(episode, "demo_8")
    first = exporter.dataset.saved[0]
    assert len(first) == 4
    for index, (frame, kwargs) in enumerate(first):
        np.testing.assert_array_equal(frame["action"], episode.data["actions"][index])
        assert kwargs == {"task": metadata["config"]["task_prompt"], "timestamp": index*.1}
        camera_index = index // 2
        assert frame["observation.images.front"][0, 0, 0] == camera_index*255
        np.testing.assert_allclose(frame["observation.camera_extrinsics.front"][:3, 3],
                                   -episode.data["sensors"]["position"][camera_index])
        assert frame["observation.camera_timestamp.front"][0] == camera_index*.2
    assert not exporter.dataset.saved[1][0][0]["observation.wrench_history"].any()
    notes = [json.loads(line) for line in (exporter.root/"meta/episode_annotations.jsonl").read_text().splitlines()]
    assert [note["hdf5_episode"] for note in notes] == ["demo_7", "demo_8"]
    assert all(note["success"] is True for note in notes)


def test_failed_only_run_does_not_create_lerobot_dataset(tmp_path):
    metadata, episode = example()
    episode.success = False
    episode.data = {}  # A failed pickup can lack exportable observations.
    root = tmp_path/"dataset"
    exporter = AutonomousLeRobotExporter(root, metadata, dataset_factory=MemoryDataset)
    assert exporter.write_episode(episode, "demo_0") is False
    exporter.close()
    assert exporter.episode_count == 0 and exporter.dataset is None
    assert not root.exists()


def test_mixed_results_keep_all_native_attempts_and_only_successful_lerobot_episodes(tmp_path):
    metadata, successful = example()
    failed = SimpleNamespace(data={}, success=False)
    native_episodes, flushes = [], []
    native = SimpleNamespace(write_episode=native_episodes.append,
                             flush=lambda: flushes.append(True), close=lambda: None)
    exporter = AutonomousLeRobotExporter(tmp_path/"dataset", metadata, dataset_factory=MemoryDataset)
    writer = EpisodeWriter(native, exporter)
    for episode in (failed, successful, failed, successful, failed):
        writer.write_episode(episode)
    writer.close()
    assert [ep.success for ep in native_episodes] == [False, True, False, True, False]
    assert len(flushes) == 5
    assert exporter.episode_count == len(exporter.dataset.saved) == 2
    notes = [json.loads(line) for line in (exporter.root/"meta/episode_annotations.jsonl").read_text().splitlines()]
    assert [note["episode_index"] for note in notes] == [0, 1]
    assert [note["hdf5_episode"] for note in notes] == ["demo_1", "demo_3"]
    assert all(note["success"] is True for note in notes)
    schema = json.loads((exporter.root/"meta/recording_schema.json").read_text())
    assert schema["episode_filter"] == "success_only"


def test_each_camera_keeps_its_own_clock_and_changing_intrinsics(tmp_path):
    from copy import deepcopy
    metadata, episode = example()
    metadata["camera_views"]["wrist"] = "wrist_camera"
    wrist = deepcopy(episode.data["sensors"])
    wrist["timestamps"][1] = .1
    wrist["intrinsics"][1, 0, 0] = 125.
    episode.data["sensors"]["views"] = {"wrist": wrist}
    exporter = AutonomousLeRobotExporter(tmp_path/"dataset", metadata, dataset_factory=MemoryDataset)
    exporter.write_episode(episode, "demo_0")
    row = exporter.dataset.saved[0][1][0]
    assert row["observation.camera_timestamp.front"][0] == 0
    assert row["observation.camera_timestamp.wrist"][0] == .1
    assert row["observation.camera_intrinsics.wrist"][0, 0] == 125
    assert row["observation.images.front"][0, 0, 0] == 0
    assert row["observation.images.wrist"][0, 0, 0] == 255


def test_10hz_export_preserves_native_ft_history_and_causal_images(tmp_path):
    metadata, episode = example()
    metadata["step_dt"] = 1/240
    metadata["config"].update(lerobot_hz=10, ft_window_s=2.)
    data = episode.data
    data["actions"] = torch.arange(50*7, dtype=torch.float32).reshape(50, 7)
    data["timestamps"] = torch.arange(50, dtype=torch.float64)/240
    for key, values in data["obs"].items():
        data["obs"][key] = values.repeat((13,) + (1,)*(values.ndim-1))[:50]
    data["obs"]["wrist_wrench_valid"][:] = True
    data["obs"]["wrist_wrench_valid"][0] = False
    data["sensors"]["timestamps"][1] = .1
    exporter = AutonomousLeRobotExporter(tmp_path/"dataset", metadata, dataset_factory=MemoryDataset)
    exporter.write_episode(episode, "demo_0")
    frames = exporter.dataset.saved[0]
    assert exporter.dataset.fps == 10
    assert len(frames) == 3
    for (frame, kwargs), index in zip(frames, (0, 24, 48)):
        assert kwargs["timestamp"] == index/240
        np.testing.assert_array_equal(frame["action"], data["actions"][index])
        assert frame["observation.wrench_history"].shape == (480, 2, 6)
        expected, mask = causal_history(data["obs"]["wrist_wrench"].numpy(),
                                       data["obs"]["wrist_wrench_valid"].numpy(), index, 480)
        np.testing.assert_array_equal(frame["observation.wrench_history"], expected)
        np.testing.assert_array_equal(frame["observation.wrench_history_valid"], mask)
        assert frame["observation.camera_timestamp.front"][0] == (0 if index == 0 else .1)
        assert frame["observation.images.front"][0, 0, 0] == (0 if index == 0 else 255)
    assert data["actions"].shape[0] == 50  # Native recording is untouched.
    schema = json.loads((exporter.root/"meta/recording_schema.json").read_text())
    assert schema["source_row_stride"] == 24
    assert np.diff(schema["history_offsets_s"])[0] == pytest.approx(1/240)


@pytest.mark.parametrize("rate", [0, -1, 7, 241, 10.5, float("nan")])
def test_export_rejects_invalid_or_nondividing_rates(rate):
    with pytest.raises(ValueError):
        export_stride(240, rate)


def test_downsample_rebuilds_readable_episodes_videos_and_indices(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import pyarrow.parquet as pq
    import av
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from extdex_data_collection.autonomous.recording.downsample_lerobot import downsample
    metadata, episode = example()
    source, output = tmp_path/"source", tmp_path/"output"
    exporter = AutonomousLeRobotExporter(source, metadata)
    try:
        exporter.write_episode(episode, "demo_0")
        exporter.write_episode(episode, "demo_1")
    finally:
        exporter.close()
    manifest = downsample(source, output, fps=5)
    assert manifest["source_row_stride"] == 2
    loaded = LeRobotDataset("extdex/autonomous_throw", root=output, video_backend="pyav")
    assert loaded.fps == 5 and len(loaded) == 4 and loaded.num_episodes == 2
    for episode_index in range(2):
        path = f"data/chunk-000/episode_{episode_index:06d}.parquet"
        old = pq.read_table(source/path).take([0, 2]).to_pylist()
        new = pq.read_table(output/path).to_pylist()
        for row_index, (expected, actual) in enumerate(zip(old, new)):
            for key in expected:
                if key.startswith("observation.") or key == "action":
                    np.testing.assert_array_equal(actual[key], expected[key])
            assert actual["frame_index"] == row_index
            assert actual["index"] == episode_index*2 + row_index
            assert actual["timestamp"] == pytest.approx(row_index/5)
            sample = loaded[episode_index*2+row_index]
            assert sample["task"] == metadata["config"]["task_prompt"]
            assert sample["observation.wrench_history"].shape == (3, 2, 6)
            assert float(sample["observation.images.front"].mean()) == pytest.approx(row_index, abs=.03)
        video = output/f"videos/chunk-000/observation.images.front/episode_{episode_index:06d}.mp4"
        with av.open(str(video)) as container:
            assert float(container.streams.video[0].average_rate) == 5
            assert sum(1 for _ in container.decode(video=0)) == 2
    annotations = [json.loads(line) for line in (output/"meta/episode_annotations.jsonl").read_text().splitlines()]
    assert all(note["success"] is True and note["frames"] == 2 for note in annotations)
    with pytest.raises(FileExistsError):
        downsample(source, output, fps=5)


@pytest.mark.parametrize("bad", ["missing_wrench", "future_camera", "bad_clock", "nan_wrench"])
def test_bad_alignment_fails_before_dataset_creation(tmp_path, bad):
    metadata, episode = example()
    if bad == "missing_wrench":
        del episode.data["obs"]["wrist_wrench"]
    elif bad == "future_camera":
        episode.data["sensors"]["timestamps"] += .05
    elif bad == "bad_clock":
        episode.data["timestamps"][2] += .01
    else:
        episode.data["obs"]["wrist_wrench"][1, 0, 0] = float("nan")
    root = tmp_path/"dataset"
    exporter = AutonomousLeRobotExporter(root, metadata, dataset_factory=MemoryDataset)
    with pytest.raises(ValueError):
        exporter.write_episode(episode, "demo_0")
    assert not root.exists()


def test_native_episode_is_flushed_before_export_failure():
    calls = []
    native = SimpleNamespace(write_episode=lambda ep: calls.append("native"),
                             flush=lambda: calls.append("flush"), close=lambda: calls.append("close"))
    def fail(*args):
        calls.append("export")
        raise RuntimeError("encoding failed")
    exporter = SimpleNamespace(write_episode=fail, close=lambda: calls.append("export_close"))
    writer = EpisodeWriter(native, exporter)
    with pytest.raises(RuntimeError, match="encoding"):
        writer.write_episode(object())
    writer.close()
    assert calls == ["native", "flush", "export", "close", "export_close"]


def test_real_lerobot_roundtrip_is_readable_after_each_episode(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    metadata, episode = example()
    root = tmp_path/"dataset"
    exporter = AutonomousLeRobotExporter(root, metadata)
    try:
        for index in range(2):
            assert exporter.write_episode(SimpleNamespace(success=False, data={}), f"demo_{2*index}") is False
            exporter.write_episode(episode, f"demo_{2*index+1}")
            loaded = LeRobotDataset("extdex/autonomous_throw", root=root, video_backend="pyav")
            assert loaded.num_episodes == index+1
            assert len(loaded) == (index+1)*4
            row = loaded[index*4+2]
            torch.testing.assert_close(row["action"], episode.data["actions"][2])
            assert row["task"] == metadata["config"]["task_prompt"]
            assert row["observation.wrench_history"].shape == (3, 2, 6)
            assert row["observation.images.front"].shape == (3, 64, 64)
            np.testing.assert_allclose(row["observation.camera_extrinsics.front"][:3, 3], [-4, -5, -6])
    finally:
        exporter.close()


@pytest.mark.parametrize("kwargs", [{"ft_window_s": 0}, {"ft_window_s": float("nan")},
                                    {"lerobot_hz": 0}, {"lerobot_hz": 10.5},
                                    {"task_prompt": " "}, {"ft_body_names": ["wrist", "wrist"]}])
def test_invalid_recording_config(kwargs):
    with pytest.raises(ValueError):
        CollectionConfig(**kwargs)


def test_30hz_history_keeps_current_sample_and_respects_reset():
    samples = np.arange(600 * 6, dtype=np.float32).reshape(600, 1, 6)
    valid = np.ones(600, dtype=np.float32)
    history, mask = causal_history(samples, valid, 599, 60, stride=8)
    np.testing.assert_array_equal(history, samples[np.arange(127, 600, 8)])
    assert history.shape == (60, 1, 6)
    assert mask.all()
    history, mask = causal_history(samples, valid, 10, 60, reset_step=5, stride=8)
    assert mask.sum() == 1
    np.testing.assert_array_equal(history[-1], samples[10])
    assert not history[:-1].any()


def test_exporter_history_rate_is_independent_of_row_rate(tmp_path):
    metadata, _ = example()
    metadata['step_dt'] = 1/240
    metadata['config'].update(ft_window_s=2., ft_history_hz=30, lerobot_hz=10)
    exporter = AutonomousLeRobotExporter(tmp_path/'rate', metadata, dataset_factory=MemoryDataset)
    assert exporter.length == 60
    assert exporter.history_stride == 8
    assert exporter.stride == 24


def test_native_hdf5_has_readable_episode_instruction(tmp_path):
    import h5py
    instruction = {'source_object_name': 'red ball', 'target_object_name': 'wooden box',
                   'task_prompt': 'Pick up the red ball and throw it into the wooden box.',
                   'source_geometry': {'size': [.03, .03, .03], 'mass': .02},
                   'source_initial_position': [1., 2., 3.],
                   'target_selection': {'candidates': {'small_box': {'eligible': False}}},
                   'required_score': None}
    encoded = torch.tensor(list(json.dumps(instruction).encode('utf-8')), dtype=torch.uint8)
    with h5py.File(tmp_path/'native.hdf5', 'w') as file:
        data = file.create_group('data')
        native = SimpleNamespace(_hdf5_data_group=data,
            write_episode=lambda episode: data.create_group('demo_0'), flush=file.flush)
        writer = EpisodeWriter(native)
        writer.write_episode(SimpleNamespace(data={'autonomous': {'task_json_utf8': encoded}}))
        assert data['demo_0'].attrs['task_prompt'] == instruction['task_prompt']
        assert data['demo_0'].attrs['target_object_name'] == 'wooden box'
        assert 'required_score' not in data['demo_0'].attrs
        for key in ('source_geometry', 'source_initial_position', 'target_selection'):
            assert json.loads(data['demo_0'].attrs[key]) == instruction[key]


def test_failed_episode_still_saves_start_end_thumbnails(tmp_path):
    from PIL import Image
    _, episode = example()
    episode.success = False
    native = SimpleNamespace(write_episode=lambda episode: None, flush=lambda: None)
    writer = EpisodeWriter(native, preview_dir=tmp_path)
    writer.write_episode(episode)
    start = np.array(Image.open(tmp_path/'front/demo_0_start.jpg'))
    end = np.array(Image.open(tmp_path/'front/demo_0_end.jpg'))
    assert start.max() == 0 and end.min() == 255


def test_lerobot_only_writer_exports_success_without_native_files(tmp_path):
    metadata, successful = example()
    exporter = AutonomousLeRobotExporter(tmp_path/'lerobot', metadata, dataset_factory=MemoryDataset)
    writer = EpisodeWriter(None, exporter)
    writer.write_episode(SimpleNamespace(data={}, success=False))
    writer.write_episode(successful)
    writer.flush()
    writer.close()
    assert exporter.episode_count == 1
    assert len(exporter.dataset.saved) == 1
    assert not (tmp_path/'dataset.hdf5').exists()
    assert not (tmp_path/'thumbnails').exists()


def test_three_view_export_does_not_require_front_stream(tmp_path):
    from copy import deepcopy
    metadata, episode = example()
    metadata['config']['record_front_camera'] = False
    metadata['camera_views'] = {'left': 'left_camera', 'right': 'right_camera', 'wrist': 'wrist_cam'}
    stream = episode.data['sensors']
    episode.data['sensors'] = {'views': {view: deepcopy(stream) for view in metadata['camera_views']}}
    exporter = AutonomousLeRobotExporter(tmp_path/'three_views', metadata, dataset_factory=MemoryDataset)
    assert exporter.write_episode(episode, 'synthetic_test')
    for frame, _ in exporter.dataset.saved[0]:
        assert {k for k in frame if k.startswith('observation.images.')} == {
            'observation.images.left', 'observation.images.right', 'observation.images.wrist'}
        assert not any(k.endswith('.front') for k in frame)
