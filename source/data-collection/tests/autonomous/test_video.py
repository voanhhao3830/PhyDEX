"""Exported video must preserve the recorded capture timing, or refuse to export."""
import subprocess

import h5py
import numpy as np
import pytest

from extdex_data_collection.autonomous.visualization.video import capture_rate, export_dataset, export_episode
from extdex_data_collection.autonomous.collection.completion import recorded_end_step


def write_dataset(path, episodes=("demo_0",), frames=6, rate=30.0, size=(8, 6), camera=True):
    """Build the minimal autonomous episode layout the exporter reads."""
    with h5py.File(path, "w") as dataset:
        data = dataset.create_group("data")
        for index, name in enumerate(episodes):
            episode = data.create_group(name)
            if not camera:
                episode.create_group("sensors")
                continue
            height, width = size
            rgb = np.zeros((frames, height, width, 3), dtype=np.uint8)
            # A moving bright column makes a decoded frame count meaningful.
            for frame in range(frames):
                rgb[frame, :, frame % width] = 255
            rgb[:, 0, 0] = index
            episode.create_dataset("sensors/rgb", data=rgb)
            episode.create_dataset("sensors/timestamps", data=np.arange(frames)/rate)
    return path


def decoded_frame_rate(path):
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,avg_frame_rate", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.strip().split(",")
    numerator, denominator = (int(part) for part in output[0].split("/"))
    return numerator/denominator, int(output[1])


def test_recorded_capture_rate_is_exact():
    assert capture_rate(np.arange(10)/240.0) == 240
    assert capture_rate(np.arange(4)/30.0) == 30


def test_target_review_export_only_writes_successful_episodes(tmp_path):
    path = write_dataset(tmp_path/'data.hdf5', episodes=('demo_0','demo_1'))
    with h5py.File(path,'a') as dataset:
        dataset['data/demo_0'].attrs['success'] = False
        dataset['data/demo_1'].attrs['success'] = True
    written = export_dataset(path,tmp_path/'video',camera='front',success_only=True)
    assert [p.name for p in written] == ['demo_1.mp4']
    assert decoded_frame_rate(written[0]) == (30,6)


@pytest.mark.parametrize("timestamps, message", [
    (np.array([0.0]), "At least two"),
    (np.array([0.0, np.inf]), "finite"),
    (np.array([-1.0, 0.0]), "nonnegative"),
    (np.array([0.0, 1.0, 1.0]), "strictly increasing"),
    (np.array([0.0, 1.0, 1.5]), "nonuniform"),
])
def test_timing_that_playback_cannot_represent_is_rejected(timestamps, message):
    with pytest.raises(ValueError, match=message):
        capture_rate(timestamps)


def test_export_preserves_frame_count_and_playback_rate(tmp_path):
    dataset = write_dataset(tmp_path/"dataset.hdf5", frames=9, rate=30.0)
    output = export_episode(dataset, tmp_path/"video/demo_0.mp4")
    assert output.is_file()
    rate, frames = decoded_frame_rate(output)
    assert (rate, frames) == (30.0, 9)


def test_nondefault_capture_rate_is_carried_into_the_container(tmp_path):
    dataset = write_dataset(tmp_path/"dataset.hdf5", frames=8, rate=60.0)
    rate, frames = decoded_frame_rate(export_episode(dataset, tmp_path/"demo_0.mp4"))
    assert (rate, frames) == (60.0, 8)


def test_export_never_overwrites_or_writes_an_unplayable_name(tmp_path):
    dataset = write_dataset(tmp_path/"dataset.hdf5")
    export_episode(dataset, tmp_path/"demo_0.mp4")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        export_episode(dataset, tmp_path/"demo_0.mp4")
    with pytest.raises(ValueError, match="must end in .mp4"):
        export_episode(dataset, tmp_path/"demo_0.avi")


def test_missing_episode_or_camera_is_reported_not_silently_skipped(tmp_path):
    dataset = write_dataset(tmp_path/"dataset.hdf5")
    with pytest.raises(ValueError, match="no episode demo_3"):
        export_episode(dataset, tmp_path/"demo_3.mp4", episode="demo_3")
    headless = write_dataset(tmp_path/"headless.hdf5", camera=False)
    with pytest.raises(ValueError, match="no recorded camera"):
        export_episode(headless, tmp_path/"headless.mp4")


def test_every_attempt_is_exported_in_recorded_order(tmp_path):
    episodes = ("demo_0", "demo_1", "demo_10", "demo_2")
    dataset = write_dataset(tmp_path/"dataset.hdf5", episodes=episodes)
    written = export_dataset(dataset, tmp_path/"video")
    assert [path.name for path in written] == ["demo_0.mp4", "demo_1.mp4", "demo_2.mp4", "demo_10.mp4"]
    assert all(path.is_file() for path in written)


def add_landing_states(path, *, success_step=None):
    with h5py.File(path, "a") as file:
        episode = file["data/demo_0"]
        count = len(episode["sensors/timestamps"])
        episode.create_dataset("timestamps", data=np.arange(count) / 30)
        success = np.zeros(count, dtype=bool)
        if success_step is not None:
            success[success_step:] = True
        episode.create_dataset("autonomous/success", data=success)
        phase = np.full(count, 7)
        phase[:15] = 6  # Moving throw and braking must remain in the video.
        episode.create_dataset("autonomous/phase", data=phase)
        episode.create_dataset("autonomous/released", data=np.ones(count, dtype=bool))
        episode.create_dataset("states/rigid_object/manipulated_object/root_velocity",
                               data=np.zeros((count, 6)))
        episode.create_dataset("states/articulation/robot/joint_velocity", data=np.zeros((count, 8)))
    return path


def test_success_ends_video_at_terminal_step_without_changing_dataset(tmp_path):
    dataset = add_landing_states(write_dataset(tmp_path/"data.hdf5", frames=90), success_step=60)
    output = export_episode(dataset, tmp_path/"trimmed.mp4")
    # Explicit success takes precedence over the earlier inferred rest at step 45.
    assert decoded_frame_rate(output) == (30.0, 61)
    with h5py.File(dataset) as file:
        assert len(file["data/demo_0/sensors/rgb"]) == 90


def test_idle_timeout_tail_is_trimmed_after_full_landing_dwell(tmp_path):
    dataset = add_landing_states(write_dataset(tmp_path/"data.hdf5", frames=90))
    # Exercise a cutoff inside an HDF5 slab: no frames past the cutoff may leak out.
    with h5py.File(dataset, "a") as file:
        sensors = file["data/demo_0/sensors"]
        rgb = sensors["rgb"][:]
        del sensors["rgb"]
        sensors.create_dataset("rgb", data=rgb, chunks=(16, *rgb.shape[1:]))
    assert decoded_frame_rate(export_episode(dataset, tmp_path/"trimmed.mp4")) == (30.0, 45)
    assert decoded_frame_rate(export_episode(dataset, tmp_path/"full.mp4", full_duration=True)) == (30.0, 90)


def test_moving_landing_is_not_trimmed_as_idle(tmp_path):
    dataset = add_landing_states(write_dataset(tmp_path/"data.hdf5", frames=90))
    with h5py.File(dataset, "a") as file:
        episode = file["data/demo_0"]
        episode["states/rigid_object/manipulated_object/root_velocity"][:, 0] = .2
        assert recorded_end_step(episode, 1 / 30) is None
    assert decoded_frame_rate(export_episode(dataset, tmp_path/"moving.mp4")) == (30.0, 90)


def test_multiple_camera_exports_preserve_each_stream_and_legacy_front_path(tmp_path):
    dataset = write_dataset(tmp_path/"multi.hdf5", frames=9)
    with h5py.File(dataset, "a") as file:
        sensors = file["data/demo_0/sensors"]
        for index, name in enumerate(("left", "right", "wrist")):
            count = 6 + index
            sensors.create_dataset(f"views/{name}/rgb", data=np.full((count, 8, 6, 3), 40*index, dtype=np.uint8))
            sensors.create_dataset(f"views/{name}/timestamps", data=np.arange(count)/20)
    outputs = export_dataset(dataset, tmp_path/"video")
    assert [p.relative_to(tmp_path/"video").as_posix() for p in outputs] == [
        "demo_0.mp4", "left/demo_0.mp4", "right/demo_0.mp4", "wrist/demo_0.mp4"]
    assert [decoded_frame_rate(p) for p in outputs] == [(30., 9), (20., 6), (20., 7), (20., 8)]
    selected = export_dataset(dataset, tmp_path/"selected", camera="wrist")
    assert len(selected) == 1 and decoded_frame_rate(selected[0]) == (20., 8)
    with pytest.raises(ValueError, match="no recorded camera"):
        export_episode(dataset, tmp_path/"missing.mp4", camera="missing")
