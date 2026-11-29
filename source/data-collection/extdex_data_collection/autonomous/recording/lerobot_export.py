"""LeRobot v2.1 export of successful autonomous episodes using the pinned writer.

Rows and wrench histories have independently configurable sampling rates.
Cameras use the latest capture at or before each selected row.
"""
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from extdex_data_collection.autonomous.sensors.force_torque import window_samples
from extdex_data_collection.autonomous.runtime.profiling import measure


def export_stride(source_hz, target_hz):
    """Require exact integer decimation, preserving original sample times."""
    if (isinstance(target_hz, bool) or not np.isfinite(target_hz) or target_hz <= 0
            or int(target_hz) != target_hz or not np.isfinite(source_hz) or source_hz <= 0):
        raise ValueError("Export rate must be a positive integer")
    ratio = source_hz / target_hz
    if ratio < 1 or not np.isclose(ratio, round(ratio), atol=1e-7, rtol=0):
        raise ValueError("Export rate must divide the source rate exactly")
    return round(ratio)


def array(value, dtype=None):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def feature(shape, names=None, dtype="float32"):
    return {"dtype": dtype, "shape": tuple(shape), "names": names}


def causal_history(samples, valid, index, length, reset_step=0, stride=1):
    """Zero-pad only within this episode, never include future or reset data."""
    indices = index - np.arange(length - 1, -1, -1) * stride
    present = indices >= reset_step
    history = np.zeros((length, *samples.shape[1:]), dtype=np.float32)
    mask = np.zeros(length, dtype=np.float32)
    mask[present] = valid[indices[present]]
    history[present] = samples[indices[present]]
    history[mask == 0] = 0
    return history, mask


def camera_extrinsic(position, quaternion):
    """T_camera_env: transform env-relative points into the ROS optical frame."""
    q = array(quaternion, np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid camera quaternion")
    w, x, y, z = q / norm
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = rotation.T
    transform[:3, 3] = -rotation.T @ array(position)
    return transform


class AutonomousLeRobotExporter:
    def __init__(self, root, metadata, *, dataset_factory=None):
        if dataset_factory is None:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            dataset_factory = LeRobotDataset.create
        self.root = Path(root)
        if self.root.exists():
            raise FileExistsError(f"Refusing existing LeRobot output: {self.root}")
        self.metadata = metadata
        self.task = metadata["config"]["task_prompt"]
        self.step_dt = metadata["step_dt"]
        self.source_fps = round(1 / self.step_dt)
        if not np.isclose(self.source_fps * self.step_dt, 1., atol=1e-9, rtol=0):
            raise ValueError("LeRobot export requires an integer physics rate")
        requested_hz = metadata["config"].get("lerobot_hz")
        self.fps = self.source_fps if requested_hz is None else requested_hz
        self.stride = export_stride(self.source_fps, self.fps)
        if metadata["action_schema"] != "absolute_arm_joints_6_gripper_sign_v2":
            raise ValueError("Unsupported autonomous action schema")
        self.history_hz = metadata["config"].get("ft_history_hz") or self.source_fps
        self.history_stride = export_stride(self.source_fps, self.history_hz)
        self.length = window_samples(metadata["config"]["ft_window_s"], 1 / self.history_hz)
        self.factory, self.dataset = dataset_factory, None
        self.episode_count = 0

    def _features(self, data, streams):
        joints = self.metadata["robot_joint_names"]
        bodies = self.metadata["force_torque"]["body_names"]
        axes = self.metadata["force_torque"]["axes"]
        features = {
            "observation.state": feature((len(joints),), joints),
            "observation.velocity": feature((len(joints),), joints),
            "action": feature((7,), [*self.metadata["joint_names"], "gripper_sign"]),
            "observation.wrench": feature((len(bodies), 6), [bodies, axes]),
            "observation.wrench_history": feature((self.length, len(bodies), 6)),
            "observation.wrench_history_valid": feature((self.length,)),
            "observation.wrench_valid": feature((1,)),
        }
        for view, stream in streams.items():
            shape = tuple(stream["rgb"].shape[1:])
            features[f"observation.images.{view}"] = feature(shape, ["height", "width", "channel"], "video")
            features[f"observation.camera_intrinsics.{view}"] = feature((3, 3))
            features[f"observation.camera_extrinsics.{view}"] = feature((4, 4))
            features[f"observation.camera_timestamp.{view}"] = feature((1,), dtype="float64")
        return features

    def _streams(self, data):
        sensors = data.get("sensors", {})
        result = {}
        for view, sensor in self.metadata["camera_views"].items():
            stream = (sensors if sensor == self.metadata["primary_camera"]
                      else sensors.get("views", {}).get(view, {}))
            if "rgb" not in stream:
                raise ValueError(f"Missing recorded camera {view}; cannot export aligned images")
            result[view] = stream
        return result

    def _validate(self, data, streams):
        n = len(data["actions"])
        times = array(data["timestamps"], np.float64)
        if times.shape != (n,) or not np.allclose(times, np.arange(n)*self.step_dt, atol=1e-9, rtol=0):
            raise ValueError("Episode timestamps must start at zero and match the physics rate")
        obs = data["obs"]
        shapes = {"robot_joint_pos": (n, len(self.metadata["robot_joint_names"])),
                  "robot_joint_vel": (n, len(self.metadata["robot_joint_names"])),
                  "wrist_wrench": (n, len(self.metadata["force_torque"]["body_names"]), 6),
                  "wrist_wrench_valid": (n,)}
        for name, shape in shapes.items():
            if name not in obs:
                raise ValueError(f"Episode lacks {name}; replay with recording enabled to measure it")
            values = array(obs[name])
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name}; expected finite {shape}")
        actions = array(data["actions"])
        if actions.shape != (n, 7) or not np.isfinite(actions).all():
            raise ValueError("Expected finite seven-component autonomous actions")
        indices = {}
        for view, stream in streams.items():
            clock = array(stream["timestamps"], np.float64)
            if (clock.ndim != 1 or not len(clock) or not np.isfinite(clock).all()
                    or clock[0] < 0 or np.any(np.diff(clock) <= 0)):
                raise ValueError(f"Invalid camera clock for {view}")
            for name, tail in (("intrinsics", (3, 3)), ("position", (3,)), ("quaternion_ros", (4,))):
                values = array(stream[name])
                if values.shape != (len(clock), *tail) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {view}/{name}")
            rgb = stream["rgb"]
            if (len(rgb.shape) != 4 or rgb.shape[0] != len(clock) or rgb.shape[-1] != 3
                    or min(rgb.shape[1:3]) < 1 or array(rgb[0]).dtype != np.uint8):
                raise ValueError(f"Invalid RGB frames for {view}")
            indices[view] = np.searchsorted(clock, times, side="right") - 1
            if np.any(indices[view] < 0):
                raise ValueError(f"Camera {view} has no causal image for the first action")
        return indices

    def _write_schema(self):
        calibration = {
            "intrinsics": "Per-row observation.camera_intrinsics.<view>, 3x3 K in pixels",
            "extrinsics": "Per-row observation.camera_extrinsics.<view>, 4x4 T_camera_env; "
                          "p_camera = T_camera_env @ p_env; translation in metres",
            "camera_axes": "ROS optical: +X right, +Y down, +Z forward",
            "world_frame": "environment frame: simulation world minus the environment origin",
            "synchronization": "Latest camera capture at or before action time; K, T and timestamp "
                               "belong to that image, including moving wrist cameras",
            "views": self.metadata["camera_views"],
        }
        schema = {"source": "autonomous episode", "episode_filter": "success_only",
                  "state": "absolute robot joint positions in radians",
                  "velocity": "robot joint velocities in radians/second",
                  "action_schema": self.metadata["action_schema"],
                  "action": "six absolute arm joint targets in radians, gripper sign (+1 open, -1 close)",
                  "timing": "pre-action state and wrench; select original rows at the export rate",
                  "export_hz": self.fps, "source_hz": self.source_fps,
                  "source_row_stride": self.stride,
                  "force_torque": self.metadata["force_torque"],
                  "history_sample_hz": self.history_hz,
                  "history_sampling": "causal decimation anchored at current sample; no averaging",
                  "history_offsets_s": ((np.arange(self.length)-self.length+1)/self.history_hz).tolist(),
                  "task_prompt": self.task, "config": self.metadata["config"]}
        if self.metadata.get('image_render_source'):
            schema['image_render_source'] = self.metadata['image_render_source']
        for name, content in (("camera_calibration.json", calibration), ("recording_schema.json", schema)):
            (self.root/"meta"/name).write_text(json.dumps(content, indent=2))

    def write_episode(self, episode, source_episode):
        # Filter before validation or dataset creation: failed pickups/replays may
        # have incomplete observations and must never enter the training dataset.
        # EpisodeWriter has already persisted them to native HDF5 for diagnosis.
        if not bool(episode.success):
            print(f"[lerobot] Skipped unsuccessful episode: {source_episode}", flush=True)
            return False
        data = episode.data
        instruction = self.metadata.get('episode_task', {})
        encoded = data.get('autonomous', {}).get('task_json_utf8')
        if encoded is not None:
            instruction = json.loads(bytes(array(encoded, np.uint8).reshape(-1)).decode('utf-8'))
        episode_prompt = instruction.get('task_prompt', self.task)
        if "actions" not in data or not len(data["actions"]):
            return False
        streams = self._streams(data)
        indices = self._validate(data, streams)
        features = self._features(data, streams)
        if self.dataset is None:
            # LeRobot adds generated columns and video metadata to its input schema.
            self.features = deepcopy(features)
            self.dataset = self.factory(repo_id="extdex/autonomous_throw", root=self.root, fps=self.fps,
                                        robot_type="ur5e_robotiq_2f85", features=features,
                                        use_videos=bool(streams), image_writer_threads=4,
                                        video_backend="pyav", batch_encoding_size=1)
            self._write_schema()
        elif features != self.features:
            raise ValueError("Episode feature schema changed within the LeRobot dataset")
        obs = data["obs"]
        samples = array(obs["wrist_wrench"], np.float32)
        valid = array(obs["wrist_wrench_valid"], np.float32)
        resets = array(data.get("autonomous", {}).get("wrench_reset_steps", []), np.int64)
        selected_indices = range(0, len(data["actions"]), self.stride)
        for index in selected_indices:
            action = data["actions"][index]
            past_resets = resets[resets <= index]
            reset_step = int(past_resets[-1]) if len(past_resets) else 0
            history, mask = causal_history(samples, valid, index, self.length, reset_step, self.history_stride)
            frame = {"observation.state": array(obs["robot_joint_pos"][index], np.float32),
                     "observation.velocity": array(obs["robot_joint_vel"][index], np.float32),
                     "action": array(action, np.float32), "observation.wrench": history[-1],
                     "observation.wrench_valid": valid[index:index+1],
                     "observation.wrench_history": history, "observation.wrench_history_valid": mask}
            for view, stream in streams.items():
                j = indices[view][index]
                frame[f"observation.images.{view}"] = array(stream["rgb"][j])
                frame[f"observation.camera_intrinsics.{view}"] = array(stream["intrinsics"][j], np.float32)
                frame[f"observation.camera_extrinsics.{view}"] = camera_extrinsic(
                    stream["position"][j], stream["quaternion_ros"][j])
                frame[f"observation.camera_timestamp.{view}"] = array(stream["timestamps"][j:j+1], np.float64)
            self.dataset.add_frame(frame, task=episode_prompt, timestamp=index*self.step_dt)
        self.dataset.save_episode()
        annotation = {"episode_index": self.episode_count, "hdf5_episode": source_episode,
                      "success": bool(episode.success), "frames": len(selected_indices), "task": episode_prompt,
                      "source_frames": len(data["actions"]), "source_row_stride": self.stride}
        annotation.update(instruction)
        if self.metadata.get('image_render_source'):
            annotation['image_render_source'] = self.metadata['image_render_source']
        compound = data.get('autonomous', {}).get('compound_randomization_json_utf8')
        if compound is not None:
            annotation['compound_randomization'] = json.loads(bytes(array(compound, np.uint8).reshape(-1)).decode('utf-8'))
        provenance = self.metadata.get("replay_source")
        if provenance:
            source_index = int(array(data["autonomous"]["replay_source_index"])[0])
            annotation["replay_source"] = {"dataset": provenance["dataset"],
                                            "episode": provenance["episodes"][source_index]}
        with (self.root/"meta/episode_annotations.jsonl").open("a") as stream:
            stream.write(json.dumps(annotation)+"\n")
        self.episode_count += 1
        print(f"[lerobot] Saved episode {self.episode_count-1}: {source_episode}, "
              f"{len(selected_indices)} frames at {self.fps} Hz -> {self.root}", flush=True)
        return True

    def close(self):
        if self.dataset is not None:
            self.dataset.stop_image_writer()


class EpisodeWriter:
    """Persist native data first, then export this episode before collection resumes."""
    def __init__(self, native, exporter=None, preview_dir=None):
        self.native, self.exporter, self.count = native, exporter, 0
        self.preview_dir = Path(preview_dir) if preview_dir is not None else None

    def write_episode(self, episode):
        if self.native is not None:
            with measure("native_write"):
                self.native.write_episode(episode)
                compound = getattr(episode, 'data', {}).get('autonomous', {}).get('compound_randomization_json_utf8')
                if compound is not None and hasattr(self.native, '_hdf5_data_group'):
                    self.native._hdf5_data_group[f'demo_{self.count}'].attrs['compound_randomization'] = bytes(
                        array(compound, np.uint8).reshape(-1)).decode('utf-8')
                encoded = getattr(episode, 'data', {}).get('autonomous', {}).get('task_json_utf8')
                if encoded is not None and hasattr(self.native, '_hdf5_data_group'):
                    instruction = json.loads(bytes(array(encoded, np.uint8).reshape(-1)).decode('utf-8'))
                    group = self.native._hdf5_data_group[f'demo_{self.count}']
                    for key, value in instruction.items():
                        if value is not None:
                            group.attrs[key] = json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
                self.native.flush()
        source = f"demo_{self.count}"
        self.count += 1
        if self.preview_dir is not None:
            try:
                from PIL import Image
                sensors = episode.data.get('sensors', {})
                views = {'front': sensors, **sensors.get('views', {})}
                for view, stream in views.items():
                    if 'rgb' not in stream or len(stream['rgb']) == 0:
                        continue
                    destination = self.preview_dir/view
                    destination.mkdir(parents=True, exist_ok=True)
                    for label, index in [('start', 0), ('end', -1)]:
                        frame = Image.fromarray(array(stream['rgb'][index], np.uint8))
                        frame.thumbnail((640, 480))
                        frame.save(destination/f'{source}_{label}.jpg', quality=85)
            except Exception as exc:
                print(f'Thumbnail export failed: {exc}', flush=True)
        if self.exporter is not None:
            with measure("lerobot_export"):
                self.exporter.write_episode(episode, source)

    def flush(self):
        if self.native is not None:
            self.native.flush()

    def close(self):
        try:
            if self.native is not None:
                self.native.close()
        finally:
            if self.exporter is not None:
                self.exporter.close()
