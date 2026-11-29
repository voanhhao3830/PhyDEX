"""Export completed LeRobot v2.1 episodes at a lower row and video rate."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from extdex_data_collection.autonomous.recording.lerobot_export import export_stride


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def selected_video_frames(path, indices):
    """Decode in presentation order, retaining exactly the selected source rows."""
    import av
    wanted = iter(indices)
    target = next(wanted, None)
    with av.open(str(path)) as video:
        for index, frame in enumerate(video.decode(video=0)):
            if index == target:
                yield frame.to_ndarray(format="rgb24")
                target = next(wanted, None)
                if target is None:
                    return
    if target is not None:
        raise ValueError(f"Video ended before source frame {target}: {path}")


def downsample(source, output, fps=10):
    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import DEFAULT_FEATURES

    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing existing output directory: {output}")
    info = json.loads((source/"meta/info.json").read_text())
    if info["codebase_version"] != "v2.1":
        raise ValueError("This converter requires LeRobot dataset v2.1")
    stride = export_stride(info["fps"], fps)
    # Metadata is published after episode videos finish. Snapshot that completed
    # prefix, so a collector may keep writing later episodes independently.
    count = info["total_episodes"]
    episodes = {entry["episode_index"]: entry for entry in read_jsonl(source/"meta/episodes.jsonl")}
    tasks = {entry["task_index"]: entry["task"] for entry in read_jsonl(source/"meta/tasks.jsonl")}
    notes_path = source/"meta/episode_annotations.jsonl"
    notes = {entry["episode_index"]: entry for entry in read_jsonl(notes_path)} if notes_path.exists() else {}
    if not count or any(index not in episodes for index in range(count)):
        raise ValueError("Source has no complete contiguous episode prefix")
    if notes_path.exists() and any(index not in notes for index in range(count)):
        raise ValueError("Episode annotations are still being written; retry after the export finishes")
    features = {key: {name: deepcopy(value[name]) for name in ("dtype", "shape", "names")}
                for key, value in info["features"].items() if key not in DEFAULT_FEATURES}
    for value in features.values():
        value["shape"] = tuple(value["shape"])
    videos = [key for key, value in features.items() if value["dtype"] == "video"]
    numeric = [key for key in features if key not in videos]
    if any(features[key]["dtype"] == "image" for key in numeric):
        raise ValueError("This converter expects video-backed camera features")
    dataset = LeRobotDataset.create(repo_id="extdex/autonomous_throw", root=output,
        fps=fps, robot_type=info["robot_type"], features=deepcopy(features),
        use_videos=bool(videos), image_writer_threads=4, video_backend="pyav", batch_encoding_size=1)
    manifest = {"source": str(source), "source_hz": info["fps"], "export_hz": fps,
                "source_row_stride": stride, "source_episodes": count,
                "selection": "source rows 0, stride, 2*stride, ...; no averaging",
                "wrench_history": "copied intact at its original internal sampling rate",
                "episodes": []}
    try:
        for episode_index in range(count):
            fields = dict(episode_index=episode_index,
                          episode_chunk=episode_index // info["chunks_size"])
            table = pq.read_table(source/info["data_path"].format(**fields))
            n = episodes[episode_index]["length"]
            if len(table) != n or not n:
                raise ValueError(f"Incomplete source episode {episode_index}")
            timestamps = np.asarray(table["timestamp"])
            if not np.allclose(timestamps, np.arange(n)/info["fps"], atol=1e-4, rtol=0):
                raise ValueError(f"Source episode {episode_index} has an irregular clock")
            indices = range(0, n, stride)
            selected = table.take(list(indices)).to_pylist()
            with ExitStack() as stack:
                streams = {}
                for key in videos:
                    path = source/info["video_path"].format(**fields, video_key=key)
                    stream = selected_video_frames(path, indices)
                    stack.callback(stream.close)
                    streams[key] = stream
                for row_index, row in enumerate(selected):
                    frame = {key: np.asarray(row[key], dtype=features[key]["dtype"]).reshape(
                        features[key]["shape"]) for key in numeric}
                    frame.update({key: next(stream) for key, stream in streams.items()})
                    dataset.add_frame(frame, task=tasks[row["task_index"]], timestamp=row_index/fps)
            dataset.save_episode()
            note = deepcopy(notes.get(episode_index, {"episode_index": episode_index}))
            note.update(frames=len(indices), downsample_source={
                "dataset": str(source), "episode_index": episode_index,
                "frames": n, "row_stride": stride})
            with (output/"meta/episode_annotations.jsonl").open("a") as file:
                file.write(json.dumps(note)+"\n")
            manifest["episodes"].append({"episode_index": episode_index,
                                         "source_frames": n, "frames": len(indices)})
            print(f"[downsample] Episode {episode_index}: {n} -> {len(indices)} rows at {fps} Hz", flush=True)
        for name in ("recording_schema.json", "camera_calibration.json"):
            path = source/"meta"/name
            if path.exists():
                metadata = json.loads(path.read_text())
                if name == "recording_schema.json":
                    metadata.update(export_hz=fps, resampling=manifest,
                        source_hz=metadata.get("source_hz", info["fps"]),
                        source_row_stride=metadata.get("source_row_stride", 1)*stride,
                        timing="pre-action state and wrench; original rows selected at the export rate")
                    if "config" in metadata:
                        metadata["config"]["lerobot_hz"] = fps
                (output/"meta"/name).write_text(json.dumps(metadata, indent=2))
        (output/"meta/downsampling.json").write_text(json.dumps(manifest, indent=2))
    finally:
        dataset.stop_image_writer()
    return manifest


def main():
    from extdex_data_collection.autonomous.runtime.resources import limit_cpu_usage
    limit_cpu_usage()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Existing LeRobot directory")
    parser.add_argument("--output_dir", required=True, help="New LeRobot directory")
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    downsample(args.source, args.output_dir, args.fps)
    return 0
