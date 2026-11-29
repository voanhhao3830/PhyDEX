"""Export recorded episode RGB to browser-playable H.264 MP4, without Isaac Sim.

Playback starts at the first captured frame and follows the recorded camera
interval. Nonuniform capture is rejected: a constant-frame-rate export would
silently change the timing of a throw. Idle frames after success or a settled
landing are omitted by default; --full_duration retains the original stream.
"""
import argparse
import json
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess

from extdex_data_collection.autonomous.collection.completion import recorded_end_step


def capture_rate(timestamps):
    """Return the recorded constant capture rate as an exact fraction."""
    import numpy as np
    timestamps = np.asarray(timestamps)
    if timestamps.ndim != 1 or len(timestamps) < 2:
        raise ValueError("At least two camera timestamps are required to determine playback speed")
    if not np.isfinite(timestamps).all() or timestamps[0] < 0:
        raise ValueError("Camera timestamps must be finite, nonnegative seconds")
    intervals = np.diff(timestamps)
    if not (intervals > 0).all():
        raise ValueError("Camera timestamps must be strictly increasing")
    interval = float((timestamps[-1]-timestamps[0]) / (len(timestamps)-1))
    if not np.allclose(intervals, interval, rtol=1e-6, atol=1e-9):
        raise ValueError("Camera timestamps are nonuniform; a constant-rate export would change playback speed")
    return Fraction(1/interval).limit_denominator(1_000_000)


def encoder_command(ffmpeg, width, height, rate, output):
    """Pipe raw RGB into H.264 with even dimensions and a seekable header."""
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", f"{rate.numerator}/{rate.denominator}", "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output)]


def export_episode(dataset_file, output, episode="demo_0", *, full_duration=False, camera="front",
                   grasp_overlay=False):
    """Stream one recorded episode's camera to MP4, leaving the dataset unchanged."""
    import h5py
    import numpy as np
    output = Path(output)
    if output.suffix.lower() != ".mp4":
        raise ValueError("The output filename must end in .mp4")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing video: {output}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg was not found on PATH; install ffmpeg with libx264 to export MP4")
    with h5py.File(dataset_file, "r") as dataset:
        group = f"data/{episode}"
        if group not in dataset:
            raise ValueError(f"Dataset has no episode {episode}: {sorted(dataset['data'])}")
        stream = f"{group}/sensors" if camera == "front" else f"{group}/sensors/views/{camera}"
        if f"{stream}/rgb" not in dataset:
            raise ValueError(f"Episode {episode} has no recorded camera {camera!r}; collection needs cameras enabled")
        frames = dataset[f"{stream}/rgb"]
        timestamps = dataset[f"{stream}/timestamps"][:]
        rate = capture_rate(timestamps)
        if (frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[0] != len(timestamps)
                or min(frames.shape[1:3]) < 1 or frames.dtype != np.uint8):
            raise ValueError("Camera RGB must have shape (frames, height, width, 3) and dtype uint8")
        count, height, width, _ = frames.shape
        if not full_duration and f"{group}/timestamps" in dataset:
            metadata = json.loads(dataset["data"].attrs.get("env_args", "{}"))
            recorded = metadata.get("autonomous", {})
            action_times = dataset[f"{group}/timestamps"][:]
            step_dt = recorded.get("step_dt")
            if step_dt is None and len(action_times) >= 2:
                step_dt = float(action_times[1] - action_times[0])
            if step_dt is not None and step_dt > 0:
                end = recorded_end_step(dataset[group], step_dt,
                                       recorded.get("criteria", {}).get("containment_s", 0.5))
                if end is not None:
                    end_time = action_times[end - 1] + step_dt
                    count = max(1, int(np.searchsorted(timestamps, end_time, side="left")))
        timestamps = timestamps[:count]
        overlay = None
        if grasp_overlay:
            from extdex_data_collection.autonomous.visualization.grasp_video import GraspVideoOverlay
            overlay = GraspVideoOverlay(dataset[group], dataset[stream])
        output.parent.mkdir(parents=True, exist_ok=True)
        with subprocess.Popen(encoder_command(ffmpeg, width, height, rate, output),
                              stdin=subprocess.PIPE) as encoder:
            try:
                # One HDF5 chunk spans several frames; read each compressed slab once.
                batch = frames.chunks[0] if frames.chunks is not None else 1
                for start in range(0, count, batch):
                    for index, frame in enumerate(frames[start:min(start+batch, count)], start=start):
                        if overlay is not None:
                            frame = overlay.draw(frame, index, timestamps[index], last=index == count-1)
                        encoder.stdin.write(frame.tobytes())
                encoder.stdin.close()
            except BrokenPipeError as exc:
                raise RuntimeError("ffmpeg stopped accepting frames; see its error output above") from exc
            if encoder.wait() != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {encoder.returncode}")
    seconds = count/float(rate)
    print(f"Exported {output}: {count} frames, {float(rate):.6g} fps, {seconds:.3f} s "
          f"(captures {timestamps[0]:.3f}-{timestamps[-1]:.3f} s)", flush=True)
    return output


def export_dataset(dataset_file, directory, *, full_duration=False, camera=None, grasp_overlay=False, success_only=False):
    """Export recorded episodes beside their dataset; return the written files."""
    import h5py
    with h5py.File(dataset_file, "r") as dataset:
        episodes = sorted(dataset["data"], key=lambda name: (len(name), name))
        if success_only:
            episodes = [name for name in episodes if bool(dataset['data'][name].attrs.get('success', False))]
        streams = {}
        for episode in episodes:
            path = f"data/{episode}/sensors/views"
            extra = sorted(dataset[path].keys()) if path in dataset else []
            streams[episode] = [camera] if camera else ["front", *extra]
    directory = Path(directory)
    return [export_episode(dataset_file,
                           (directory if view == "front" else directory/view)/f"{episode}.mp4", episode,
                           full_duration=full_duration, camera=view, grasp_overlay=grasp_overlay)
            for episode in episodes for view in streams[episode]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_file", required=True)
    parser.add_argument("--output", help="New .mp4 filename; defaults to <dataset dir>/video/<episode>.mp4")
    parser.add_argument("--episode", default="demo_0")
    parser.add_argument("--camera", help="View to export: front, left, right, or wrist; --all defaults to every view")
    parser.add_argument("--all", action="store_true", help="Export every episode in the dataset")
    parser.add_argument("--grasp_overlay", action="store_true",
                        help="Overlay recorded candidates and selected grasp during pickup")
    parser.add_argument("--full_duration", action="store_true",
                        help="Include idle frames after success or a settled landing")
    args = parser.parse_args()
    default = Path(args.dataset_file).parent/"video"
    if args.grasp_overlay:
        default = default/"grasps"
    if args.all:
        if args.output:
            parser.error("--output names a single file; use --all with the default directory")
        export_dataset(args.dataset_file, default, full_duration=args.full_duration, camera=args.camera,
                       grasp_overlay=args.grasp_overlay)
        return 0
    if args.camera and args.camera != "front":
        default = default/args.camera
    export_episode(args.dataset_file, args.output or default/f"{args.episode}.mp4", args.episode,
                   full_duration=args.full_duration, camera=args.camera or "front", grasp_overlay=args.grasp_overlay)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
