"""Render a saved trajectory without rerunning physics or changing its success label."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from extdex_data_collection.autonomous.runtime.resources import KIT_CPU_ARGS, limit_cpu_usage
limit_cpu_usage()

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dataset_file', required=True)
parser.add_argument('--episode', required=True)
parser.add_argument('--output_dir', type=Path, required=True)
parser.add_argument('--fps', type=int, default=30)
parser.add_argument('--rendering_gpu', type=int, default=0)
parser.add_argument('--save_thumbnails', action='store_true')
parser.add_argument('--height', type=int, help='Override preview image height (also supply --width)')
parser.add_argument('--width', type=int, help='Override preview image width (also supply --height)')
parser.add_argument('--allow_failed', action='store_true', help='Preview a failed attempt with its original outcome label')
parser.add_argument('--export_lerobot', action='store_true',
                    help='Render pre-action RGB and export original actions/wrenches as LeRobot')
args = parser.parse_args()
from extdex_data_collection.autonomous.recording.state_render_job import launch_app, render_episode
app = launch_app(args.rendering_gpu)
code = 1
try:
    render_episode(args)
    code = 0
finally:
    from extdex_data_collection.autonomous.runtime.lifecycle import close_application
    close_application(app, code)
