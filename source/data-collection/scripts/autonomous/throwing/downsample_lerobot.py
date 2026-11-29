"""Downsample a completed LeRobot export without starting Isaac Sim."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from extdex_data_collection.autonomous.recording.downsample_lerobot import main


if __name__ == "__main__":
    raise SystemExit(main())
