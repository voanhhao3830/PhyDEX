"""Replay a recorded autonomous throwing attempt."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from extdex_data_collection.autonomous.recording.replay import main


if __name__ == "__main__":
    raise SystemExit(main())
