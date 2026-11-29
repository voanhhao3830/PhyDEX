"""Export recorded throwing episodes to MP4 from any working directory."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from extdex_data_collection.autonomous.visualization.video import main


if __name__ == "__main__":
    raise SystemExit(main())
