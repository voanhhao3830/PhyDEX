"""Run autonomous throwing collection from any working directory."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from extdex_data_collection.autonomous.collection.collect import main


if __name__ == "__main__":
    if "--config" not in sys.argv and not any(arg.startswith("--config=") for arg in sys.argv):
        sys.argv.extend(["--config", str(ROOT / "configs/autonomous/collection.yaml")])
    raise SystemExit(main())
