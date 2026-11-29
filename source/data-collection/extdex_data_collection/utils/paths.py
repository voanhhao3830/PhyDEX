# SPDX-License-Identifier: Apache-2.0
"""Source checkout discovery and replay paths; safe before simulator startup."""
from __future__ import annotations
import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parent


def add_project_paths() -> None:
    """Make both source packages importable from a plain checkout."""
    extension_src = PROJECT_ROOT.parent / "ExtrinsicDexterity"
    for candidate in (extension_src, PROJECT_ROOT):
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


def isaaclab_root() -> Path:
    """Locate the Isaac Lab checkout.

    ``$ISAACLAB_PATH`` when ``isaaclab.sh`` exported one, otherwise the ``isaaclab.sh`` symlink
    beside this package resolved to its target. Deliberately not derived from ``isaaclab.__file__``
    so it also works before the app has started, which is when
    :mod:`extdex_data_collection.recording.replay` needs it.
    """
    from_env = os.environ.get("ISAACLAB_PATH")
    if from_env and (Path(from_env) / "scripts").is_dir():
        return Path(from_env)

    link = PROJECT_ROOT / "isaaclab.sh"
    if link.exists():
        return link.resolve().parent

    raise SystemExit(
        "Could not find the Isaac Lab checkout. Set ISAACLAB_PATH, or restore the isaaclab.sh"
        f" symlink at {link}."
    )


def replay_command(dataset_path: Path, task_name: str) -> str:
    """The command that plays a recorded dataset back."""
    launcher = PACKAGE_ROOT / "recording" / "replay.py"
    return f"./isaaclab.sh -p {launcher} --task {task_name} --dataset_file {dataset_path}"
