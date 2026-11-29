# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Project-wide tuning values, read from ``config/settings.yaml``.

Deliberately free of Isaac Lab imports, so it can be read by anything - including tools that never
start a simulator.

Values are looked up by dotted path::

    from ..utils.settings import setting

    resolution = tuple(setting("cameras.resolution"))

A missing file or a missing key is an error rather than a silent default: a typo in a tuning file
should stop the run, not quietly record a dataset with settings nobody chose.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CONFIG_ENV_VAR = "EXTRINSIC_DEXTERITY_SETTINGS"
"""Environment variable pointing at an alternative settings file."""

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


def config_path() -> Path:
    """Path of the settings file currently in effect."""
    return Path(os.path.expanduser(os.environ.get(CONFIG_ENV_VAR, str(DEFAULT_CONFIG_PATH))))


@lru_cache(maxsize=None)
def load_settings(path: str | None = None) -> dict:
    """Read the settings file. Cached, so module-level constants cost one read."""
    resolved = Path(path) if path else config_path()
    assert resolved.is_file(), (
        f"no settings file at {resolved}. Point {CONFIG_ENV_VAR} at one, or restore"
        f" {DEFAULT_CONFIG_PATH}."
    )
    return yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}


def setting(dotted: str) -> Any:
    """Look a value up by dotted path, e.g. ``"gripper.force_range_n"``."""
    node: Any = load_settings()
    for part in dotted.split("."):
        assert isinstance(node, dict) and part in node, (
            f"setting '{dotted}' is missing from {config_path()} (stopped at '{part}')"
        )
        node = node[part]
    return node
