# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Library of downloadable scene bases.

Scene bases are *not* part of this repository: they are downloaded from Hugging Face into a
single root directory, which is resolved at runtime from the ``EXTRINSIC_DEXTERITY_SCENES_DIR``
environment variable (falling back to :obj:`DEFAULT_SCENES_DIR`).

The expected on-disk layout is::

    <scenes root>/
    ├── InteriorAgent/<scene_id>/<scene_id>.usda
    ├── Robocasa/<scene_id>/scene.usd
    └── ithor/<scene_id>/scene.usda

Each collection is described by a :class:`SceneCollection`, so adding a new source of scene bases
is a single entry in :obj:`SCENE_COLLECTIONS`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg

##
# Scene root resolution.
##

SCENES_DIR_ENV_VAR = "EXTRINSIC_DEXTERITY_SCENES_DIR"
"""Name of the environment variable pointing at the root of the downloaded scene bases."""

DEFAULT_SCENES_DIR = "~/ExtrinsicDexterity/scenes"
"""Root used when :obj:`SCENES_DIR_ENV_VAR` is not set.

A per-user cache directory, not a shared one: machines differ in which volumes exist, which of
them a given user can write to, and what path a shared volume is mounted at. Point
:obj:`SCENES_DIR_ENV_VAR` at a shared cache explicitly if you have one.
"""


def scenes_dir() -> str:
    """Return the root directory holding all scene collections.

    Resolved on every call (not cached at import time) so that the environment variable can be
    set from a launch script before the first environment is created.
    """
    return os.path.expanduser(os.environ.get(SCENES_DIR_ENV_VAR, DEFAULT_SCENES_DIR))


##
# Scene collections.
##


@dataclass(frozen=True)
class SceneCollection:
    """A set of scene bases that share a provenance and an on-disk layout."""

    name: str
    """Key used to reference the collection from a task, e.g. ``"robocasa"``."""

    directory: str
    """Name of the collection's directory below :func:`scenes_dir`."""

    stage_pattern: str
    """Relative path of a scene's root USD, with ``{scene_id}`` substituted in."""

    hf_repo_id: str | None = None
    """Hugging Face repository the collection is downloaded from (documentation only)."""

    @property
    def root(self) -> str:
        """Absolute path of the collection's directory."""
        return os.path.join(scenes_dir(), self.directory)

    def scene_ids(self) -> list[str]:
        """Sorted ids of every scene currently downloaded for this collection."""
        if not os.path.isdir(self.root):
            return []
        return sorted(entry for entry in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, entry)))

    def stage_path(self, scene_id: str) -> str:
        """Absolute path of a scene's root USD.

        Raises:
            FileNotFoundError: If the scene root USD is not on disk. The error lists what is
                available, since a missing scene usually means an incomplete download or a wrong
                value for :obj:`SCENES_DIR_ENV_VAR`.
        """
        path = os.path.join(self.root, self.stage_pattern.format(scene_id=scene_id))
        if not os.path.isfile(path):
            available = self.scene_ids()
            hint = ", ".join(available[:10]) + (", ..." if len(available) > 10 else "") if available else "none"
            raise FileNotFoundError(
                f"Scene '{scene_id}' of collection '{self.name}' not found at: {path}"
                f"\n  Scenes root: {scenes_dir()} (override with ${SCENES_DIR_ENV_VAR})"
                f"\n  Available scenes: {hint}"
            )
        return path


ASSETS_HF_REPO = "extrinsic-dexterity-project/ExtrinsicDexterity-Issac"
"""Hugging Face dataset repo (type ``dataset``) all scene and object assets are downloaded from.

Requires an access token: ``huggingface-cli login`` or ``export HF_TOKEN=...``. Fetch only what
you need, e.g.::

    hf download extrinsic-dexterity-project/ExtrinsicDexterity-Issac \\
        --repo-type dataset --local-dir ~/ExtrinsicDexterity \\
        --include "scenes/Robocasa/robocasa-robocasakitchen-8-8/*" --include "object/book/*"

The repo's own top-level layout is ``scenes/<collection>/<scene_id>/...`` and
``object/<object_name>/...``, which is exactly :obj:`DEFAULT_SCENES_DIR` and
:obj:`~ExtrinsicDexterity.assets.objects.DEFAULT_OBJECTS_DIR` - downloading into ``--local-dir
~/ExtrinsicDexterity`` needs no further setup.
"""

INTERIOR_AGENT = SceneCollection(
    name="interior_agent",
    directory="InteriorAgent",
    stage_pattern="{scene_id}/{scene_id}.usda",
    hf_repo_id=ASSETS_HF_REPO,
)

ROBOCASA = SceneCollection(
    name="robocasa",
    directory="Robocasa",
    stage_pattern="{scene_id}/scene.usd",
    hf_repo_id=ASSETS_HF_REPO,
)

ITHOR = SceneCollection(
    name="ithor",
    directory="ithor",
    stage_pattern="{scene_id}/scene.usda",
    hf_repo_id=ASSETS_HF_REPO,
)

SCENE_COLLECTIONS: dict[str, SceneCollection] = {
    collection.name: collection for collection in (INTERIOR_AGENT, ROBOCASA, ITHOR)
}
"""All known scene collections, keyed by :attr:`SceneCollection.name`."""


def get_collection(name: str) -> SceneCollection:
    """Look up a scene collection by name."""
    try:
        return SCENE_COLLECTIONS[name]
    except KeyError:
        raise KeyError(f"Unknown scene collection: '{name}'. Available: {sorted(SCENE_COLLECTIONS)}") from None


def scene_stage_path(collection: str, scene_id: str) -> str:
    """Absolute path of a scene's root USD, given the collection name and scene id."""
    return get_collection(collection).stage_path(scene_id)


##
# Asset configuration.
##


def scene_stage_cfg(
    collection: str,
    scene_id: str,
    prim_path: str = "{ENV_REGEX_NS}/Scene",
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    scale: tuple[float, float, float] | None = None,
) -> AssetBaseCfg:
    """Build the asset configuration that spawns a scene base as static stage geometry.

    The scene is spawned as an :class:`~isaaclab.assets.AssetBaseCfg`, i.e. it gets no physics
    view of its own: colliders and articulations authored inside the USD are still simulated,
    but the stage is not tracked as a single rigid body.

    Args:
        collection: Name of the scene collection, e.g. ``"robocasa"``.
        scene_id: Id of the scene inside the collection, e.g. ``"robocasa-robocasakitchen-1-8"``.
        prim_path: Prim path the scene is spawned at.
        pos: Position of the scene root, in the environment frame.
        rot: Orientation of the scene root as a ``(w, x, y, z)`` quaternion.
        scale: Optional scale, for collections that are not authored in meters.
    """
    return AssetBaseCfg(
        prim_path=prim_path,
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
        spawn=sim_utils.UsdFileCfg(usd_path=scene_stage_path(collection, scene_id), scale=scale),
    )
