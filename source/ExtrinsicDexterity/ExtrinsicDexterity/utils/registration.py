# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Helpers for registering one task across many scenes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym

ID_PREFIX = "ExtDex"
"""Prefix shared by every task id registered by this extension."""

DEFAULT_ENTRY_POINT = "isaaclab.envs:ManagerBasedRLEnv"
"""Environment class every task is instantiated with."""


def task_id(suite: str, task: str) -> str:
    """Build the scene-independent part of a task id, e.g. ``"ExtDex-Sandbox-ScenePreview"``."""
    return f"{ID_PREFIX}-{suite}-{task}"


def register_scene_variants(
    suite: str,
    task: str,
    cfg_factory: Callable[[Any], Any],
    variants: Sequence[Any],
    entry_point: str = DEFAULT_ENTRY_POINT,
    extra_kwargs: dict | None = None,
    randomize: bool = True,
) -> list[str]:
    """Register one gym environment per scene variant of a task.

    Ids follow ``ExtDex-<Suite>-<Task>-<variant slug>``.

    The configuration is registered as a *factory*, which Isaac Lab's
    :func:`~isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry` calls when the environment is
    created. Nothing touches the filesystem at import time, so importing this extension works even
    when the scene bases are not mounted.

    Domain randomization is applied by default through :func:`~ExtrinsicDexterity.envs.randomization.apply_domain_randomization` and controlled by its YAML. A task may set ``randomize=False`` when its reset contract requires a fixed grasp that independent object or joint jitter would invalidate.

    Args:
        suite: Name of the suite in PascalCase, e.g. ``"Sandbox"``.
        task: Name of the task in PascalCase, e.g. ``"ScenePreview"``.
        cfg_factory: Callable turning one variant into an environment configuration instance.
        variants: The scene variants to register. Each needs a ``slug`` attribute.
        entry_point: Environment class to instantiate.
        extra_kwargs: Additional ``kwargs`` merged into every gym registration.
        randomize: Apply global domain randomization. Tasks requiring a fixed initial grasp may disable it.

    Returns:
        The registered task ids, in the order the variants were given.
    """
    base_id = task_id(suite, task)
    registered = []
    for variant in variants:
        env_id = f"{base_id}-{variant.slug}"
        gym.register(
            id=env_id,
            entry_point=entry_point,
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": _bind(cfg_factory, variant, randomize), **(extra_kwargs or {})},
        )
        registered.append(env_id)
    return registered


def _bind(cfg_factory: Callable[[Any], Any], variant: Any, randomize: bool = True) -> Callable[[], Any]:
    """Bind a variant to its configuration factory.

    A closure is used rather than :func:`functools.partial` because Isaac Lab inspects the entry
    point with :func:`inspect.getfile`, which only accepts real functions.
    """

    def env_cfg_entry_point():
        # import here: the randomization module pulls in isaaclab.sensors, which is only importable
        # once the Kit app is running - by which time this closure is being called, not imported.
        from ..envs.randomization import apply_domain_randomization

        cfg = cfg_factory(variant)
        added = apply_domain_randomization(cfg) if randomize else []
        if added:
            print(f"[ExtrinsicDexterity] domain randomization: {', '.join(added)}")
        return cfg

    # keep the registry readable when listing tasks
    env_cfg_entry_point.__module__ = cfg_factory.__module__
    env_cfg_entry_point.__qualname__ = f"{cfg_factory.__qualname__}({variant.slug})"
    return env_cfg_entry_point
