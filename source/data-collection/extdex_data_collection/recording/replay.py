# Copyright (c) 2026
# SPDX-License-Identifier: Apache-2.0

"""Run Isaac Lab's ``replay_demos.py`` against a dataset recorded from this project.

Why a launcher exists at all
----------------------------
``replay_demos.py`` is used unmodified - this module only makes this project's tasks visible to
it. They are not, on their own: ``gym.register`` runs when ``ExtrinsicDexterity`` is imported, and
nothing in Isaac Lab imports it.

The usual escape hatch does not work here. Gym's ``"package:Task-v0"`` syntax imports ``package``
during ``gym.make``, but ``replay_demos.py`` calls ``parse_env_cfg`` first, which strips the
prefix and looks the id up directly::

    gymnasium.error.NameNotFound: Environment `ExtDex-Gravity-LiftBook-Robocasa-8-8` doesn't exist.

Nor can the extension simply be imported before handing over: it reaches ``pxr`` through
``isaaclab.utils``, which is only importable once the Kit app is running - and the app is started
by ``replay_demos.py`` itself, half way down its own preamble.

So the import is deferred to the first moment it can succeed. ``replay_demos.py`` imports
``isaaclab_tasks`` immediately after launching the app and well before it resolves the task, so
that import is used as the trigger. Gymnasium 0.29 ships a ``gymnasium.envs`` entry-point plugin
loader that would have been the tidy answer, but nothing calls it - ``load_plugin_envs`` is dead
code in that release.

Usage
-----
Every flag belongs to ``replay_demos.py`` and is passed straight through::

    ./isaaclab.sh -p extdex_data_collection/recording/replay.py \\
        --task ExtDex-Gravity-LiftBook-Robocasa-8-8-v0 \\
        --dataset_file ./datasets/dataset.hdf5

    # step through, checking the replayed scene against the recorded states
    ./isaaclab.sh -p extdex_data_collection/recording/replay.py ... --validate_states

    # replay only some episodes, and report whether each still satisfies the success term
    ./isaaclab.sh -p extdex_data_collection/recording/replay.py ... --select_episodes 0 3 --validate_success_rate

The one added option is ``--replay_hz`` (see :obj:`DEFAULT_REPLAY_HZ`), which is consumed here and
not forwarded.
"""

from __future__ import annotations

import builtins
import importlib.util
import sys
from pathlib import Path

# this file is run as a script, so the package it lives in is not on sys.path yet
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from extdex_data_collection.utils.paths import add_project_paths, isaaclab_root  # noqa: E402
from extdex_data_collection.utils.rate import RateLimiter  # noqa: E402


DEFAULT_REPLAY_HZ = 30
"""Steps per second when playing back, matching the rate demos are recorded at.

``replay_demos.py`` does not pace itself - it steps as fast as the machine manages, so a
three-hundred step demonstration is over in a couple of seconds and the window closes again
before you have focused on it. That looks exactly like a replay that failed to start.
"""


TRIGGER_MODULE = "isaaclab_tasks"
"""Import that marks the point where the Kit app is up and the task registry is being built."""

EXTENSION_MODULE = "ExtrinsicDexterity"
"""The package whose import registers every ``ExtDex-*`` task id."""


def install_registration_hook() -> None:
    """Import the extension the moment :obj:`TRIGGER_MODULE` is first imported.

    Wrapping ``builtins.__import__`` rather than adding a ``sys.meta_path`` finder keeps this to
    one obvious place: a meta-path finder has to answer ``find_spec`` for the module it is
    watching and then delegate loading back to the real machinery, which is more moving parts for
    the same effect. The wrapper removes itself as soon as it has fired.
    """
    add_project_paths()

    real_import = builtins.__import__
    state = {"done": False}

    def guarded_import(name, *args, **kwargs):
        module = real_import(name, *args, **kwargs)
        if not state["done"] and name == TRIGGER_MODULE:
            # set before importing: the extension imports isaaclab_tasks itself, and this must not
            # re-enter
            state["done"] = True
            builtins.__import__ = real_import
            __import__(EXTENSION_MODULE)
            print(f"[replay] registered {EXTENSION_MODULE} tasks")
        return module

    builtins.__import__ = guarded_import


def take_replay_hz(argv: list[str]) -> tuple[int, list[str]]:
    """Pull ``--replay_hz`` out of the argument list; the rest belongs to ``replay_demos.py``.

    Removed rather than forwarded because that parser would reject an option it does not define.
    """
    hz = DEFAULT_REPLAY_HZ
    remaining: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == "--replay_hz":
            hz = int(argv[index + 1])
            index += 2
        elif argv[index].startswith("--replay_hz="):
            hz = int(argv[index].split("=", 1)[1])
            index += 1
        else:
            remaining.append(argv[index])
            index += 1
    return hz, remaining


def with_cameras_enabled(argv: list[str]) -> list[str]:
    """Add ``--enable_cameras`` if it is not already there.

    Every task in this project puts cameras in its scene, and ``replay_demos.py`` builds the task
    exactly as configured - it has no ``--no_cameras`` to strip them. Creating a camera sensor
    without the rendering pipeline enabled does not raise: Kit tears the process down, exit code
    0, no traceback, immediately after ``Time taken for simulation start``. That is
    indistinguishable from a replay that simply refused to run, so the flag is supplied rather
    than left as something to remember.
    """
    if "--enable_cameras" in argv:
        return argv
    print("[replay] adding --enable_cameras (this project's tasks carry camera sensors)")
    return [*argv, "--enable_cameras"]


def patch_replay_rate(module, hz: int) -> None:
    """Pace the replayed environment, so a demonstration plays at the speed it was recorded.

    ``0`` restores ``replay_demos.py``'s own behaviour of going as fast as it can.

    Reaches the environment by wrapping ``gym.make``, because the script builds it inside
    ``main()`` and never hands it out.
    """
    if hz <= 0:
        return

    real_make = module.gym.make
    limiter = RateLimiter(hz)

    def make(*args, **kwargs):
        env = real_make(*args, **kwargs)
        base = env.unwrapped
        real_step = base.step

        def step(action):
            result = real_step(action)
            limiter.sleep(base)
            return result

        base.step = step
        return env

    module.gym.make = make


def drop_batch_axis(state):
    """Strip the leading length-1 axis from a state loaded out of a dataset.

    :meth:`~isaaclab.utils.datasets.EpisodeData.get_state` returns ``states[index, None]``, so
    every leaf keeps a batch axis: ``root_pose`` comes back as ``(1, 7)``. That is what
    ``env.reset_to`` wants, but ``replay_demos.py``'s ``compare_states`` puts it against a runtime
    state it has already indexed down to ``(7,)`` and compares the two with :func:`len`. The
    lengths are then 1 against 7 whatever the values are, so ``--validate_states`` raises::

        ValueError: State shape of root_pose for asset robot don't match

    on any dataset, from this project or from ``record_demos.py``. Only the comparison is wrong -
    the recorded states themselves are fine - so the batch axis is dropped on the way in and
    Isaac Lab's own comparison does the rest.
    """
    if isinstance(state, dict):
        return {key: drop_batch_axis(value) for key, value in state.items()}
    if getattr(state, "ndim", 0) > 1 and state.shape[0] == 1:
        return state[0]
    return state


def patch_state_comparison(module) -> None:
    """Make ``--validate_states`` compare like against like. See :func:`drop_batch_axis`."""
    original = module.compare_states

    def compare_states(state_from_dataset, runtime_state, runtime_env_index):
        return original(drop_batch_axis(state_from_dataset), runtime_state, runtime_env_index)

    module.compare_states = compare_states


def main() -> None:
    script = isaaclab_root() / "scripts" / "tools" / "replay_demos.py"
    if not script.is_file():
        raise SystemExit(f"Isaac Lab's replay script is not where it was expected: {script}")

    install_registration_hook()

    replay_hz, forwarded = take_replay_hz(sys.argv[1:])
    forwarded = with_cameras_enabled(forwarded)

    # hand replay_demos.py its own argv, so its parser sees exactly what the user typed
    sys.argv = [str(script), *forwarded]

    # loaded under its own name rather than as "__main__", so its bottom-of-file guard does not
    # fire and there is a window to patch before main() runs. Importing still launches the app and
    # parses the command line, which is what has to happen first
    spec = importlib.util.spec_from_file_location("extdex_replay_demos", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    patch_state_comparison(module)
    patch_replay_rate(module, replay_hz)
    if replay_hz > 0:
        print(f"[replay] playing back at {replay_hz} Hz (--replay_hz 0 for as fast as possible)")
    try:
        module.main()
    finally:
        module.simulation_app.close()


if __name__ == "__main__":
    main()
