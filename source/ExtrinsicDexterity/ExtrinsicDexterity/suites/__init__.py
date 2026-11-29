# SPDX-License-Identifier: BSD-3-Clause
"""Nine public throwing tasks, backed by shared simulator implementations.

Old Gym IDs are retained for saved scene and dataset compatibility. The public
folder names describe object families and destinations, not physical effects.
"""
from importlib import import_module as _import_module
import json as _json
from pathlib import Path as _Path

_SUITES_DIR = _Path(__file__).parent
TASK_SPECS = {
    spec["name"]: spec
    for path in sorted(_SUITES_DIR.glob("*/*/task.json"))
    for spec in [_json.loads(path.read_text())]
}
for _module in sorted({spec["registration_module"] for spec in TASK_SPECS.values()}):
    _import_module(f"{__name__}.{_module}")
