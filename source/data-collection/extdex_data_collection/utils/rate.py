# Copyright (c) 2026
# SPDX-License-Identifier: Apache-2.0

"""Loop pacing.

Standard library only: importable before the simulator app exists.
"""

from __future__ import annotations

import time


class RateLimiter:
    """Enforce a stepping rate, rendering the simulator while waiting.

    The same class ``record_demos.py`` uses. Rendering inside the wait is the point: the app stays
    responsive and keyboard events keep arriving between environment steps.

    Note on how fast things *feel*: one environment step advances a fixed slice of simulated time
    (``decimation * sim.dt``, 33 ms for the lift-book task), so the ratio of simulated to
    wall-clock time is just the loop rate times that slice. At 30 Hz that is real time - but only
    if the machine keeps up. It cannot be *made* to keep up here: this only stops the loop running
    faster than asked, never slower. A room-sized scene with three cameras measured 7.3 steps/s on
    a Quadro RTX 8000, which is a quarter of real time however this is configured. ``--no_cameras``
    is the lever that matters.
    """

    def __init__(self, hz: int):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.033, self.sleep_duration)

    def sleep(self, env) -> None:
        """Wait out the rest of this step's budget, rendering ``env`` meanwhile."""
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration

        # detect time jumping forwards (e.g. loop is too slow)
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration
