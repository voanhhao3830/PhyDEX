"""Wall-clock stage timings without adding CUDA synchronization to collection."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import time


_active = ContextVar("collection_timings", default=None)


class StageTimings:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.totals = defaultdict(lambda: {"calls": 0, "inclusive_s": 0., "exclusive_s": 0.})
        self.stack = []

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)

    @contextmanager
    def measure(self, name):
        entry = [self.clock(), 0.]
        self.stack.append(entry)
        try:
            yield
        finally:
            elapsed = self.clock() - entry[0]
            self.stack.pop()
            if self.stack:
                self.stack[-1][1] += elapsed
            total = self.totals[name]
            total["calls"] += 1
            total["inclusive_s"] += elapsed
            total["exclusive_s"] += elapsed - entry[1]

    def report(self):
        return {name: dict(values) for name, values in sorted(self.totals.items())}


@contextmanager
def measure(name):
    from .planning_budget import measure_planning
    with measure_planning(name):
        profile = _active.get()
        if profile is None:
            yield
        else:
            with profile.measure(name):
                yield


def stage(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with measure(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def timing_report():
    profile = _active.get()
    return profile.report() if profile is not None else {}
