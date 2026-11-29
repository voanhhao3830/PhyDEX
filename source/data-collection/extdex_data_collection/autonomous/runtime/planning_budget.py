"""Cooperative per-attempt planning budget; never interrupts a CUDA operation."""
from contextlib import contextmanager
from contextvars import ContextVar
import time


class PlanningBudgetExceeded(RuntimeError):
    pass


_active = ContextVar('planning_budget', default=None)
PLANNING_STAGES = {'motion_planner_setup', 'motion_plan', 'curobo_solver',
                   'curobo_validation', 'throw_optimization'}


class PlanningBudget:
    def __init__(self, seconds, clock=time.monotonic):
        self.seconds, self.clock = seconds, clock
        self.spent = 0.
        self.depth = 0

    def check(self):
        if self.spent >= self.seconds:
            raise PlanningBudgetExceeded(
                f'Planning budget exhausted: {self.spent:.1f}s used, {self.seconds:g}s limit')

    @contextmanager
    def measure(self):
        outer = self.depth == 0
        if outer:
            self.check()
        started = self.clock()
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            if outer:
                self.spent += self.clock() - started
        # Preserve exceptions raised by the operation; check before the next call.
        if outer:
            self.check()


@contextmanager
def use_planning_budget(budget):
    """Bind an existing budget for one generator advance, without leaking to peers."""
    token = _active.set(budget)
    try:
        yield budget
    finally:
        _active.reset(token)


@contextmanager
def planning_budget(seconds):
    with use_planning_budget(PlanningBudget(seconds) if seconds else None) as budget:
        yield budget


@contextmanager
def measure_planning(name):
    budget = _active.get()
    if budget is None or name not in PLANNING_STAGES:
        yield
    else:
        with budget.measure():
            yield
