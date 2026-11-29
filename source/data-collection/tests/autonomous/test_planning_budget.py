import pytest
from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.runtime.planning_budget import (
    PlanningBudget, PlanningBudgetExceeded, planning_budget, use_planning_budget)
from extdex_data_collection.autonomous.runtime.profiling import measure, StageTimings


def test_budget_counts_nested_planning_once_and_stops_next_operation():
    now = [0.]
    b = PlanningBudget(10, clock=lambda: now[0])
    with b.measure():
        now[0] = 2
        with b.measure():
            now[0] = 6
    assert b.spent == 6
    now[0] = 100  # Physics or recording outside planning consumes no budget.
    with pytest.raises(PlanningBudgetExceeded):
        with b.measure():
            now[0] = 105
    assert b.spent == 11
    entered = []
    with pytest.raises(PlanningBudgetExceeded):
        with b.measure():
            entered.append(True)
    assert not entered


def test_budget_preserves_fatal_errors_and_restores_context():
    with planning_budget(10) as b:
        now = [0.]
        b.clock = lambda: now[0]
        with pytest.raises(ValueError, match='fatal'):
            with measure('motion_plan'):
                now[0] = 12
                raise ValueError('fatal')
        with pytest.raises(PlanningBudgetExceeded):
            with measure('motion_planner_setup'):
                pass
    with measure('motion_plan'):
        pass


def test_profiled_budget_excludes_simulation_and_resets_each_attempt():
    for _ in range(2):
        with planning_budget(10) as b, StageTimings().activate():
            now = [0.]
            b.clock = lambda: now[0]
            with measure('simulation_step'):
                now[0] += 100
            with measure('throw_optimization'):
                now[0] += 9
            assert b.spent == 9
            with pytest.raises(PlanningBudgetExceeded):
                with measure('motion_plan'):
                    now[0] += 2
    with planning_budget(0) as b:
        assert b is None


def test_interleaved_sessions_keep_separate_planning_budgets():
    now = [0.]
    budgets = [PlanningBudget(10, clock=lambda: now[0]) for _ in range(2)]
    for index, seconds in [(0, 4), (1, 7), (0, 3)]:
        with use_planning_budget(budgets[index]), measure('motion_plan'):
            now[0] += seconds
        with measure('motion_plan'):  # Outside the resumed session.
            now[0] += 100
    assert [b.spent for b in budgets] == [7, 7]
    with pytest.raises(PlanningBudgetExceeded):
        with use_planning_budget(budgets[0]), measure('motion_plan'):
            now[0] += 4
    with use_planning_budget(budgets[1]), measure('motion_plan'):
        now[0] += 1
    assert budgets[1].spent == 8


@pytest.mark.parametrize('seconds', [-1, float('nan'), float('inf')])
def test_budget_config_rejects_invalid_limits(seconds):
    with pytest.raises(ValueError, match='planning_budget_s'):
        CollectionConfig(planning_budget_s=seconds)
