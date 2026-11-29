"""Both collectors retry empty detections but retain usable grasp candidates."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from extdex_data_collection.autonomous.runtime.profiling import stage

import numpy as np
import torch

from extdex_data_collection.autonomous.planning.motion import MotionFailure
from extdex_data_collection.autonomous.planning.throw_optimizer import PlanningFailure
from extdex_data_collection.autonomous.grasping.grasp_selection import grasp_candidate_indices, motion_candidates


@pytest.mark.parametrize("filename, classname", [("throwing.py", "ThrowingCollector"),
                                               ("parallel.py", "ThrowSession")])
def test_empty_grasp_cache_is_reobserved_before_motion_planning(filename, classname):
    source = Path(__file__).resolve().parents[2] / "extdex_data_collection/autonomous/collection" / filename
    cls = next(node for node in ast.parse(source.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == classname)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "pickup")
    # Execute actual pickup/detection code, stopping before simulator-dependent planning.
    cutoff = next(index for index, node in enumerate(method.body)
                  if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id == "builder")
    method.body = method.body[:cutoff]
    namespace = dict(stage=stage, deepcopy=deepcopy, AttemptFailed=RuntimeError, record_grasp_detection=lambda *args: None)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    observations = []
    def observe():
        observations.append(True)
        return ([] if len(observations) == 1 else [object()], None, None)
    config = SimpleNamespace(grasp_source="graspgenx")
    cache = {}
    session = SimpleNamespace(config=config, condition_cache=cache, cache=cache,
        q=lambda: None, action=lambda *args: None, hold=lambda *args: iter(()),
        observe_grasps=observe, detector=None,
        collector=SimpleNamespace(directory=Path("/tmp"), detector=None),
        recorder=SimpleNamespace(episode=SimpleNamespace(data={"autonomous": {}})))
    def pickup():
        if filename == "parallel.py":
            list(namespace["pickup"](session))
        else:
            namespace["pickup"](session, Path("/tmp"), 0)
    with pytest.raises(RuntimeError, match="found no grasp"):
        pickup()
    pickup()
    pickup()
    assert len(observations) == 2  # Empty retried once; successful detection reused.


@pytest.fixture(params=[("throwing.py", "ThrowingCollector"), ("parallel.py", "ThrowSession")])
def pickup_harness(request):
    """Run production candidate selection and execution dispatch without Isaac Sim."""
    filename, classname = request.param
    source = Path(__file__).resolve().parents[2] / "extdex_data_collection/autonomous/collection" / filename
    cls = next(node for node in ast.parse(source.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == classname)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "pickup")
    # Stop before payload measurement, after pregrasp/approach execution and closing.
    cutoff = next(index for index, node in enumerate(method.body)
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "model"
                          for target in ast.walk(node.targets[0])))
    method.body = method.body[:cutoff]
    grasps = [SimpleNamespace(position=np.array([0., float(i), 0.]), rotation=np.eye(3),
                              width=.05, score=.9) for i in range(3)]
    values, executed = {}, []
    session = SimpleNamespace(
        config=SimpleNamespace(grasp_source="graspgenx", motion_source="ik", visualize_grasps=False,
                               lift_height=.2),
        condition_cache={"grasps": (grasps, np.eye(3), np.zeros(3))}, detector=None,
        q=lambda: torch.zeros(6), action=lambda *args: None, hold=lambda *args: None,
        model=lambda: None, robot=None, env=SimpleNamespace(step_dt=1/240),
        ctx=SimpleNamespace(grasp_to_wrist_rotation=np.eye(3), tcp_offset=np.zeros(3)),
        recorder=SimpleNamespace(episode=SimpleNamespace(add=values.__setitem__, seed=7,
                                                         data={"autonomous": {}})),
        execute_path=lambda positions, closed, phase: executed.append((positions, phase)))
    session.cache = session.condition_cache
    session.cache["detection_metadata"] = {}
    session.collector = SimpleNamespace(directory=Path("/tmp"), robot=None, detector=None)
    session.env_id = 0
    if filename == "parallel.py":
        session.hold = lambda *args: iter(())
        def execute_path(positions, closed, phase):
            executed.append((positions, phase))
            return iter(())
        session.execute_path = execute_path
    def run(plan=None, attempt=0, factory=None):
        namespace = dict(
            stage=stage, deepcopy=deepcopy, torch=torch, AttemptFailed=RuntimeError,
            MotionFailure=MotionFailure, PlanningFailure=PlanningFailure,
            grasp_candidate_indices=grasp_candidate_indices, motion_candidates=motion_candidates,
            record_grasp_detection=lambda *args: None,
            grasp_wrist_pose=lambda grasp, *args: (grasp.position, grasp.rotation),
            IKMotion=factory or (lambda *args: SimpleNamespace(plan=plan)))
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        if filename == "parallel.py":
            session.attempt_id = attempt
            list(namespace["pickup"](session))
        else:
            namespace["pickup"](session, Path("/tmp"), attempt)
    return run, session, values, executed


@pytest.mark.parametrize("failure", [PlanningFailure, MotionFailure])
@pytest.mark.parametrize("stage", ["pregrasp", "final approach", "lift preview"])
def test_rejected_candidate_tries_next_before_executing(pickup_harness, capsys, failure, stage):
    run, session, values, executed = pickup_harness
    order = list(grasp_candidate_indices({}, 3, session.recorder.episode.seed))
    rejected, accepted = order[:2]
    calls = []
    def plan(q, position, rotation):
        candidate = int(position[1])
        phase = "pregrasp" if position[0] < 0 else ("lift preview" if position[2] > 0 else "final approach")
        calls.append((candidate, phase))
        if candidate == rejected and phase == stage:
            raise failure("unreachable pose")
        return torch.full((2, 6), float(candidate))
    run(plan, attempt=1)
    stages = ["pregrasp", "final approach", "lift preview"]
    assert calls == ([(rejected, phase) for phase in stages[:stages.index(stage)+1]]
                     + [(accepted, phase) for phase in stages])
    assert [phase for _, phase in executed] == [1, 2]
    assert all(torch.all(positions == accepted) for positions, _ in executed)
    assert values["autonomous/grasp_position"][1] == accepted
    assert values["autonomous/grasp_index"] == accepted
    log = capsys.readouterr().out
    assert f"Rejected grasp {rejected+1}/3" in log
    assert "unreachable pose" in log


def test_all_ik_candidates_rejected_without_moving_robot(pickup_harness):
    run, session, _, executed = pickup_harness
    calls = []
    def plan(q, position, rotation):
        calls.append(int(position[1]))
        raise PlanningFailure("unreachable pose")
    with pytest.raises(RuntimeError, match="No graspgenx candidate has a feasible pickup: unreachable pose"):
        run(plan, attempt=2)
    assert calls == list(grasp_candidate_indices({}, 3, session.recorder.episode.seed))
    assert not executed


def test_success_ranking_drives_both_collectors_and_keeps_fallbacks(pickup_harness):
    run, session, values, executed = pickup_harness
    session.condition_cache['grasp_order'] = [2, 0, 1]
    tried = []

    def plan(q, position, rotation):
        candidate = int(position[1])
        if position[0] < 0:
            tried.append(candidate)
        if candidate != 1:
            raise MotionFailure('candidate collision')
        return torch.full((2, 6), float(candidate))

    run(plan)
    assert tried == [2, 0, 1]
    assert int(values['autonomous/grasp_index']) == 1
    assert [phase for _, phase in executed] == [1, 2]


def test_rejected_ik_does_not_poison_next_candidate(pickup_harness):
    run, _, values, executed = pickup_harness
    instances = []

    class StatefulPlanner:
        def __init__(self, *args):
            self.rejected = False
            instances.append(self)

        def plan(self, q, position, rotation):
            candidate = int(position[1])
            if candidate == 0:
                self.rejected = True
            if self.rejected:
                raise MotionFailure("cached failed query")
            return torch.full((2, 6), float(candidate))

    run(factory=StatefulPlanner)
    assert len(instances) == 2
    assert int(values["autonomous/grasp_index"]) != 0
    assert [phase for _, phase in executed] == [1, 2]


def test_random_pool_survives_retries_and_stays_exhausted():
    cache = {}
    first = next(grasp_candidate_indices(cache, 10, 37))
    assert first == 0  # Preserve the best-scoring initial choice.
    remaining = list(grasp_candidate_indices(cache, 10, 37))
    order = [first, *remaining]
    assert sorted(order) == list(range(10))
    assert order != list(range(10))
    assert order == list(grasp_candidate_indices({}, 10, 37))
    assert order != list(grasp_candidate_indices({}, 10, 38))
    second_round = list(grasp_candidate_indices(cache, 10, 37))
    assert second_round == []
    assert list(grasp_candidate_indices(cache, 10, 37)) == []


def test_single_grasp_is_not_retried_in_the_same_pool():
    cache = {}
    assert list(grasp_candidate_indices(cache, 1, 0)) == [0]
    assert list(grasp_candidate_indices(cache, 1, 0)) == []
    assert list(grasp_candidate_indices({}, 0, 0)) == []


def test_unexpected_planner_error_is_not_swallowed(pickup_harness):
    run, _, _, executed = pickup_harness
    def plan(*args):
        raise ValueError("invalid planner input")
    with pytest.raises(ValueError, match="invalid planner input"):
        run(plan)
    assert not executed
