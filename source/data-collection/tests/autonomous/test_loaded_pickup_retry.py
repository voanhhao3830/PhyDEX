"""A colliding loaded start selects another grasp without resetting the condition."""
import ast
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest
import torch

from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.collection.correction import Evaluation, make_correction
from extdex_data_collection.autonomous.grasping.grasp_selection import discard_pickup, grasp_candidate_indices, grasp_pool_exhausted
from extdex_data_collection.autonomous.planning.motion import InvalidPickup, MotionFailure, validate_pickup_start
from extdex_data_collection.autonomous.recording.pickup_replay import PickupPrefix
from extdex_data_collection.autonomous.collection.scheduling import ConditionQueue, sample_condition, collection_finished
from extdex_data_collection.autonomous.planning.throw_optimizer import PlanningFailure
from extdex_data_collection.autonomous.runtime.profiling import stage
from extdex_data_collection.autonomous.runtime.planning_budget import planning_budget, PlanningBudgetExceeded, use_planning_budget


def method(filename, classname, name):
    """Load real collector control flow without initializing Isaac Sim."""
    path = Path(__file__).resolve().parents[2]/"extdex_data_collection/autonomous/collection"/filename
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == classname)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


def compile_method(node, **namespace):
    namespace.update(stage=stage, collection_finished=collection_finished, partial=partial,
                     planning_budget=planning_budget, PlanningBudgetExceeded=PlanningBudgetExceeded,
                     use_planning_budget=use_planning_budget,
                     grasp_pool_exhausted=grasp_pool_exhausted)
    namespace["__package__"] = "extdex_data_collection.autonomous.collection"
    namespace["__name__"] = "extdex_data_collection.autonomous.collection._collector_test"
    exec(compile(ast.Module(body=[node], type_ignores=[]), "collector", "exec"), namespace)
    return namespace[node.name]


def test_parallel_empty_cached_grasps_fail_without_redetection_or_ragged_metadata(tmp_path):
    metadata = {'graspgenx': {'poses': [torch.empty(0, 4, 4)], 'scores': [torch.empty(0)]}}
    cache = {'grasps': ([], np.eye(3), np.zeros(3)), 'detection_metadata': metadata}
    recorder = SimpleNamespace(episode=SimpleNamespace(data={'autonomous': {}}))
    session = SimpleNamespace(collector=SimpleNamespace(directory=tmp_path), cache=cache,
        config=SimpleNamespace(grasp_source='graspgenx', visualize_grasps=False), recorder=recorder,
        hold=lambda *args: iter(()),
        observe_grasps=lambda: pytest.fail('An empty filtered cache is a completed observation'))
    pickup = compile_method(method('parallel.py', 'ThrowSession', 'pickup'),
                            deepcopy=deepcopy, AttemptFailed=RuntimeError)
    with pytest.raises(RuntimeError, match='found no grasp'):
        list(pickup(session))
    assert grasp_pool_exhausted(cache)
    assert torch.stack(recorder.episode.data['autonomous']['graspgenx']['poses']).shape == (1, 0, 4, 4)


@pytest.mark.parametrize("filename,classname,name", [
    ("throwing.py", "ThrowingCollector", "attempt"),
    ("parallel.py", "ThrowSession", "rollout"),
])
@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("self_collision_opt", [False, True])
def test_loaded_start_checked_before_caching_or_throw_planning(filename, classname, name, resumed, invalid, cuda_graph, self_collision_opt):
    node = method(filename, classname, name)
    # Execute the complete pickup/replay and loaded-start setup, stopping before
    # the expensive throw optimizer. Production motion/recording are stubbed.
    stop = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == ("trajectory" if name == "attempt" else "robot"))
    node.body = node.body[:stop]
    events = []
    data = {"actions": [torch.zeros(8), torch.zeros(8)],
            "autonomous": {"phase": [torch.tensor(0), torch.tensor(4)], "grasp_index": torch.tensor(0)}}
    episode = SimpleNamespace(data=data, add=lambda *args: None)
    recorder = SimpleNamespace(step=24, episode=episode)
    cache = {"initial": SimpleNamespace(record_initial=lambda *args: None)}
    if resumed:
        cache.update(pickup_prefix=PickupPrefix.capture(episode, 0), grasp_metadata={}, warm_start=None)
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(1, 3)))
    ctx = SimpleNamespace(spec=SimpleNamespace(radius=.05),
        progress=SimpleNamespace(lifted=[True], detached=[False]),
        object=SimpleNamespace(root_physx_view=SimpleNamespace(get_masses=lambda: torch.ones(1, 1))))

    expected_self_collision_opt = self_collision_opt

    class Planner:
        def __init__(self, *args, use_cuda_graph=False, self_collision_opt=True):
            assert use_cuda_graph == cuda_graph
            assert self_collision_opt == expected_self_collision_opt
            self.attached = False

        def attach_payload(self, *args):
            self.attached = True

        def validate(self, positions):
            assert self.attached
            assert positions.shape == (1, 6)
            if not resumed:
                assert "pickup_prefix" not in cache
            events.append("validate")
            if invalid:
                raise MotionFailure("link2/payload at -35.8 mm")

    session = SimpleNamespace(condition_cache=cache, cache=cache, resumed=resumed,
        config=SimpleNamespace(seed=0, grasp_source="graspgenx", motion_source="curobo", use_preparation=False,
                               capture_profile="full", curobo_cuda_graph=cuda_graph,
                               curobo_self_collision_opt=self_collision_opt),
        env=SimpleNamespace(step_dt=1/240, device="cpu", cfg=SimpleNamespace(criteria=SimpleNamespace(containment_s=.5)),
                            scene=SimpleNamespace(env_origins=torch.zeros(1, 3))),
        ctx=ctx, robot=robot, recorder=recorder, interval=24, env_id=0, attempt_id=1,
        collector=SimpleNamespace(robot=robot, directory=Path("/tmp"),
            motion_planner=lambda *args: Planner(use_cuda_graph=cuda_graph, self_collision_opt=self_collision_opt)),
        q=lambda: torch.zeros(6), model=lambda: None,
        measure_payload=lambda model: (None, torch.zeros(3), torch.zeros(3)),
        reset_pickup=lambda *args: 0., pickup=lambda *args: iter(()),
        action=lambda *args: torch.zeros(8), step=lambda *args: iter(()),
        throw_target=lambda *args: torch.zeros(3), make_throw_planner=lambda *args: None)
    from extdex_data_collection.autonomous.objects.payload import payload_mass
    call = compile_method(node, torch=torch, np=np, deepcopy=deepcopy, PickupPrefix=PickupPrefix, payload_mass=payload_mass,
        MotionPlanner=Planner, validate_pickup_start=validate_pickup_start,
        AttemptRecorder=lambda *args, **kwargs: recorder, LandingRest=lambda *args: None, AttemptFailed=RuntimeError)

    def run():
        if name == "attempt":
            call(session, {}, 0, 1, np.zeros(2), None, .05, Path("/tmp"))
        else:
            list(call(session))

    if invalid:
        with pytest.raises(InvalidPickup, match="link2/payload"):
            run()
        assert "pickup_prefix" not in cache or resumed
    else:
        run()
        assert "pickup_prefix" in cache
    assert events


def test_discard_preserves_scene_and_candidate_order():
    cache = {"initial": object(), "grasps": object()}
    assert next(grasp_candidate_indices(cache, 4, 7)) == 0
    retained = cache.copy()
    cache.update(pickup_prefix=object(), grasp_metadata={}, warm_start=np.ones(14))
    discard_pickup(cache)
    assert cache.keys() == retained.keys()
    assert all(cache[key] is value for key, value in retained.items())
    assert next(grasp_candidate_indices(cache, 4, 7)) != 0


@pytest.mark.parametrize("filename,classname,name", [
    ("throwing.py", "ThrowingCollector", "attempt"),
    ("parallel.py", "ThrowSession", "rollout"),
])
@pytest.mark.parametrize("step_failed", [False, True])
def test_failed_pickup_replay_requires_a_new_grasp(filename, classname, name, step_failed):
    node = method(filename, classname, name)
    if name == "attempt":
        branch = next(n for n in node.body if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "not resumed")
        node.body = branch.orelse
    else:
        node.body = node.body[:2]  # replay followed by physical grasp verification
    node.args = ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                              kwonlyargs=[], kw_defaults=[], defaults=[])
    prefix = SimpleNamespace(phases=[4], record=lambda *args, **kwargs: None,
                             commands=lambda device: [(torch.zeros(7), 4)])
    cache = {"pickup_prefix": prefix, "grasp_metadata": {}}

    def step(*args):
        if step_failed:
            raise RuntimeError("Task reported failed during replay")
        return iter(())

    session = SimpleNamespace(resumed=True, condition_cache=cache, cache=cache,
        recorder=SimpleNamespace(episode=SimpleNamespace(data={"autonomous": {}})),
        env=SimpleNamespace(device="cpu"), env_id=0,
        ctx=SimpleNamespace(progress=SimpleNamespace(lifted=[False], detached=[False])),
        q=lambda: torch.zeros(6), action=lambda *args: torch.zeros(7), step=step)
    call = compile_method(ast.fix_missing_locations(node), deepcopy=deepcopy,
                          AttemptFailed=RuntimeError, InvalidPickup=InvalidPickup)
    with pytest.raises(InvalidPickup, match="Replayed pickup"):
        if name == "attempt":
            call(session)
        else:
            list(call(session))


@pytest.mark.parametrize("filename,classname,method_name", [
    ("throwing.py", "ThrowingCollector", "attempt"),
    ("parallel.py", "ThrowSession", "rollout"),
])
@pytest.mark.parametrize("all_invalid", [False, True])
@pytest.mark.parametrize('refine_catalog', [False, True])
@pytest.mark.parametrize('bank_only', [False, True])
def test_throw_collision_rejection_backtracks_or_reselects_grasp(filename, classname, method_name, all_invalid, refine_catalog, bank_only):
    from extdex_data_collection.autonomous.planning.trajectory import backtracked_offsets
    node = method(filename, classname, method_name)
    start = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "trajectory")
    # Exercise the actual candidate loop up to the post-search failure check.
    body = node.body[start:start+3]
    requested = []
    refine_catalog = refine_catalog and filename == 'throwing.py'
    bank_only = bank_only and filename == 'throwing.py'
    refine_enabled = refine_catalog and not bank_only

    def plan(**kwargs):
        requested.append(float(kwargs["opening_position"][0]))
        position = kwargs['opening_position']
        if refine_enabled and len(requested) > 1 and not all_invalid:
            position = np.zeros(2)
        return SimpleNamespace(position=position, parameters=np.zeros(14))

    def validate(position):
        if all_invalid or position[0] > .06:
            raise MotionFailure("self collision")

    session = SimpleNamespace(q=lambda: np.zeros(6), joint_velocity=lambda: np.zeros(6),
        bank_policy=None, attempt_optimizer_calls=0,
        config=SimpleNamespace(use_collision_constraint=False, throw_bank_fallback=False),
        env=SimpleNamespace(cfg=SimpleNamespace(target_goal={} if refine_catalog else None)),
        robot=SimpleNamespace(data=SimpleNamespace(joint_vel=np.zeros((1, 6)))), ids=list(range(6)),
        throw_target=lambda root, offset: offset, condition_cache={"warm_start": None},
        hole_goal=lambda *args: None,
        target_offset=np.array([.2, 0.]), previous_offset=np.zeros(2), release_delay=.05,
        ctx=None)
    def unexpected_optimizer(**kwargs):
        raise AssertionError('Bank-only collection must not run online optimization')
    if bank_only:
        session.bank_policy = SimpleNamespace(plan=lambda optimizer, motion, inputs: plan(**inputs))
    namespace = dict(self=session, optimizer=SimpleNamespace(plan=unexpected_optimizer if bank_only else plan),
        planner=SimpleNamespace(validate=validate, collision_geometry=object()), root=None, point=None, mass=.2,
        replace=lambda value, **kwargs: value,
        target_offset=session.target_offset, previous_offset=session.previous_offset, release_delay=.05,
        np=np, backtracked_offsets=backtracked_offsets, PlanningFailure=PlanningFailure,
        MotionFailure=MotionFailure, InvalidPickup=InvalidPickup,
        TargetMotion=SimpleNamespace(snapshot=lambda *args: None),
        task_aperture=lambda *args: None, task_dart=lambda *args: None)
    code = compile(ast.Module(body=body, type_ignores=[]), filename, "exec")
    if all_invalid:
        with pytest.raises(InvalidPickup, match="after aim backtracking"):
            exec(code, namespace)
        np.testing.assert_allclose(requested, [.2,.2,.1,.1,.05,.05] if refine_enabled else [.2,.1,.05])
    else:
        exec(code, namespace)
        np.testing.assert_allclose(requested, [.2,.2] if refine_enabled else [.2,.1,.05])
        np.testing.assert_allclose(session.adopted_offset, [.2 if refine_enabled else .05, 0.])


@pytest.mark.parametrize("failure", [InvalidPickup, MotionFailure, ValueError])
def test_parallel_invalid_start_discards_cache_but_other_failures_do_not(failure):
    node = method("parallel.py", "ThrowSession", "advance")
    cache = {"pickup_prefix": object(), "initial": object()}

    def rollout():
        raise failure("rejected")
        yield

    session = SimpleNamespace(finished=False, generator=rollout(), cache=cache, reselect_grasp=False,
                              planning_budget=None)
    advance = compile_method(node, InvalidPickup=InvalidPickup, discard_pickup=discard_pickup,
                             AttemptFailed=RuntimeError, MotionFailure=MotionFailure, PlanningFailure=PlanningFailure)
    if failure is ValueError:
        with pytest.raises(ValueError):
            advance(session)
    else:
        assert advance(session) is None
        assert session.finished
    assert session.reselect_grasp == (failure is InvalidPickup)
    assert ("pickup_prefix" in cache) == (failure is not InvalidPickup)
    assert "initial" in cache


@pytest.mark.parametrize("all_invalid", [False, True])
@pytest.mark.parametrize("correction_method", ["proportional", "dfols"])
def test_single_collector_reselects_resets_correction_and_respects_budget(tmp_path, all_invalid, correction_method):
    config = CollectionConfig(output_dir=str(tmp_path/"run"), num_episodes=1,
                              max_attempts=5 if correction_method == "dfols" else 3,
                              correction_method=correction_method)
    calls, saved, summaries = [], [], []
    checkpoint = object()
    collector = SimpleNamespace(config=config, env=SimpleNamespace(cfg=SimpleNamespace(scene=SimpleNamespace(
        manipulated_object=SimpleNamespace(init_state=SimpleNamespace(pos=(0, 0, 0)))))),
        ctx=SimpleNamespace(success=[False], spec=SimpleNamespace(radius=.05),
            destination_volume=lambda: (torch.zeros(3), torch.ones(3))),
        _summary=lambda directory, results, *args: summaries.append(deepcopy(results)),
        measured_release_delay=None, release_state=None, bank_policy=None, attempt_optimizer_calls=0,
        release_target=torch.tensor([0., 0., .55]), release_target_motion=None)

    def attempt(condition, index, attempt_id, offset, previous, delay, directory):
        collector.recorder = SimpleNamespace(finish=lambda success: success,
                                            episode=SimpleNamespace(add=lambda *args: None, data={}))
        collector.release_state = None
        cache = collector.condition_cache
        calls.append((offset.copy(), previous))
        if attempt_id == 0:
            cache["initial"] = checkpoint
            next(grasp_candidate_indices(cache, 10, 7))
            cache.update(pickup_prefix=object(), grasp_metadata={}, warm_start=np.ones(14))
            if not all_invalid:
                # Produce an ordinary miss, then reject the replayed starting pose.
                collector.release_state = torch.tensor([0., 0., 1., 1., 0., 0., 0., 1., 0., 0., 0., 0., 0.])
                return
        if attempt_id == 2 or (all_invalid and attempt_id > 0):
            assert cache["initial"] is checkpoint
            assert "pickup_prefix" not in cache and "warm_start" not in cache
            assert next(grasp_candidate_indices(cache, 10, 7)) != 0
            np.testing.assert_array_equal(offset, [0., 0.])
            assert previous is None
            if not all_invalid:
                collector.ctx.success[0] = True
                return
        raise InvalidPickup("Loaded pickup pose is invalid")

    collector.attempt = attempt
    writer = SimpleNamespace(count=0, flush=lambda: None, close=lambda: None)
    def save_episode(value):
        saved.append(value)
        writer.count += 1
    writer.write_episode = save_episode
    run = compile_method(method("throwing.py", "ThrowingCollector", "run"),
        Path=Path, json=json, time=time, np=np, sample_condition=sample_condition,
        make_correction=make_correction, Evaluation=Evaluation, InvalidPickup=InvalidPickup,
        discard_pickup=discard_pickup, AttemptFailed=RuntimeError, MotionFailure=MotionFailure,
        PlanningFailure=PlanningFailure, create_writer=lambda *args: writer)
    assert run(collector) == (not all_invalid)
    assert len(calls) == (config.max_attempts if all_invalid else 3)
    assert saved == ([False]*config.max_attempts if all_invalid else [False, False, True])
    if not all_invalid:
        assert np.linalg.norm(calls[1][0]) > 0
        assert [r["reselect_grasp"] for r in summaries[-1]] == [False, True, False]


def test_parallel_new_grasp_resets_aim_without_resetting_attempt_budget():
    queue = ConditionQueue(CollectionConfig(num_episodes=1, max_attempts=3), (0, 0, 0))
    item = queue.take()
    queue.retire(item, {"success": False, "target_offset": [0., 0.], "opening_error_xy": [.2, -.4]})
    item = queue.take()
    assert np.linalg.norm(item["offset"]) > 0
    queue.retire(item, {"success": False, "target_offset": item["offset"],
                        "opening_error_xy": None, "reselect_grasp": True})
    retry = queue.take()
    np.testing.assert_array_equal(retry["offset"], [0., 0.])
    assert retry["previous_offset"] is None and retry["attempt_id"] == 2
    assert retry["condition"] is item["condition"]
    assert retry["release_delay"] == item["release_delay"]
    queue.retire(retry, {"success": False, "target_offset": [0., 0.],
                         "opening_error_xy": None, "reselect_grasp": True})
    assert queue.take() is None


@pytest.mark.parametrize("outcome", ["planning_failure", "pickup_failure", "throw_miss"])
def test_single_collector_ends_exhausted_pool_but_keeps_throw_corrections(tmp_path, outcome):
    config = CollectionConfig(output_dir=str(tmp_path / "run"), num_episodes=1, max_attempts=5)
    calls, saved, summaries = [], [], []
    collector = SimpleNamespace(config=config,
        bank_policy=None, attempt_optimizer_calls=0,
        env=SimpleNamespace(cfg=SimpleNamespace(scene=SimpleNamespace(
            manipulated_object=SimpleNamespace(init_state=SimpleNamespace(pos=(0, 0, 0)))))),
        ctx=SimpleNamespace(success=[False]), measured_release_delay=None, release_state=None,
        _summary=lambda directory, results, *args: summaries.append(deepcopy(results)))

    def attempt(condition, index, attempt_id, offset, previous, delay, directory):
        calls.append(attempt_id)
        collector.recorder = SimpleNamespace(finish=lambda success: success, episode=SimpleNamespace(data={}))
        if attempt_id == 0:
            assert list(grasp_candidate_indices(collector.condition_cache, 1, 7)) == [0]
            if outcome == "throw_miss":
                collector.condition_cache["pickup_prefix"] = object()
                return
            if outcome == "planning_failure":
                raise MotionFailure("No feasible pickup")
            raise RuntimeError("Task did not verify a lifted bilateral grasp")
        assert "pickup_prefix" in collector.condition_cache
        collector.ctx.success[0] = True

    collector.attempt = attempt
    writer = SimpleNamespace(count=0, flush=lambda: None, close=lambda: None)
    def save(value):
        saved.append(value)
        writer.count += 1
    writer.write_episode = save
    run = compile_method(method("throwing.py", "ThrowingCollector", "run"),
        Path=Path, json=json, time=time, np=np, sample_condition=sample_condition,
        make_correction=make_correction, Evaluation=Evaluation, InvalidPickup=InvalidPickup,
        discard_pickup=discard_pickup, AttemptFailed=RuntimeError, MotionFailure=MotionFailure,
        PlanningFailure=PlanningFailure, create_writer=lambda *args: writer)
    succeeds = outcome == "throw_miss"
    assert run(collector) == succeeds
    assert calls == ([0, 1] if succeeds else [0])
    assert saved == ([False, True] if succeeds else [False])
    assert summaries[-1][0]["grasp_pool_exhausted"] == (not succeeds)


def test_parallel_queue_stops_exhausted_condition_and_advances_to_next():
    queue = ConditionQueue(CollectionConfig(num_episodes=2, max_attempts=5), (0, 0, 0))
    item = queue.take()
    queue.retire(item, {"success": False, "grasp_pool_exhausted": True})
    assert queue.take(condition_id=item["condition_id"]) is None
    assert queue.take()["condition_id"] == 1


@pytest.mark.parametrize('improved', [False, True])
def test_pickup_failure_requests_grasp_reselection_only_when_enabled(improved):
    node = method('throwing.py', 'ThrowingCollector', 'attempt')
    branch = next(n for n in node.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'not resumed')
    node.body = branch.body[:1]
    node.args = ast.arguments(posonlyargs=[], args=[ast.arg(arg='self')], kwonlyargs=[], kw_defaults=[], defaults=[])
    def fail(*args):
        raise MotionFailure('world collision')
    session = SimpleNamespace(config=SimpleNamespace(pickup_reliability=improved), pickup=fail)
    call = compile_method(ast.fix_missing_locations(node), directory=Path('/tmp'), attempt=0,
                          AttemptFailed=RuntimeError, MotionFailure=MotionFailure,
                          PlanningFailure=PlanningFailure, InvalidPickup=InvalidPickup)
    with pytest.raises(InvalidPickup if improved else MotionFailure, match='world collision'):
        call(session)


def test_preparation_retry_rebuilds_native_planner_and_reattaches_payload():
    node = method('throwing.py', 'ThrowingCollector', 'attempt')
    loop = next(n for n in ast.walk(node) if isinstance(n, ast.For)
                and ast.unparse(n.iter) == 'PREPARATION_ANCHORS')
    events = []

    class Planner:
        def __init__(self, *args):
            self.fresh = True
            events.append('rebuild')

        def attach_payload(self, center, radius):
            assert center == [0., 0., 0.] and radius == .05
            events.append('attach')

        def validate(self, q):
            events.append('validate')

        def plan_joints(self, q, goal):
            if not self.fresh:
                events.append('reject')
                raise MotionFailure('native collision rejection')
            events.append('success')
            return torch.zeros(2, 6)

    planner = Planner()
    planner.fresh = False
    events.clear()
    prepared = SimpleNamespace(position=torch.zeros(2, 6), parameters=np.ones(14))
    optimizer = SimpleNamespace(plan=lambda **kw: prepared, collision_geometry=object())
    session = SimpleNamespace(config=SimpleNamespace(motion_source='curobo', use_collision_constraint=False),
        attempt_optimizer_calls=0,
        q=lambda: torch.zeros(6), robot=None, ctx=SimpleNamespace(spec=SimpleNamespace(radius=.05)),
        env=SimpleNamespace(step_dt=1/240), hole_goal=lambda *args: None)
    namespace = dict(self=session, planner=planner, builder=Planner, model=None,
        directory=Path('/tmp'), payload_center=torch.zeros(3), optimizer=optimizer,
        preparation_seed=None, PREPARATION_ANCHORS=(1., 2.), torch=torch, point=None, mass=1.,
        target=None, root=None, release_delay=.05, MotionFailure=MotionFailure,
        validate_pickup_start=validate_pickup_start,
        TargetMotion=SimpleNamespace(snapshot=lambda *args: None))
    exec(compile(ast.Module(body=[loop], type_ignores=[]), 'preparation_retry', 'exec'), namespace)
    assert events == ['reject', 'rebuild', 'attach', 'validate', 'success']
    assert namespace['planner'] is not planner
    assert optimizer.collision_geometry is None
