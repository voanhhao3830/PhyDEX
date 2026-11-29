from types import SimpleNamespace
import pytest
import torch
from test_payload_dynamics import articulated_model
from extdex_data_collection.autonomous.planning.batched_grasp import solve_batch, checked_joint_path
from extdex_data_collection.autonomous.planning.motion import MotionFailure


def test_batched_ik_hits_feasible_wrist_poses_and_rejects_out_of_reach():
    model=articulated_model()
    goals=torch.tensor([[.3,-.5,.7,-.2,.4,.1],[-.2,.4,-.5,.3,.2,-.2]],dtype=torch.float64)
    positions,rotations=model.forward(goals)
    starts=goals+.15
    limits=goals.new_tensor([[-3.,3.]]*6)
    result,valid=solve_batch(model,starts,positions,rotations,limits)
    assert valid.all()
    p,r=model.forward(result)
    torch.testing.assert_close(p,positions,atol=.003,rtol=0)
    torch.testing.assert_close(r,rotations,atol=.03,rtol=0)
    positions[1]=positions.new_tensor([100.,0.,0.])
    _,valid=solve_batch(model,starts,positions,rotations,limits)
    assert valid.tolist()==[True,False]


def test_fast_joint_path_is_speed_limited_and_collision_rejection_is_not_ignored():
    start=torch.zeros(6,dtype=torch.float64); goal=start.clone();goal[0]=1.2
    checked=[]
    path=checked_joint_path(SimpleNamespace(validate=lambda p:checked.append(p.clone())),start,goal,1/240)
    torch.testing.assert_close(path[-1],goal)
    assert float((checked[0].diff(dim=0)*240).abs().max()) <= .801
    def collision(path):
        raise MotionFailure('blocked')
    with pytest.raises(MotionFailure,match='blocked'):
        checked_joint_path(SimpleNamespace(validate=collision),start,goal,1/240)


def test_planner_reuse_is_scoped_to_environment_and_finger_geometry(tmp_path):
    import ast
    from pathlib import Path
    path=Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/collection/parallel.py'
    tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ParallelThrowingCollector')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='motion_planner')
    builds=[]
    def planner(*args,**kwargs):
        builds.append(kwargs['env_id'])
        return SimpleNamespace(detach_payload=lambda:None)
    ns=dict(torch=torch,MotionPlanner=planner,gc=__import__('gc'))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),ns)
    robot=SimpleNamespace(num_joints=8,data=SimpleNamespace(joint_pos=torch.zeros(2,8)))
    owner=SimpleNamespace(config=SimpleNamespace(motion_source='curobo',curobo_cuda_graph=True,
        curobo_self_collision_opt=True),robot=robot,ids=list(range(6)),planners={},ctx=None,
        directory=tmp_path,env=SimpleNamespace(step_dt=1/240),planner_reuses=0,planner_builds=0)
    get=ns['motion_planner']
    first=get(owner,0,None,False)
    robot.data.joint_pos[0,0]=.2
    assert get(owner,0,None,False) is first
    assert get(owner,1,None,False) is not first
    robot.data.joint_pos[0,6]=.1
    assert get(owner,0,None,False) is not first
    assert builds==[0,1,0] and owner.planner_reuses==1
    get(owner,0,None,True)
    assert (0,False) not in owner.planners
    assert (0,True) in owner.planners and (1,False) in owner.planners


def test_curobo_pickup_does_not_use_batched_ik_shortcuts(monkeypatch):
    import ast
    from copy import deepcopy
    from pathlib import Path
    import numpy as np
    from extdex_data_collection.autonomous.planning import batched_grasp
    source = Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/collection/parallel.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'ParallelThrowingCollector')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare_grasps')
    def forbidden(*args, **kwargs):
        pytest.fail('cuRobo must plan pickup paths instead of consuming batched IK endpoints')
    monkeypatch.setattr(batched_grasp, 'solve_batch', forbidden)
    grasp = SimpleNamespace(rotation=np.eye(3))
    session = SimpleNamespace(finished=False, resumed=False, cache={},
        recorder=SimpleNamespace(step=120,episode=SimpleNamespace(data={'autonomous':{}})),
        observe_grasps=lambda: ([grasp],np.eye(3),np.zeros(3)), q=lambda:torch.zeros(6),
        ctx=SimpleNamespace(grasp_to_wrist_rotation=None,tcp_offset=None), config=None)
    owner = SimpleNamespace(config=SimpleNamespace(grasp_source='graspgenx',motion_source='curobo'),
        env=SimpleNamespace(step_dt=1/240),detector=None,ctx=session.ctx)
    ns=dict(__name__='extdex_data_collection.autonomous.collection.parallel',
        __package__='extdex_data_collection.autonomous.collection',deepcopy=deepcopy,
        record_grasp_detection=lambda *args:None,
        grasp_wrist_pose=lambda *args:(np.zeros(3),np.eye(3)))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),ns)
    ns['prepare_grasps'](owner,{0:session})
    assert len(session.cache['grasps'][0]) == 1
    assert 'batched_ik' not in session.cache


@pytest.mark.parametrize('solved', [False, True])
def test_parallel_ik_pickup_uses_batch_endpoints_without_scalar_fallback(tmp_path, monkeypatch, solved):
    """Run the pickup generator without Isaac; individual planning must never run."""
    import ast
    from copy import deepcopy
    from pathlib import Path
    import numpy as np
    from extdex_data_collection.autonomous.grasping.grasp_selection import grasp_candidate_indices, motion_candidates
    from extdex_data_collection.autonomous.planning import batched_grasp

    source = Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/collection/parallel.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'ThrowSession')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'pickup')
    checked = []
    def path(planner, start, goal, dt):
        checked.append(goal)
        return goal[None]
    monkeypatch.setattr(batched_grasp, 'checked_joint_path', path)
    def forbidden(*args, **kwargs):
        pytest.fail('Parallel IK must not call individual planner.plan')
    namespace = dict(deepcopy=deepcopy, torch=torch, grasp_candidate_indices=grasp_candidate_indices,
        __name__='extdex_data_collection.autonomous.collection.parallel',
        __package__='extdex_data_collection.autonomous.collection',
        motion_candidates=motion_candidates, AttemptFailed=RuntimeError, MotionFailure=MotionFailure,
        PlanningFailure=RuntimeError, grasp_wrist_pose=lambda *args: (np.zeros(3), np.eye(3)),
        matrix_from_quat=lambda q: torch.eye(3), validate_lift_geometry=lambda *args, **kwargs: None)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    grasp = SimpleNamespace(rotation=np.eye(3), width=.05, score=.9)
    endpoints = tuple(torch.full((6,), float(i)) for i in range(3))
    cache = dict(grasps=([grasp], np.eye(3), np.zeros(3)), detection_metadata={},
                 batched_ik={0: endpoints} if solved else {})
    robot = SimpleNamespace(data=SimpleNamespace(body_quat_w=torch.zeros(1, 1, 4)))
    ctx = SimpleNamespace(grasp_to_wrist_rotation=None, tcp_offset=None, spec=None,
        object=SimpleNamespace(data=SimpleNamespace(root_quat_w=torch.zeros(1, 4))),
        progress=SimpleNamespace(lifted=torch.tensor([True]), detached=torch.tensor([False])),
        collision_world=lambda: {})
    session = SimpleNamespace(cache=cache, ctx=ctx, env_id=0, condition_id=0, attempt_id=0,
        config=SimpleNamespace(motion_source='ik', grasp_source='graspgenx', visualize_grasps=False, lift_height=.2),
        collector=SimpleNamespace(directory=tmp_path, robot=robot, wrist=0, interval=24, spawn_gate=None,
            motion_planner=lambda *args: SimpleNamespace(plan=forbidden)),
        recorder=SimpleNamespace(step=0, episode=SimpleNamespace(seed=713, data={'autonomous': {}}, add=lambda *args: None)),
        env=SimpleNamespace(step_dt=1/240, cfg=SimpleNamespace()), interval=24,
        hold=lambda *args: iter(()), execute_path=lambda *args: iter(()),
        model=lambda: None, q=lambda: torch.zeros(6), measure_payload=lambda model: (model, None, None))
    if not solved:
        with pytest.raises(RuntimeError, match='no feasible batched IK'):
            list(namespace['pickup'](session))
        assert not checked
    else:
        list(namespace['pickup'](session))
        assert len(checked) == 4  # pregrasp, grasp, lift preview, actual lift
        assert checked[-1] is endpoints[2]


def test_empty_batch_detection_is_not_retried_or_appended(tmp_path):
    """An empty candidate set must fail normally, without ragged HDF5 metadata."""
    import ast
    from copy import deepcopy
    from pathlib import Path
    import numpy as np
    source=Path(__file__).resolve().parents[2]/'extdex_data_collection/autonomous/collection/parallel.py'
    cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='ThrowSession')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='pickup')
    ns=dict(deepcopy=deepcopy,AttemptFailed=RuntimeError)
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),ns)
    poses=[torch.empty((0,4,4))]
    metadata={'graspgenx':{'poses':poses}}
    session=SimpleNamespace(collector=SimpleNamespace(directory=tmp_path),
        cache={'grasps':([],np.eye(3),np.zeros(3)),'detection_metadata':metadata},
        config=SimpleNamespace(grasp_source='graspgenx',visualize_grasps=False),
        recorder=SimpleNamespace(episode=SimpleNamespace(data={'autonomous':{}},add=lambda *a:None)),
        hold=lambda *a:iter(()),observe_grasps=lambda:pytest.fail('Empty cached detection must not run again'))
    with pytest.raises(RuntimeError,match='found no grasp'):
        list(ns['pickup'](session))
    saved=session.recorder.episode.data['autonomous']['graspgenx']['poses']
    assert torch.stack(saved).shape==(1,0,4,4)
