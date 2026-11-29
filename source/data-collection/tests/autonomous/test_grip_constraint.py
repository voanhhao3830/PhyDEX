from dataclasses import replace
import numpy as np
import pytest
import torch
from extdex_data_collection.autonomous.planning.grip_constraint import build_grip_constraint, combine_friction
from extdex_data_collection.autonomous.config import CollectionConfig
from test_payload_dynamics import coaxial_model, articulated_model


def patch(mu=.5, cap=10., com=(0,0,0), weight=1.):
    points = [[x,y,z] for x in (-.03,.03) for y in (-.01,.01) for z in (-.01,.01)]
    normals = [[1,0,0]]*4+[[-1,0,0]]*4
    return build_grip_constraint(points,normals,[0]*4+[1]*4,[mu]*8,[cap]*2,com,
        [0,0,weight,0,0,0],torch.zeros(6,dtype=torch.float64))


def test_static_and_acceleration_capacity():
    constraint = patch()
    assert constraint.margins(torch.tensor([0,0,1,0,0,0],dtype=torch.float64)).min() >= -1e-8
    assert constraint.margins(torch.tensor([0,0,20,0,0,0],dtype=torch.float64)).min() < 0
    with pytest.raises(ValueError, match='cannot support static'):
        patch(mu=.01,cap=1)
    with pytest.raises(ValueError, match='cannot support static'):
        patch(weight=20)


def test_allocation_balances_force_torque_and_coulomb():
    constraint = patch()
    wrench = torch.tensor([.1,.1,1.2,.002,.003,.004],dtype=torch.float64)
    forces = (constraint.force_map@wrench+constraint.force_bias).numpy().reshape(-1,3)
    meta = constraint.metadata
    n = np.array(meta['contact_normals_wrist'])
    points = np.array(meta['contact_points_wrist'])
    np.testing.assert_allclose(forces.sum(0),wrench[:3],atol=1e-9)
    np.testing.assert_allclose(np.cross(points,forces).sum(0),wrench[3:],atol=1e-9)
    normal = (forces*n).sum(1)
    assert (normal>=0).all()
    assert (np.linalg.norm(forces-normal[:,None]*n,axis=1)<=.5*normal+1e-8).all()
    assert normal[:4].sum() <= 10 and normal[4:].sum() <= 10


def test_collinear_points_do_not_invent_twist_support():
    c = build_grip_constraint([[-.03,0,0],[.03,0,0]],[[1,0,0],[-1,0,0]],
        [0,1],[.5,.5],[10,10],[0,0,0],[0,0,1,0,0,0],torch.zeros(6,dtype=torch.float64))
    assert c.metadata['wrench_rank']==5
    assert c.margins(torch.tensor([0,0,1,.01,0,0],dtype=torch.float64)).min()<0


def test_com_offset_requires_contact_moment():
    with pytest.raises(ValueError,match='cannot support static'):
        patch(com=(.5,0,0),weight=4)


def test_wrench_and_gradients():
    model=replace(coaxial_model(),payload_inertia_wrist=torch.diag(torch.tensor([.02,.03,.04],dtype=torch.float64)))
    q=torch.zeros(6,dtype=torch.float64);qd=q.clone();qd[0]=3
    qdd=q.clone();qdd[0]=2
    point=q.new_tensor([.2,0,0])
    wrench=model.payload_wrench(q,qd,qdd,point,.5)
    torch.testing.assert_close(wrench,q.new_tensor([-.9,5.105,0,0,0,.08]))
    fn=lambda x:model.payload_wrench(x,qd,qdd,point,.5)
    jac=torch.func.jacfwd(fn)(q)
    eps=1e-6
    numerical=torch.stack([(fn(q+eps*e)-fn(q-eps*e))/(2*eps) for e in torch.eye(6,dtype=q.dtype)],dim=-1)
    torch.testing.assert_close(jac,numerical,atol=1e-7,rtol=1e-6)
    c=patch()
    assert torch.isfinite(torch.func.jacfwd(c.margins)(wrench)).all()


def test_angular_acceleration_from_rotating_axes():
    model=replace(articulated_model(),payload_inertia_wrist=torch.eye(3,dtype=torch.float64)*.04)
    q=torch.tensor([.3,-.5,.7,-.2,.4,.1],dtype=torch.float64)
    qd=torch.tensor([1.5,-2.,.8,1.1,-.6,2.2],dtype=torch.float64)
    qdd=torch.tensor([2.,1.,-3.,.5,-1.5,.9],dtype=torch.float64)
    def omega(dt):
        chain=model._chain(q+qd*dt+.5*qdd*dt*dt)
        return (chain.axes*(qd+qdd*dt)[:,None]).sum(0)
    h=1e-6
    rot=model._chain(q).rotations[-1]@model.wrist_rotation
    expected=.04*(rot.T@((omega(h)-omega(-h))/(2*h)))
    got=model.payload_wrench(q,qd,qdd,q.new_zeros(3),.1)[3:]
    torch.testing.assert_close(got,expected,atol=1e-8,rtol=1e-6)
    batch=model.payload_wrench(q.repeat(3,1),qd.repeat(3,1),qdd.repeat(3,1),q.new_zeros(3),.1)
    torch.testing.assert_close(batch[0,3:],expected,atol=1e-8,rtol=1e-6)


@pytest.mark.parametrize('a,b,expected',[('average','average',.75),('average','min',.5),
    ('min','multiply',.5),('multiply','max',1.)])
def test_physx_mode_priority(a,b,expected):
    assert combine_friction(.5,1.,a,b)==expected
    assert combine_friction(.5,1.,b,a)==expected


def test_opt_in_validation():
    assert not CollectionConfig().grip_aware_throw
    with pytest.raises(ValueError,match='preparation'):
        CollectionConfig(grip_aware_throw=True)
    with pytest.raises(ValueError,match='margin'):
        CollectionConfig(grip_force_margin=0)
    assert CollectionConfig(grip_aware_throw=True,use_preparation=False).grip_aware_throw


@pytest.mark.parametrize('violate_closed', [False, True])
def test_optimizer_dense_verification_and_opening_mask(violate_closed):
    from types import SimpleNamespace
    from unittest.mock import patch as mock_patch
    from test_throw_refinement import LinearModel
    from extdex_data_collection.autonomous.planning.throw_optimizer import ThrowPlanner, PlanningFailure
    model=LinearModel();q=model.reference_joint_positions
    sizes=[]
    def wrench(q, qd, qdd, point, mass):
        sizes.append(len(q))
        return q.new_zeros((len(q),6))
    model.payload_wrench=wrench
    model.jacobian=lambda q,point:torch.eye(6,dtype=q.dtype)
    class Constraint:
        def margins(self,w):
            # Impossible only after opening, or throughout the whole swing.
            phase=torch.linspace(0,1,len(w),dtype=w.dtype,device=w.device)
            return torch.where(phase>(-.1 if violate_closed else .95),-1.,1.)[:,None]
    planner=ThrowPlanner(model,joint_limits=q.new_tensor([[-10.,10.]]*6),
        velocity_limits=q.new_full((6,),10),effort_limits=q.new_full((6,),100),
        stiffness=q.new_full((6,),100),damping=q.new_zeros(6),table_height=-2.,
        payload_radius=.02,control_dt=.01,grip_constraint=Constraint())
    parameters=np.array([0.]*6+[1.,0.,0.,0.,0.,0.]+[1.,.5])
    result=SimpleNamespace(x=parameters,success=True,message='Converged')
    planner.inverse_kinematics=lambda *args,**kwargs:q.clone()
    with mock_patch('extdex_data_collection.autonomous.planning.throw_optimizer.CudaPlanEvaluator',
                    return_value=SimpleNamespace(close=lambda:None)), \
         mock_patch('extdex_data_collection.autonomous.planning.throw_optimizer.minimize',return_value=result):
        kwargs=dict(start_position=q,start_velocity=q,point_in_wrist=q[:3],payload_mass=.05,
            opening_position=q.new_tensor([.5,0.,-.5*9.81*.5**2]),warm_start=parameters)
        if violate_closed:
            with pytest.raises(PlanningFailure,match='grip friction'):
                planner.plan(**kwargs)
        else:
            planner.plan(**kwargs)
            assert max(sizes)>=101


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA')
def test_cuda_graph_wrench_constraint_and_derivatives():
    from dataclasses import fields
    from extdex_data_collection.autonomous.planning.throw_optimizer import CudaPlanEvaluator
    model=articulated_model()
    model=replace(model,**{f.name:getattr(model,f.name).cuda() for f in fields(model)
                          if isinstance(getattr(model,f.name),torch.Tensor)},
                  payload_inertia_wrist=torch.eye(3,device='cuda',dtype=torch.float64)*.001)
    c=patch()
    c=replace(c,**{f.name:getattr(c,f.name).cuda() for f in fields(c)
                  if isinstance(getattr(c,f.name),torch.Tensor)})
    sample=torch.zeros(18,device='cuda',dtype=torch.float64)
    fn=lambda x:c.margins(model.payload_wrench(x[:6],x[6:12],x[12:],x.new_zeros(3),.1))
    evaluator=CudaPlanEvaluator(fn,sample)
    try:
        values=evaluator.values(np.zeros(18))
        jac=evaluator.jacobian(np.zeros(18))
        np.testing.assert_allclose(values,fn(sample).cpu().numpy(),atol=1e-8)
        assert np.isfinite(jac).all()
        np.testing.assert_allclose(jac,torch.func.jacfwd(fn)(sample).cpu().numpy(),atol=1e-8)
    finally:
        evaluator.close()


@pytest.mark.parametrize('raw_sign', [1., -1.])
@pytest.mark.parametrize('force_sign', [1., -1.])
def test_contact_calibration_uses_measured_loads_and_checks_raw_units(tmp_path,raw_sign,force_sign):
    from types import SimpleNamespace as NS
    from unittest.mock import patch as mock_patch
    from extdex_data_collection.autonomous.collection import grip_measurement as measurement
    model=replace(articulated_model(),payload_inertia_wrist=torch.eye(3,dtype=torch.float64)*.001)
    q=model.reference_joint_positions
    points=torch.tensor([[-.03,y,z] for y in (-.01,.01) for z in (-.01,.01)]+
                        [[.03,y,z] for y in (-.01,.01) for z in (-.01,.01)],dtype=q.dtype)
    normals=torch.tensor([[1,0,0]]*4+[[-1,0,0]]*4,dtype=q.dtype)*raw_sign
    force=torch.ones((8,1),dtype=q.dtype)*5*force_sign
    raw=(force,points,normals,torch.zeros(8),torch.tensor([[4,4]]),torch.tensor([[0,4]]))
    sensor=NS(contact_physx_view=NS(get_contact_data=lambda dt:raw),data=NS(
        force_matrix_w=torch.tensor([[[[20.,0,0],[-20.,0,0]]]])))
    collector=NS(env=NS(scene={'object_contact':sensor},step_dt=1/240),
        grip_history=[(4,np.array([20.,20.]))]*24,config=NS(grip_force_margin=.8),
        robot=NS(data=NS(body_quat_w=torch.tensor([[[1.,0,0,0]]]),body_pos_w=torch.zeros((1,1,3)))),
        wrist=0,q=lambda:q,recorder=NS(episode=NS(data={'autonomous':{'condition_id':[0],'attempt_id':[2]}},
        add=lambda *args:None)))
    modules={'isaaclab.utils.math':NS(matrix_from_quat=lambda q:torch.eye(3,dtype=q.dtype))}
    with mock_patch.dict('sys.modules',modules), mock_patch.object(measurement,'material_friction',return_value=([.5,.5],{})):
        c=measurement.measured_grip_constraint(collector,model,q.new_zeros(3),.1,tmp_path)
        np.testing.assert_allclose(c.metadata['normal_budgets_n'],[16,16])
        assert c.metadata['wrench_rank']==6
        assert (tmp_path/'grip_condition_0_attempt_2.json').exists()
        force*=2  # Wrong dt/units must never silently overestimate available grip.
        with pytest.raises(ValueError,match='disagree'):
            measurement.measured_grip_constraint(collector,model,q.new_zeros(3),.1,tmp_path)
