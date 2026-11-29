"""Dart flight orientation, vertical-target interception, and planner integration."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import math
import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation
from extdex_data_collection.autonomous.objects.dart import DartFlight, flight_axis, dart_error
from extdex_data_collection.autonomous.planning.throw_optimizer import ThrowPlanner, CudaPlanEvaluator
from test_throw_refinement import LinearModel


class DartModel(LinearModel):
    def forward(self, q):
        return q[...,:3], torch.eye(3,device=q.device,dtype=q.dtype).expand(*q.shape[:-1],3,3)
    def jacobian(self, q, point):
        return torch.eye(6,device=q.device,dtype=q.dtype)


def case(device='cpu'):
    model = DartModel()
    model.reference_joint_positions = model.reference_joint_positions.to(device)
    model.gravity = model.gravity.to(device)
    model.body_depths = model.body_depths.to(device)
    q = model.reference_joint_positions.new_tensor([.65,0.,.52,0.,0.,0.])
    qd = q.new_tensor([3.,0.,.45,0.,.05,0.])
    dart = DartFlight(q.new_tensor([1.,0.,0.]),.12,.000004/.00015)
    t = q.new_tensor(.1)
    target = dart.state(model,q,qd,q[:3]*0,t)[0].detach()
    return model,dart,q,qd,t,target


def test_axis_matches_independent_torque_free_rigid_body_integration():
    axis=np.array([1.,0.,0.]); omega=np.array([4.,1.,.3]); ratio=.07
    def rhs(t,state):
        a,w=state[:3],state[3:]
        inertia=np.eye(3)+(ratio-1)*np.outer(a,a)
        return np.r_[np.cross(w,a),np.linalg.solve(inertia,-np.cross(w,inertia@w))]
    result=solve_ivp(rhs,[0,.7],np.r_[axis,omega],rtol=1e-10,atol=1e-12)
    predicted=flight_axis(torch.tensor(axis),torch.tensor(omega),torch.tensor(.7,dtype=torch.float64),ratio)
    np.testing.assert_allclose(predicted,result.y[:3,-1],atol=1e-9)
    assert abs(float(predicted.norm())-1)<1e-10


def test_zero_spin_is_straight_and_has_finite_derivatives():
    a=torch.tensor([1.,0.,0.],dtype=torch.float64)
    w=torch.zeros(3,dtype=a.dtype)
    fn=lambda v: flight_axis(a,v,a.new_tensor(.2),.03)
    torch.testing.assert_close(fn(w),a)
    assert torch.isfinite(torch.func.jacfwd(fn)(w)).all()
    assert torch.autograd.gradcheck(fn,(w.requires_grad_(),))


def test_good_alignment_passes_but_tail_first_sideways_and_tumbling_fail():
    m,d,q,v,t,target=case()
    assert d.constraints(m,q,v,q[:3]*0,t,target).min()>0
    for axis in ([-1.,0.,0.],[0.,1.,0.]):
        bad=replace(d,axis_in_wrist=q.new_tensor(axis))
        assert bad.constraints(m,q,v,q[:3]*0,t,target)[2]<0
    spin=v.clone();spin[4]=3.
    assert d.constraints(m,q,spin,q[:3]*0,t,target)[-3]<0


def test_feedback_uses_yz_plane_and_tip_offset():
    s=np.array([.65,0.,.52,*Rotation.from_euler('y',90,degrees=True).as_quat()[[3,0,1,2]],3.,0.,.45,0.,0.,0.])
    target=np.array([1.07,.02,.52+.45*.1-.5*9.81*.1**2+.03])
    error=dart_error(s,target,{'tip_length':.12,'inertia_ratio':.03})
    np.testing.assert_allclose(error,[-.02,-.03],atol=1e-10)
    s[7]=-3.
    assert dart_error(s,target,{'tip_length':.12,'inertia_ratio':.03}) is None


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA graph test')
def test_dart_cuda_capture_and_jacobian():
    m,d,q,v,t,target=case('cuda')
    x=torch.cat((q,v,t[None]))
    def fn(x):
        return torch.cat((d.state(m,x[:6],x[6:12],q[:3]*0,x[12])[0]-target,
                          d.constraints(m,x[:6],x[6:12],q[:3]*0,x[12],target)))
    assert torch.autograd.gradcheck(fn,(x.requires_grad_(),))
    expected=fn(x).detach().cpu().numpy()
    jac=torch.func.jacfwd(fn)(x).detach().cpu().numpy()
    evaluator=CudaPlanEvaluator(fn,x.detach())
    try:
        np.testing.assert_allclose(evaluator.values(x.detach().cpu().numpy()),expected,atol=1e-10)
        np.testing.assert_allclose(evaluator.jacobian(x.detach().cpu().numpy()),jac,atol=1e-10)
    finally:evaluator.close()


def test_dart_tip_and_orientation_constraints_survive_quantized_resolve():
    m,d,q,v,t,target=case()
    x=torch.cat((q,v,q.new_tensor([1.,float(t)]))).numpy()
    planner=ThrowPlanner(m,joint_limits=q.new_tensor([[-10.,10.]]*6),velocity_limits=q.new_full((6,),10.),
        effort_limits=q.new_full((6,),100.),stiffness=q.new_full((6,),100.),damping=q.new_zeros(6),
        table_height=-2.,payload_radius=.123,control_dt=.01,action_update_interval=10)
    rows=[]
    class Capture:
        def __init__(self,fn,sample):rows.append(fn(sample))
        def close(self):pass
    result=SimpleNamespace(x=x,success=True,message='converged')
    with patch('extdex_data_collection.autonomous.planning.throw_optimizer.CudaPlanEvaluator',Capture), \
         patch('extdex_data_collection.autonomous.planning.throw_optimizer.minimize',return_value=result):
        planner.plan(start_position=q,start_velocity=q*0,point_in_wrist=q[:3]*0,payload_mass=.06,
                     opening_position=target,dart=d,warm_start=x,release_delay=.09)
    assert len(rows)==2
    for row in rows:
        torch.testing.assert_close(row[1:4],q[:3]*0,atol=1e-10,rtol=0)
        torch.testing.assert_close(row[-8:],d.constraints(m,q,v,q[:3]*0,t,target))


def test_flight_rotation_bound_rejects_a_slow_end_over_end_turn():
    m,d,q,v,t,target=case()
    d=replace(d,max_spin=3.)
    spin=v.clone();spin[4]=2.
    rows=d.constraints(m,q,spin,q[:3]*0,q.new_tensor(.25),target)
    assert rows[-3]>0  # speed alone is not sufficient to prevent tumbling
    assert rows[-2]<0  # more than 20 degrees during this flight


def test_release_rejects_folded_wrist_even_with_good_flight_alignment():
    m,d,q,v,t,target=case()
    q[4]=-2.8
    rows=d.constraints(m,q,v,q[:3]*0,t,target)
    assert rows[:-1].min()>0
    assert rows[-1]<0
    q[4]=-2.3
    assert d.constraints(m,q,v,q[:3]*0,t,target).min()>0
