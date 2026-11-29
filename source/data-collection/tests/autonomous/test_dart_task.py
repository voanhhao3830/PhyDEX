"""A board hit only succeeds after a real release with the nose leading."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from scipy.spatial.transform import Rotation


def context():
    source=(Path(__file__).resolve().parents[3]/'ExtrinsicDexterity/ExtrinsicDexterity/suites/irregular_object/static_destination/throw_dart/env.py')
    node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='DartThrowContext')
    def matrix(q):
        v=q.numpy().copy(); v[(v*v).sum(-1)==0,0]=1
        return torch.tensor(Rotation.from_quat(v[:,[1,2,3,0]]).as_matrix(),dtype=q.dtype)
    class Base:
        def __init__(self,cfg,env):
            self.env=env;self.last_step=-1
            self.progress=NS(released=torch.tensor([True]),failed=torch.tensor([False]),success=torch.tensor([False]))
            self.object=env.scene['manipulated_object']
        def update(self,env):self.last_step=env.common_step_counter
        def status(self,env_id=0):return 'success' if self.progress.success[env_id] else 'released'
    namespace={'torch':torch,'math':math,'ThrowContext':Base,'matrix_from_quat':matrix}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
    class Object:
        def __init__(self):
            self.data=NS(root_state_w=torch.tensor([[.8,0.,1.4,math.sqrt(.5),0.,math.sqrt(.5),0.,3.,0.,0.,0.,0.,0.]]))
            self.writes=0
        def write_root_pose_to_sim(self,pose,env_ids):
            self.data.root_state_w[env_ids,:7]=pose;self.writes+=1
        def write_root_velocity_to_sim(self,v,env_ids):self.data.root_state_w[env_ids,7:]=v
    class Scene(dict):env_origins=torch.zeros(1,3)
    scene=Scene(manipulated_object=Object(),dart_contact=NS(data=NS(force_matrix_w=torch.zeros(1,1,1,3))))
    cfg={'center':(1.,0.,1.4),'tip_length':.12,'hit_radius':.16,'max_axis_angle_deg':15.,
         'max_velocity_angle_deg':15.,'minimum_speed':1.,'capture_tolerance':.006,'capture_dwell':.15}
    env=NS(scene=scene,cfg=NS(dart=cfg),num_envs=1,device='cpu',common_step_counter=0,step_dt=1/240)
    return namespace['DartThrowContext'](None,env)


def update(ctx):
    ctx.env.common_step_counter+=1
    ctx.update(ctx.env)


def test_valid_tip_hit_captures_measured_pose_and_requires_dwell():
    ctx=context();update(ctx)
    ctx.object.data.root_state_w[0,0]=.879
    measured=ctx.object.data.root_state_w[0,:7].clone()
    update(ctx)
    assert ctx.progress.dart_stuck[0] and not ctx.progress.success[0]
    torch.testing.assert_close(ctx.progress.dart_capture_pose[0],measured)
    for _ in range(40):update(ctx)
    assert ctx.progress.success[0]
    torch.testing.assert_close(ctx.object.data.root_state_w[0,:7],measured)


@pytest.mark.parametrize('bad',['tail','side','spin_direction','held','outside'])
def test_bad_hits_never_snap_to_board_or_succeed(bad):
    ctx=context()
    if bad=='tail':ctx.object.data.root_state_w[0,5]=-math.sqrt(.5)
    if bad=='side':ctx.object.data.root_state_w[0,3:7]=torch.tensor([1.,0.,0.,0.])
    if bad=='spin_direction':ctx.object.data.root_state_w[0,7:10]=torch.tensor([.2,3.,0.])
    if bad=='held':ctx.progress.released[0]=False
    if bad=='outside':ctx.object.data.root_state_w[0,1]=.3
    update(ctx)
    ctx.object.data.root_state_w[0,0]=.879
    ctx.env.scene['dart_contact'].data.force_matrix_w[0,0,0,0]=1.
    update(ctx)
    assert ctx.progress.failed[0] and not ctx.progress.dart_stuck[0]
    assert ctx.object.writes==0
