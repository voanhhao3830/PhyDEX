import json
from types import SimpleNamespace as NS
import torch
from extdex_data_collection.autonomous.collection.grasp_diagnostics import grasp_diagnostics, grasp_failure_reason, FAILURE


class Scene(dict):
    pass


def fixture():
    sensor = NS(data=NS(contact_pos_w=torch.zeros(2, 1, 4, 3),
                       force_matrix_w=torch.zeros(2, 1, 4, 3)),
                robot_filter_count=3,
                cfg=NS(filter_prim_paths_expr=['/Robot/left_inner_finger', '/Robot/right_inner_finger', '/Robot/palm', '/Table']))
    sensor.data.force_matrix_w[:, 0, :2, 0] = .02
    progress = NS(criteria=NS(table_height=1., lift_clearance=.02, grasp_s=.1),
                  grasp_count=torch.tensor([0, 12]), grasp_steps=24, dt=1/240,
                  lifted=torch.tensor([False, False]), detached=torch.tensor([False, False]),
                  failed=torch.tensor([False, False]), success=torch.tensor([False, False]),
                  elapsed=torch.tensor([240, 480]))
    scene=Scene(object_contact=sensor)
    scene.env_origins=torch.tensor([[0.,0.,0.],[0.,0.,10.]])
    context=NS(progress=progress, spec=NS(half_extents=lambda rotation: torch.tensor([.05,.05,.1])),
               object=NS(data=NS(root_pos_w=torch.tensor([[0.,0.,1.3],[0.,0.,11.3]]))))
    return NS(scene=scene), context, sensor


def test_visible_lift_but_missing_right_contact_is_explained():
    env, ctx, sensor=fixture()
    sensor.data.contact_pos_w[0,0,1] = float('nan')
    details=grasp_diagnostics(env,ctx,torch.eye(3))
    assert details['clearance_m'] > .02
    assert details['fingers'][0]['loaded']
    assert not details['fingers'][1]['loaded']
    assert 'right_inner_finger: no valid contact' in details['blocking_conditions']
    assert details['required_grasp_steps'] == 24
    reason=grasp_failure_reason(env,ctx,torch.eye(3))
    assert json.loads(reason.split('grasp_diagnostics=',1)[1]) == details


def test_force_threshold_clearance_and_forbidden_surface():
    env,ctx,sensor=fixture()
    sensor.data.force_matrix_w[0,0,1,0]=.01
    sensor.data.force_matrix_w[0,0,3,0]=2.
    ctx.object.data.root_pos_w[0,2]=1.11
    d=grasp_diagnostics(env,ctx,torch.eye(3))
    assert not d['fingers'][1]['loaded']
    assert d['clearance_m'] < d['required_clearance_m']
    assert d['forbidden_contacts'] == [{'body':'/Table','force_n':2.}]
    assert 'loaded contact with forbidden surface' in d['blocking_conditions']


def test_parallel_env_index_and_continuous_duration():
    env,ctx,sensor=fixture()
    d=grasp_diagnostics(env,ctx,torch.eye(3),1)
    assert abs(d['object_center_z_m']-1.3) < 1e-6
    assert d['consecutive_grasp_s'] == .05
    assert d['task_elapsed_s'] == 2.
    assert d['blocking_conditions'] == ['continuous qualified-grasp duration too short']
    ctx.progress.detached[1]=True
    ctx.progress.failed[1]=True
    d=grasp_diagnostics(env,ctx,torch.eye(3),1)
    assert 'object already marked detached' in d['blocking_conditions']
    assert 'task no longer active' in d['blocking_conditions']


def test_missing_diagnostics_preserves_original_failure():
    reason=grasp_failure_reason(NS(scene={}),NS(),torch.eye(3))
    assert reason.startswith(FAILURE+'; diagnostics unavailable: KeyError')
