import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from extdex_data_collection.autonomous.objects.scene_layout import (
    sample_target_pose, sample_source_anchor, sample_distractors, supported, footprint, clearance, corners)
from extdex_data_collection.autonomous.objects.targets import episode_task, target_catalog
from extdex_data_collection.autonomous.config import CollectionConfig


def test_infeasible_clutter_group_is_resampled_without_relaxing_spacing(monkeypatch):
    from extdex_data_collection.autonomous.objects import scene_layout as module
    calls = []
    def proposal(*args):
        calls.append(args)
        if len(calls) == 1:
            raise module.PickupLayoutError('sampled group does not fit')
        return {}, [{}, {}, {}], {}
    monkeypatch.setattr(module, '_sample_pickup_group', proposal)
    _, clutter, metadata = module.sample_pickup_group([], [], [], [], [], [], 0., [], [], (3,5), .1, 713)
    assert len(clutter) == 3
    assert all(call[-3:-1] == ((3,5), .1) for call in calls)
    assert [call[-1] for call in calls] == [713, 713+104729]
    assert metadata['layout_sampling_attempts'] == 2


def test_random_anchors_and_yaws_are_supported_reproducible_and_not_centered():
    bounds = [[-.12,-.08,0],[.12,.08,.1]]
    poses = []
    for seed in range(30):
        args = (bounds, [1.25,0,.92], [1.,0,.9], [2.4,1.,.04], [1,0,0,0],
                [0,0,.92], [np.array([[.3,-.2],[.65,.2]])], .1, 180, True, seed)
        p = sample_target_pose(*args)
        assert p == sample_target_pose(*args)
        assert supported(bounds, p['position'], p['yaw_rad'], args[2],args[3],args[4])
        assert clearance(footprint(bounds,p['position'],p['yaw_rad']),args[6][0]) >= .1
        assert np.max(np.abs(p['offset'])) <= .1
        poses.append(p)
    assert np.ptp([p['anchor'][0] for p in poses]) > .3
    assert np.ptp([p['anchor'][1] for p in poses]) > .3
    assert np.ptp([p['yaw_deg'] for p in poses]) > 200


def test_distractors_keep_ten_centimeters_between_edges_on_rotated_counter():
    quat = Rotation.from_euler('z', 35, degrees=True).as_quat()[[3,0,1,2]]
    assets = [dict(asset_id=str(i),bounds=[[-.03,-.04,-.04],[.03,.04,.04]]) for i in range(8)]
    protected = [np.array([[1.8,-3.1],[2.2,-2.9]])]
    counts = set()
    for seed in range(12):
        args = (assets, [2.,-3.,.9], [2.,1.,.04], quat, .92, protected, (3,5), .1, seed)
        items = sample_distractors(*args)
        assert items == sample_distractors(*args)
        counts.add(len(items));assert 3 <= len(items) <= 5
        assert len({p['asset_id'] for p in items}) == len(items)
        occupied = list(protected)
        for p in items:
            assert supported(p['bounds'],p['position'],p['yaw_rad'],args[1],args[2],quat)
            assert all(clearance(p['footprint'],b) >= .1 for b in occupied)
            assert p['position'][2]+p['bounds'][0][2] == pytest.approx(.921)
            occupied.append(p['footprint'])
    assert counts == {3,4,5}


def test_pickup_anchor_changes_without_replacing_per_environment_jitter():
    bounds = [[-.08,-.04,-.03],[.08,.04,.03]]
    anchors = []
    for seed in range(30):
        args = (corners(bounds), [.5,.1,.95], [1,0,0,0], [.8,0,.9],
                [1.6,1.,.04], [1,0,0,0], [0,0,.92], seed)
        pose = sample_source_anchor(*args)
        assert pose == sample_source_anchor(*args)
        assert np.max(np.abs(np.array(pose['anchor'])-args[1])) <= .15
        assert supported(bounds,pose['anchor'],0,args[3],args[4],args[5])
        anchors.append(pose['anchor'])
    assert np.ptp(np.array(anchors)[:,0]) > .2
    assert np.ptp(np.array(anchors)[:,1]) > .2
    with pytest.raises(ValueError,match='requires object_pose_randomization'):
        CollectionConfig(source_random_anchor=True)


def test_plain_prompts_remove_variant_numbers_but_keep_exact_asset_identity():
    catalog = target_catalog()
    for asset_id in ('target_object/062_plasticbox/base7', 'target_object/basket/basket027', 'target_object/tray/tray_2'):
        target = catalog[asset_id]
        for variant in range(4):
            old = episode_task('irregular_object/drill/base6','drill',asset_id,target,variant)
            new = episode_task('irregular_object/drill/base6','drill',asset_id,target,variant,name_style='plain')
            assert old['target_object_name'] == target['name']
            assert not any(c.isdigit() for c in new['task_prompt'])
            assert new['target_object_id'] == old['target_object_id'] == asset_id
            assert 'drill' in new['task_prompt']


@pytest.mark.parametrize('values', [dict(distractor_count_range=(1,5),distractor_manifest='x'),
    dict(distractor_count_range=(3,5)),dict(distractor_min_gap_m=.05),dict(target_yaw_range_deg=181),
    dict(target_random_anchor=True),dict(instruction_name_style='guess')])
def test_invalid_scene_policies_rejected(values):
    with pytest.raises(ValueError):
        CollectionConfig(**values)


def test_dataset_scene_profile_is_opt_in_and_saves_exact_applied_configuration(tmp_path):
    import json
    from dataclasses import asdict
    from extdex_data_collection.autonomous.objects.scene_profile import apply_scene_profile
    root = tmp_path/'production';job = root/'batch_0';job.mkdir(parents=True)
    config = asdict(CollectionConfig(target_asset_id='target_object/062_plasticbox/base0'))
    path = job/'config.json';path.write_text(json.dumps(config))
    original = path.read_bytes()
    apply_scene_profile(root,job)
    assert path.read_bytes() == original
    profile = {'version':'test','overrides':{'instruction_name_style':'plain',
        'target_random_anchor':True,'target_yaw_range_deg':180.}}
    (root/'scene_overrides.json').write_text(json.dumps(profile))
    apply_scene_profile(root,job)
    applied = CollectionConfig.load(path)
    assert applied.target_random_anchor and applied.instruction_name_style == 'plain'
    assert json.loads((job/'config_before_scene_overrides.json').read_text()) == json.loads(original)
    assert json.loads((job/'scene_overrides.json').read_text()) == profile
    benchmark = tmp_path/'benchmark';bench_job=benchmark/'trial';bench_job.mkdir(parents=True)
    (bench_job/'config.json').write_bytes(original)
    apply_scene_profile(benchmark,bench_job)
    assert (bench_job/'config.json').read_bytes() == original


def test_scene_profile_cannot_override_attempt_budget(tmp_path):
    import json
    from extdex_data_collection.autonomous.objects.scene_profile import apply_scene_profile
    (tmp_path/'scene_overrides.json').write_text(json.dumps({'overrides':{'max_attempts':1}}))
    with pytest.raises(ValueError,match='Unsupported scene overrides'):
        apply_scene_profile(tmp_path,tmp_path/'uncreated_job')


def test_joint_pickup_and_distractors_share_front_workspace_without_fixed_order():
    import importlib.util
    from pathlib import Path
    from extdex_data_collection.autonomous.objects.scene_layout import sample_pickup_group
    path = Path(__file__).resolve().parents[3]/'ExtrinsicDexterity/ExtrinsicDexterity/envs/spawn_pose.py'
    spec = importlib.util.spec_from_file_location('standalone_spawn_pose', path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    bounds = [[-.05,-.04,-.04],[.05,.04,.04]]
    assets = [dict(asset_id=str(i),bounds=bounds) for i in range(8)]
    robot = np.array([0.,0.,.92])
    surface_center, surface_size = [1.,.65,.91], [2.2,1.7,.02]
    protected = [np.array([[-.25,-.25],[.25,.25]]), np.array([[1.1,-.1],[1.4,.2]])]
    orders, nearest, xs, ys, counts = set(), set(), [], [], set()
    for seed in range(60):
        args = (assets,corners(bounds),[1,0,0,0],surface_center,surface_size,
                [1,0,0,0],.92,robot,protected,(3,5),.1,seed)
        pickup, clutter, layout = sample_pickup_group(*args)
        assert (pickup,clutter,layout) == sample_pickup_group(*args)
        orders.add(layout['source_insertion_index']);counts.add(len(clutter))
        items = [pickup,*clutter]
        nearest.add(int(np.argmin([np.linalg.norm(p['position'][:2]) for p in items])) == 0)
        xs.append(pickup['position'][0]);ys.append(pickup['position'][1])
        occupied = list(protected)
        for item in items:
            x,y = item['position'][:2]
            assert .25 <= x <= .75 and -.65 <= y <= .65 and np.hypot(x,y) <= .80
            assert supported(item['bounds'],item['position'],item['yaw_rad'],surface_center,surface_size,[1,0,0,0])
            assert all(clearance(item['footprint'],b) >= .11-1e-12 for b in occupied)
            occupied.append(item['footprint'])
        constraints = dict(robot_position=robot,forward_range_m=[.25,.75], lateral_range_m=[-.65,.65],
            maximum_xy_radius_m=.80, minimum_gap_m=.1,
            obstacles_xy=protected+[p['footprint'] for p in clutter])
        for reset in range(8):
            pose,yaw = module.sample_supported_pose(np.random.default_rng(seed*8+reset),
                [*pickup['position'],*pickup['quaternion']],corners(bounds),surface_center,surface_size,
                [1,0,0,0],.1,180,pickup_constraints=constraints)
            assert np.max(np.abs(pose[:2]-pickup['position'][:2])) <= .1
            assert .25 <= pose[0] <= .75 and np.linalg.norm(pose[:2]) <= .80
            total_yaw = Rotation.from_quat(pose[[4,5,6,3]]).as_euler('xyz')[2]
            assert all(clearance(footprint(bounds,pose[:3],total_yaw),b) >= .1 for b in constraints['obstacles_xy'])
    assert orders == set(range(6))
    assert nearest == {True,False}
    assert counts == {3,4,5}
    assert np.ptp(xs) > .3 and np.ptp(ys) > .5


def test_shared_pickup_requires_pose_randomization_and_clutter():
    with pytest.raises(ValueError,match='shared_pickup requires'):
        CollectionConfig(distractor_layout='shared_pickup')
    with pytest.raises(ValueError,match='Unknown distractor_layout'):
        CollectionConfig(distractor_layout='guess')


@pytest.mark.parametrize('source_nearer', [False, True])
def test_closer_pickup_workspace_applies_equally_to_source_and_clutter(source_nearer):
    from extdex_data_collection.autonomous.objects.scene_layout import sample_pickup_group
    bounds = [[-.04,-.03,-.04],[.04,.03,.04]]
    assets = [dict(asset_id=str(i),bounds=bounds) for i in range(8)]
    robot = np.array([1.,-3.,.92])
    surface, size = [2.,-2.5,.91], [2.2,1.7,.02]
    protected = [np.array([[.75,-3.25],[1.25,-2.75]])]
    workspace = dict(forward_range_m=[.25,.65], lateral_range_m=[-.55,.55], maximum_xy_radius_m=.70)
    source_workspace = dict(workspace, forward_range_m=[.25,.55], maximum_xy_radius_m=.65) if source_nearer else None
    for seed in range(12):
        args = (assets,corners(bounds),[1,0,0,0],surface,size,[1,0,0,0],.92,
                robot,protected,(3,5),.1,seed)
        pickup,clutter,layout=sample_pickup_group(*args,workspace=workspace,source_workspace=source_workspace)
        assert (pickup,clutter,layout)==sample_pickup_group(*args,workspace=workspace,source_workspace=source_workspace)
        assert layout['version']==('source_nearer_pickup_v1' if source_nearer else 'shared_front_pickup_v3')
        assert all(layout[k]==v for k,v in workspace.items())
        if source_nearer:
            assert layout['source_workspace']==source_workspace
            x,y=np.asarray(pickup['position'][:2])-robot[:2]
            assert .25<=x<=.55 and np.hypot(x,y)<=.65
        occupied=list(protected)
        for item in [pickup,*clutter]:
            x,y=np.asarray(item['position'][:2])-robot[:2]
            assert .25<=x<=.65 and -.55<=y<=.55 and np.hypot(x,y)<=.70
            assert supported(item['bounds'],item['position'],item['yaw_rad'],surface,size,[1,0,0,0])
            assert all(clearance(item['footprint'],other)>=.11-1e-12 for other in occupied)
            occupied.append(item['footprint'])


def test_rolling_can_clearance_is_reserved_without_moving_clutter_off_counter():
    from extdex_data_collection.autonomous.objects.scene_layout import sample_pickup_group
    bounds = [[-.0795,-.0365,-.0365],[.0795,.0365,.0365]]
    assets = [dict(asset_id=str(i), bounds=[[-.025,-.025,-.03],[.025,.025,.03]]) for i in range(8)]
    center, size, robot = [2.75,-3.175,.91], [1.90,.65,.02], [1.913538,-3.29308,.92]
    workspace = dict(forward_range_m=[.25,.65], lateral_range_m=[-.55,.55], maximum_xy_radius_m=.70)
    source_workspace = dict(workspace, forward_range_m=[.25,.55], maximum_xy_radius_m=.65)
    for seed in range(8):
        pickup, clutter, layout = sample_pickup_group(assets, corners(bounds), [1,0,0,0],
            center, size, [1,0,0,0], .92, robot, [], (3,5), .1, seed,
            workspace=workspace, source_workspace=source_workspace, source_table_margin_m=.15)
        assert supported(pickup['bounds'], pickup['position'], pickup['yaw_rad'], center, size, [1,0,0,0], margin=.15)
        assert layout['source_table_margin_m'] == .15
        assert 3 <= len(clutter) <= 5
        assert all(supported(item['bounds'],item['position'],item['yaw_rad'],center,size,[1,0,0,0]) for item in clutter)
