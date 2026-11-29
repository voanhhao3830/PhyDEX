"""The local dynamic launch policy retains four selected payloads and exact quotas."""
from collections import Counter
import json
from pathlib import Path
from docker.collect_dynamic_batches import prepare, config_for, OBJECTS
from extdex_data_collection.autonomous.config import CollectionConfig


def test_dynamic_batch_plan(tmp_path):
    root=tmp_path/'collection'
    prepare(root)
    plan=json.loads((root/'manifest.json').read_text())
    counts=Counter()
    for cell,n in plan['quotas'].items():counts[cell.split('/')[0]]+=n
    assert set(counts.values())=={1000}
    assert sum(counts.values())==5000
    assert set(plan['source_variant_pools']) == {'cube', 'tennis', 'scissors', 'lighter'}
    assert set(plan['quotas'].values()) == {250}
    assert plan['num_envs_per_gpu']==128 and plan['gpus']==list(range(6))
    for name in OBJECTS:
        cfg=CollectionConfig.load(root/'templates'/f'{name}.json')
        assert cfg.motion_source=='ik' and cfg.grasp_observation=='geometry'
        assert cfg.destination_count==2
        assert cfg.destination_layout == ('original_neighborhood_v2' if name == 'tennis' else 'equal_range_pair_v1')
        assert cfg.destination_require_payload_fit == (name != 'scissors')
        assert not cfg.target_pool
        assert tuple(cfg.compound_mass_scale_range)==(.5,2.)
        assert not cfg.object_pose_randomization and cfg.compound_position_range_m==.1
        assert cfg.capture_profile=='physics' and not cfg.lerobot_only
        assert cfg.container_success_mode=='center_overlap'
        job=dict(category=name,kitchen=7,style=3,seed=800,directory='batch_000001/run_000',conditions=39)
        resolved=config_for(root,job,0)
        assert resolved.task.endswith('Robocasa-7-3') and resolved.num_episodes==39
        assert resolved.success_target is None
