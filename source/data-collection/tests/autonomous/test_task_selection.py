"""Unified task selection without importing the simulator."""
from pathlib import Path
import pytest
from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.task_selection import resolve_selection

CONFIG = Path(__file__).resolve().parents[2]/'configs/autonomous/collection.yaml'

@pytest.mark.parametrize('obj,tag', [
    ('uniform/coffee_box/base6', 'rigid_object-coffee_box-base6'),
    ('irregular/drill/base0', 'irregular_object-drill-base0'),
    ('dynamic/scissors', 'ScissorsRobocasa'),
])
@pytest.mark.parametrize('destination', ['static','multiple','dynamic'])
def test_nine_combinations(obj,tag,destination):
    cfg = CollectionConfig.load(CONFIG, object=obj, destination=destination, scene='10-5')
    assert tag in cfg.task and 'Robocasa-10-5' in cfg.task
    assert ('MovingTarget' in cfg.task) == (destination == 'dynamic')
    assert cfg.motion_source == 'curobo' and cfg.throw_bank_mode == 'off'
    assert cfg.destination_count == (2 if destination == 'multiple' else 1)
    if destination == 'multiple':
        assert cfg.destination_pool and not cfg.target_pool
        assert cfg.instruction_name_style == 'plain'

@pytest.mark.parametrize('kwargs', [dict(object='unknown/thing/base0'),
    dict(object='uniform/drill'), dict(scene='0-8'), dict(destination='other'),
    dict(object='dynamic/stapler',destination='dynamic')])
def test_invalid_selection_fails_before_simulator(kwargs):
    with pytest.raises(ValueError): CollectionConfig.load(CONFIG, **kwargs)

def test_explicit_task_cannot_conflict_with_selector():
    with pytest.raises(ValueError,match='not both'):
        resolve_selection(dict(object='dynamic/scissors',task='different-task'))

def test_legacy_low_level_config_still_loads():
    values=dict(task='saved-task',motion_source='ik',use_collision_constraint=False)
    assert resolve_selection(values)==values

@pytest.mark.parametrize('mode', ['build', 'reuse'])
def test_release_cannot_enter_removed_throw_bank_backends(mode):
    with pytest.raises(ValueError, match='throw_bank_mode must be off'):
        CollectionConfig(throw_bank_mode=mode)

def test_grasp_cache_digest_is_independent_of_removed_throw_bank_module():
    import hashlib
    import json
    from extdex_data_collection.autonomous.grasping.object_bank import digest
    value = {'asset': 'scissors', 'version': 1}
    expected = hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert digest(value) == expected
