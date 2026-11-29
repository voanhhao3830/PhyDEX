"""Collection wiring tests using the real event builder without starting Kit."""
import ast
import dataclasses
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest

from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.objects.scene_randomization import configure_scene_randomization


@dataclasses.dataclass
class Light:
    intensity: float = 1000.0

    def replace(self, **values):
        return dataclasses.replace(self, **values)


class Camera(NS):
    pass


@pytest.fixture
def scene(monkeypatch):
    source = Path(__file__).resolve().parents[3] / 'ExtrinsicDexterity/ExtrinsicDexterity/envs/randomization.py'
    names = {'GroupCfg', 'DomainRandomizationCfg', 'apply_domain_randomization',
             '_fixed_camera_names', '_light_prim_paths'}
    nodes = [n for n in ast.parse(source.read_text()).body if getattr(n, 'name', '') in names]
    module = ModuleType('ExtrinsicDexterity.envs.randomization')
    module.__dict__.update(dataclass=dataclasses.dataclass, field=dataclasses.field,
        math=math, CameraCfg=Camera, LightCfg=Light, EventTerm=NS, SceneEntityCfg=lambda name: NS(name=name),
        ROBOT_ENTITY='robot', mdp=NS(reset_joints_by_offset=object()), randomize_camera_pose=object())
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), module.__dict__)
    monkeypatch.setitem(sys.modules, 'isaaclab.sim', NS(LightCfg=Light))
    return NS(scene=NS(robot=NS(), left=Camera(prim_path='/env/Left'),
        right=Camera(prim_path='/env/Right'),
        wrist=Camera(prim_path='/env/Wrist', mount_body_name='wrist'),
        light=NS(spawn=Light())), events=NS(source_pose=object()),
        rewards=NS(task_context=NS(func=NS(arm_joint_names=['arm1', 'arm2']))))


def enabled(**values):
    return CollectionConfig(robot_state_randomization=True, camera_randomization=True,
                            lighting_randomization=True, randomize_conditions=False, **values)


def test_enabled_groups_preserve_source_events_and_only_jitter_arm_and_fixed_cameras(scene):
    source_event, original_light = scene.events.source_pose, scene.scene.light.spawn
    configure_scene_randomization(scene, enabled())
    assert scene.events.source_pose is source_event
    assert set(vars(scene.events)) == {'source_pose', 'dr_camera_left', 'dr_camera_right', 'dr_robot_joints'}
    assert scene.events.dr_robot_joints.params['asset_cfg'].joint_names == ['arm1', 'arm2']
    assert scene.events.dr_robot_joints.params['velocity_range'] == (0., 0.)
    assert scene.events.dr_camera_left.params['position_range_m'] == .05
    assert scene.num_rerenders_on_reset == 1
    assert original_light.intensity == 1000  # configuration copy avoids changing the task defaults
    assert 500 <= scene.scene.light.spawn.intensity <= 1500
    assert scene.episode_task['scene_randomization']['lights']['light']['intensity'] == scene.scene.light.spawn.intensity


def test_default_configuration_does_not_enable_scene_randomization(scene):
    configure_scene_randomization(scene, CollectionConfig())
    assert set(vars(scene.events)) == {'source_pose'}
    assert scene.scene.light.spawn.intensity == 1000
    assert not hasattr(scene, 'episode_task')


def test_tiled_camera_conversion_cannot_randomize_a_registered_wrist_mount(scene):
    del scene.scene.wrist.mount_body_name
    scene.camera_mounts = {'wrist': {'body_name': 'wrist'}}
    configure_scene_randomization(scene, enabled())
    assert not hasattr(scene.events, 'dr_camera_wrist')
    assert scene.scene.wrist.mount_body_name == 'wrist'


def test_lighting_samples_are_seeded_and_do_not_touch_global_rng(scene):
    import random
    initial_rng = random.getstate()
    intensities = []
    for seed in (42, 43, 42):
        scene.scene.light.spawn = Light()
        configure_scene_randomization(scene, enabled(seed=seed))
        intensities.append(scene.scene.light.spawn.intensity)
    assert intensities[0] == intensities[2] != intensities[1]
    assert random.getstate() == initial_rng


def test_rigid_profile_applies_to_saved_job_and_keeps_source_physics(tmp_path):
    from extdex_data_collection.autonomous.objects.scene_profile import apply_scene_profile
    root = Path(__file__).resolve().parents[2]
    policy = json.loads((root/'configs/autonomous/uniform_object_scene_randomization.json').read_text())
    (tmp_path/'scene_overrides.json').write_text(json.dumps(policy))
    folder = tmp_path/'batch_0'; folder.mkdir()
    before = CollectionConfig(randomize_conditions=False, object_mass_randomization=True,
                              object_pose_randomization=True, com_mode='geometry')
    (folder/'config.json').write_text(json.dumps(dataclasses.asdict(before)))
    apply_scene_profile(tmp_path, folder)
    after = CollectionConfig.load(folder/'config.json')
    assert after.robot_state_randomization and after.camera_randomization and after.lighting_randomization
    assert after.object_mass_randomization and after.object_pose_randomization
    assert not after.randomize_conditions and after.com_mode == 'geometry'


@pytest.mark.parametrize('values', [
    {'camera_randomization': 'true'}, {'robot_state_randomization': 1},
    {'lighting_randomization': 'false'}, {'camera_position_range_m': -1},
    {'camera_fov_range_deg': float('nan')}, {'robot_joint_position_range_rad': float('inf')},
    {'light_intensity_scale_range': [1.5, .5]},
])
def test_invalid_scene_randomization_settings_rejected(values):
    with pytest.raises(ValueError):
        CollectionConfig(**values)
