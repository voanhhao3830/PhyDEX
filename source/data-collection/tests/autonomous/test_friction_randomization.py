"""Run the real friction term against shaped PhysX buffers without starting Kit."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


class ManagerTerm:
    def __init__(self, cfg, env):
        pass


class View:
    def __init__(self, materials):
        self.materials = materials.clone()
        self.writes = 0

    def get_material_properties(self):
        return self.materials.clone()

    def set_material_properties(self, materials, ids):
        assert ids.device.type == 'cpu'
        self.materials[ids] = materials[ids]
        self.writes += 1


@pytest.fixture
def implementation():
    path = Path(__file__).resolve().parents[3] / 'ExtrinsicDexterity/ExtrinsicDexterity/envs/randomization.py'
    names = ('randomize_object_friction', 'configure_object_friction', 'configure_collection_friction')
    nodes = [n for n in ast.parse(path.read_text()).body if getattr(n, 'name', '') in names]
    ns = dict(torch=torch, math=math, ManagerTermBase=ManagerTerm, EventTerm=SimpleNamespace,
              ManagerBasedEnv=SimpleNamespace, SceneEntityCfg=lambda name: SimpleNamespace(name=name))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def setup(ns, seed=71, bounds=(.5, 1.5)):
    authored = torch.tensor([[[.8, .6, .1], [.6, .3, .2]]] * 3)
    view = View(authored)
    robot = View(torch.tensor([[[1., .9, 0.]]] * 3))
    scene = {'object': SimpleNamespace(root_physx_view=view), 'robot': SimpleNamespace(root_physx_view=robot)}
    env = SimpleNamespace(scene=scene, cfg=SimpleNamespace(seed=seed))
    asset = SimpleNamespace(name='object')
    term = ns['randomize_object_friction'](SimpleNamespace(params={'asset_cfg': asset, 'scale_range': bounds}), env)
    return term, env, asset, view, authored, robot


def test_one_object_scale_preserves_other_objects_restitution_and_global_rng(implementation):
    torch.manual_seed(27)
    rng = torch.get_rng_state().clone()
    term, env, asset, view, authored, robot = setup(implementation)
    term(env, torch.tensor([0, 2]), (.5, 1.5), asset)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(view.materials[1], authored[1])
    assert torch.equal(view.materials[..., 2], authored[..., 2])
    scales = view.materials[[0, 2], :, :2] / authored[[0, 2], :, :2]
    assert scales.min() >= .5 and scales.max() <= 1.5
    assert torch.allclose(scales, scales[:, :1, :1].expand_as(scales))
    assert (view.materials[..., 0] >= view.materials[..., 1]).all()
    assert robot.writes == 0


def test_repeated_resets_are_bounded_not_compounded_and_reproducible(implementation):
    a = setup(implementation); b = setup(implementation)
    seen = set()
    for _ in range(100):
        for term, env, asset, view, authored, robot in (a, b):
            term(env, None, (.5, 1.5), asset)
            ratios = view.materials[..., :2] / authored[..., :2]
            assert ratios.min() >= .5 - 1e-6 and ratios.max() <= 1.5 + 1e-6
        assert torch.equal(a[3].materials, b[3].materials)
        seen.add(float(a[3].materials[0, 0, 0]))
    assert 10 < len(seen) <= 64


def test_identity_range_and_empty_reset(implementation):
    term, env, asset, view, authored, _ = setup(implementation, bounds=(1., 1.))
    term(env, [], (1., 1.), asset)
    assert view.writes == 0
    term(env, None, (1., 1.), asset)
    assert torch.equal(view.materials, authored)


def test_region_uses_subset_of_original_collection_buckets(implementation):
    term, env, asset, view, authored, _ = setup(implementation, bounds=(.8, 1.2))
    original = torch.linspace(.8, 1.2, 64)
    seen = set()
    for _ in range(50):
        term(env, None, (.8, 1.2), asset, bucket_index_range=(32, 64))
        scales = view.materials[:, 0, 0]/authored[:, 0, 0]
        differences = (scales[:, None]-original[None]).abs()
        indices = differences.argmin(1)
        assert (differences.min(1).values < 1e-6).all()
        assert (indices >= 32).all()
        seen.update(indices.tolist())
    assert len(seen) > 25
    assert torch.equal(view.materials[..., 2], authored[..., 2])


def test_ignored_material_write_fails_readback_check(implementation):
    term, env, asset, view, authored, _ = setup(implementation, bounds=(.5, .5))
    view.set_material_properties = lambda *args: None
    with pytest.raises(RuntimeError, match='readback mismatch'):
        term(env, None, (.5, .5), asset)


@pytest.mark.parametrize('bounds', [(0, 1), (-1, 2), (2, 1), (1,), [1, float('nan')], [1, float('inf')], 'bad'])
def test_bad_shared_ranges_rejected(implementation, bounds):
    with pytest.raises(ValueError, match='friction_scale_range'):
        implementation['configure_object_friction'](SimpleNamespace(events=SimpleNamespace()),
                                                    {'friction_scale_range': bounds}, ['object'])


def test_collection_uses_shared_yaml_range_and_changes_only_source(implementation):
    implementation['load_config'] = lambda: SimpleNamespace(target_object=SimpleNamespace(
        values={'friction_scale_range': [.7, 1.2], 'friction_enabled': False}))
    cfg = SimpleNamespace(events=SimpleNamespace(existing='untouched'))
    implementation['configure_collection_friction'](cfg)
    assert set(vars(cfg.events)) == {'existing', 'dr_friction_manipulated_object'}
    event = cfg.events.dr_friction_manipulated_object
    assert event.params['scale_range'] == (.7, 1.2)
    assert event.params['asset_cfg'].name == 'manipulated_object'
    assert event.mode == 'reset'


@pytest.mark.parametrize('value', [1, None, 'true'])
def test_collection_requires_explicit_boolean(value):
    from extdex_data_collection.autonomous.config import CollectionConfig
    with pytest.raises(ValueError, match='object_friction_randomization'):
        CollectionConfig(object_friction_randomization=value)


@pytest.mark.parametrize('enabled', [False, True])
def test_domain_yaml_switch_targets_dynamic_objects_only(implementation, enabled):
    path = Path(__file__).resolve().parents[3] / 'ExtrinsicDexterity/ExtrinsicDexterity/envs/randomization.py'
    names = ('apply_domain_randomization', '_rigid_object_names', '_is_kinematic', '_term_randomizing', '_term_name')
    nodes = [n for n in ast.parse(path.read_text()).body if getattr(n, 'name', '') in names]
    class Rigid:
        def __init__(self, kinematic=False):
            self.spawn = SimpleNamespace(rigid_props=SimpleNamespace(kinematic_enabled=kinematic))
    class Group:
        def __init__(self, values):
            self.values = values
        def get(self, key, default):
            return self.values.get(key, default)
    target = Group({'friction_enabled': enabled, 'friction_scale_range': [.6, 1.4]})
    settings = SimpleNamespace(enabled=True, target_object=target, light=None, camera=None, robot=None,
                               active=lambda group: group is target)
    implementation.update(DomainRandomizationCfg=SimpleNamespace, RigidObjectCfg=Rigid,
        mdp=SimpleNamespace(reset_root_state_uniform=object(), randomize_rigid_body_mass=object()))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), implementation)
    cfg = SimpleNamespace(scene=SimpleNamespace(object=Rigid(), table=Rigid(True), robot=object()),
                          events=SimpleNamespace())
    implementation['apply_domain_randomization'](cfg, settings)
    names = [n for n in vars(cfg.events) if n.startswith('dr_friction_')]
    assert names == (['dr_friction_object'] if enabled else [])
