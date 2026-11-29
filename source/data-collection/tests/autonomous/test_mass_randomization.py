"""Exercise relative mass scaling on shaped PhysX buffers without starting Kit."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from extdex_data_collection.autonomous.config import CollectionConfig


class ManagerTerm:
    def __init__(self, cfg, env):
        pass


class View:
    def __init__(self):
        self.masses = torch.tensor([[.195], [.464], [.085]])
        self.inertias = torch.eye(3).reshape(1, 9).repeat(3, 1) * .001
        self.coms = torch.tensor([[.002, -.003, .004, 0., 0., 0., 1.]]).repeat(3, 1)
        self.materials = torch.tensor([[[.5, .4, .1]]]).repeat(3, 1, 1)
        self.writes = []

    def __getattr__(self, name):
        operation, field = name.split('_', 1)
        if operation == 'get':
            return lambda: getattr(self, field).clone()
        if operation != 'set':
            raise AttributeError(name)
        def write(value, ids):
            assert ids.device.type == 'cpu'
            getattr(self, field)[ids] = value[ids]
            self.writes.append(field)
            if field == 'inertias':
                # Model PhysX refactoring the COM frame when inertia is written.
                self.coms[ids, 3:] = torch.tensor([1., 0., 0., 0.])
                # Also exercise position restoration if a backend changes it.
                self.coms[ids, :3] += .01
        return write


@pytest.fixture
def implementation():
    path = Path(__file__).resolve().parents[3]/'ExtrinsicDexterity/ExtrinsicDexterity/envs/randomization.py'
    names = ('randomize_object_mass', 'configure_object_mass', 'configure_collection_mass',
             'apply_domain_randomization', '_is_kinematic', '_rigid_object_names',
             '_term_randomizing', '_term_name')
    nodes = [n for n in ast.parse(path.read_text()).body if getattr(n, 'name', '') in names]
    ns = dict(torch=torch, math=math, ManagerTermBase=ManagerTerm, EventTerm=SimpleNamespace,
              ManagerBasedEnv=SimpleNamespace, DomainRandomizationCfg=SimpleNamespace,
              SceneEntityCfg=lambda name: SimpleNamespace(name=name))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def setup(ns, seed=71, bounds=(.5, 2.)):
    view, robot, target = View(), View(), View()
    env = SimpleNamespace(scene={name: SimpleNamespace(root_physx_view=v) for name, v in
                          [('object', view), ('robot', robot), ('target', target)]},
                          cfg=SimpleNamespace(seed=seed))
    asset = SimpleNamespace(name='object')
    term = ns['randomize_object_mass'](SimpleNamespace(params={
        'asset_cfg': asset, 'scale_range': bounds}), env)
    return term, env, asset, view, robot, target


def test_relative_to_each_asset_scales_inertia_preserves_com_and_other_entities(implementation):
    term, env, asset, view, robot, target = setup(implementation, bounds=(2., 2.))
    masses, inertias, coms, materials = [getattr(view, k).clone() for k in
                                       ('masses', 'inertias', 'coms', 'materials')]
    rng = torch.get_rng_state().clone()
    term(env, torch.tensor([0, 2]), (2., 2.), asset)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.allclose(view.masses[[0, 2]], masses[[0, 2]] * 2)
    assert torch.allclose(view.inertias[[0, 2]], inertias[[0, 2]] * 2)
    assert torch.equal(view.masses[1], masses[1])
    assert torch.equal(view.inertias[1], inertias[1])
    torch.testing.assert_close(view.coms[:, :3], coms[:, :3])
    assert torch.equal(view.coms[[0, 2], 3:], torch.tensor([[1., 0., 0., 0.]]*2))
    assert torch.equal(view.materials, materials)
    assert not robot.writes and not target.writes


def test_resets_do_not_compound_and_sampling_is_reproducible(implementation):
    a, b = setup(implementation), setup(implementation)
    original = a[3].masses.clone()
    for _ in range(30):
        for term, env, asset, view, *_ in (a, b):
            term(env, None, (.5, 2.), asset)
            scale = view.masses / original
            assert scale.min() >= .5 and scale.max() <= 2
        assert torch.equal(a[3].masses, b[3].masses)
    assert torch.equal(a[1].scene['object']._extdex_nominal_mass, original)
    assert not torch.equal(original, a[3].masses)


def test_principal_axis_refactoring_preserves_anisotropic_actor_frame_inertia(implementation):
    class RefactoringView(View):
        def __init__(self):
            super().__init__()
            self.principal = torch.tensor([[.001, .002, .003]]).repeat(3, 1)

        def get_inertias(self):
            # These bodies use rotations about Z. The diagonal moments and COM
            # quaternion jointly define the tensor returned in the actor frame.
            z, w = self.coms[:, 5], self.coms[:, 6]
            rotation = torch.eye(3).repeat(3, 1, 1)
            rotation[:, 0, 0] = rotation[:, 1, 1] = 1 - 2*z*z
            rotation[:, 0, 1], rotation[:, 1, 0] = -2*z*w, 2*z*w
            return (rotation @ torch.diag_embed(self.principal) @ rotation.transpose(-1, -2)).reshape(3, 9)

        def set_inertias(self, values, ids):
            # PhysX may exchange X/Y principal axes while retaining the same
            # actor-frame tensor. Resetting only its quaternion breaks that tensor.
            self.principal[ids] = values.reshape(3, 3, 3).diagonal(dim1=-2, dim2=-1)[ids][:, [1, 0, 2]]
            self.coms[ids, 3:] = torch.tensor([0., 0., 2**-.5, 2**-.5])

    view = RefactoringView()
    env = SimpleNamespace(scene={'object': SimpleNamespace(root_physx_view=view)},cfg=SimpleNamespace(seed=71))
    asset = SimpleNamespace(name='object')
    term = implementation['randomize_object_mass'](SimpleNamespace(params={
        'asset_cfg': asset, 'scale_range': (.5, 2.)}), env)
    nominal = view.get_inertias().clone()
    position = view.coms[:, :3].clone()
    for scale in (.5, 2., 1.):
        term(env, None, (scale, scale), asset)
        torch.testing.assert_close(view.get_inertias(), nominal*scale, atol=1e-9, rtol=1e-5)
        assert torch.equal(view.coms[:, :3], position)


def test_identity_and_empty_reset(implementation):
    term, env, asset, view, *_ = setup(implementation, bounds=(1., 1.))
    original = view.masses.clone()
    term(env, [], (1., 1.), asset)
    assert not view.writes
    term(env, None, (1., 1.), asset)
    assert torch.equal(view.masses, original)


@pytest.mark.parametrize('field', ['masses', 'inertias', 'coms'])
def test_ignored_physics_write_is_detected(implementation, field):
    term, env, asset, view, *_ = setup(implementation, bounds=(2., 2.))
    setattr(view, f'set_{field}', lambda *args: None)
    with pytest.raises(RuntimeError, match='readback mismatch'):
        term(env, None, (2., 2.), asset)


@pytest.mark.parametrize('bounds', [(0, 1), (-1, 2), (2, 1), (1,), [1, float('nan')],
                                   [1, float('inf')], 'bad', [True, 2]])
def test_invalid_range_rejected(implementation, bounds):
    with pytest.raises(ValueError, match='mass_scale_range'):
        implementation['configure_object_mass'](SimpleNamespace(events=SimpleNamespace()),
                                                {'mass_scale_range': bounds}, ['object'])


def test_collection_only_changes_source_and_uses_shared_range(implementation):
    implementation['load_config'] = lambda: SimpleNamespace(target_object=SimpleNamespace(
        values={'mass_mode': 'absolute', 'mass_scale_range': [.5, 2.]}))
    cfg = SimpleNamespace(events=SimpleNamespace(existing=object()))
    implementation['configure_collection_mass'](cfg)
    assert set(vars(cfg.events)) == {'existing', 'dr_mass_manipulated_object'}
    event = cfg.events.dr_mass_manipulated_object
    assert event.mode == 'reset' and event.params['scale_range'] == (.5, 2.)
    with pytest.raises(ValueError, match='single rigid'):
        implementation['configure_collection_mass'](SimpleNamespace(payload_body_names=['shell', 'fill']))


@pytest.mark.parametrize('value', [None, 'true', 1])
def test_invalid_collection_flag_rejected(value):
    with pytest.raises(ValueError, match='object_mass_randomization'):
        CollectionConfig(object_mass_randomization=value)


def test_absolute_condition_override_must_be_disabled():
    with pytest.raises(ValueError, match='randomize_conditions=False'):
        CollectionConfig(object_mass_randomization=True)
    assert CollectionConfig(object_mass_randomization=True, randomize_conditions=False).object_mass_randomization


@pytest.mark.parametrize('mode', ['scale', 'absolute'])
def test_general_dr_selects_one_mass_mode_and_skips_static_props(implementation, mode):
    class Rigid:
        def __init__(self, kinematic=False):
            self.spawn = SimpleNamespace(rigid_props=SimpleNamespace(kinematic_enabled=kinematic))
    target = SimpleNamespace(values={'mass_mode': mode, 'mass_scale_range': [.5, 2.]})
    target.get = lambda key, default: target.values.get(key, default)
    settings = SimpleNamespace(enabled=True, target_object=target, light=None, camera=None, robot=None,
                               active=lambda group: group is target)
    legacy = object()
    implementation.update(RigidObjectCfg=Rigid,
        mdp=SimpleNamespace(reset_root_state_uniform=object(), randomize_rigid_body_mass=legacy))
    cfg = SimpleNamespace(scene=SimpleNamespace(object=Rigid(), table=Rigid(True), robot=object()),
                          events=SimpleNamespace())
    implementation['apply_domain_randomization'](cfg, settings)
    assert [n for n in vars(cfg.events) if n.startswith('dr_mass_')] == ['dr_mass_object']
    event = cfg.events.dr_mass_object
    assert event.func is (implementation['randomize_object_mass'] if mode == 'scale' else legacy)
