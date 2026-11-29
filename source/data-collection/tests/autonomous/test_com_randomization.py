"""Exercise project CoM randomization with both PhysX tensor layouts, without Kit."""
import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


class ManagerTerm:
    def __init__(self, cfg, env):
        self.cfg, self.env = cfg, env


class PhysicsView:
    def __init__(self, coms):
        self.coms = coms.clone()

    def get_coms(self):
        return self.coms.clone()

    def set_coms(self, coms, ids):
        assert coms.shape == self.coms.shape
        assert ids.device.type == "cpu"
        self.coms[ids] = coms[ids]


@pytest.fixture
def randomizer():
    source = (Path(__file__).resolve().parents[3] /
              "ExtrinsicDexterity/ExtrinsicDexterity/envs/randomization.py")
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "randomize_center_of_mass")
    # Execute the production class; only the simulator's configuration types are stubbed.
    namespace = dict(torch=torch, math=math, __package__='com_test', ManagerTermBase=ManagerTerm, EventTerm=SimpleNamespace,
                     ManagerBasedEnv=SimpleNamespace, SceneEntityCfg=SimpleNamespace)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[cls.name]


def setup(randomizer, shape, body_ids=slice(None)):
    authored = torch.zeros(shape)
    authored[..., :3] = torch.tensor([.001, -.002, .003])
    authored[..., 3:] = torch.tensor([0., 0., .6, .8])
    view = PhysicsView(authored)
    asset_cfg = SimpleNamespace(name="object", body_ids=body_ids)
    env = SimpleNamespace(scene={"object": SimpleNamespace(root_physx_view=view)})
    term = randomizer(SimpleNamespace(params={"asset_cfg": asset_cfg}), env)
    return term, env, asset_cfg, view, authored


@pytest.mark.parametrize("shape", [(3, 7), (3, 2, 7)])
def test_offsets_support_both_layouts_and_never_accumulate(randomizer, shape):
    term, env, asset, view, authored = setup(randomizer, shape)
    for _ in range(20):
        term(env, None, {"x": (.005, .005), "z": (-.004, -.004)}, asset)
        expected = authored.clone()
        expected[..., 0] += .005
        expected[..., 2] -= .004
        assert torch.equal(view.coms, expected)


@pytest.mark.parametrize("shape", [(3, 7), (3, 2, 7)])
def test_partial_reset_preserves_other_slots_and_inertia_rotations(randomizer, shape):
    term, env, asset, view, authored = setup(randomizer, shape)
    term(env, torch.tensor([2, 0]), {axis: (-.005, .005) for axis in "xyz"}, asset)
    assert torch.equal(view.coms[1], authored[1])
    assert torch.equal(view.coms[..., 3:], authored[..., 3:])
    assert (view.coms[..., :3] - authored[..., :3]).abs().max() <= .005
    assert not torch.equal(view.coms[0, ..., :3], authored[0, ..., :3])


def test_articulation_body_selection_is_respected(randomizer):
    term, env, asset, view, authored = setup(randomizer, (3, 3, 7), body_ids=[1])
    term(env, torch.tensor([1]), {"y": (.005, .005)}, asset)
    expected = authored.clone()
    expected[1, 1, 1] += .005
    assert torch.equal(view.coms, expected)


def test_zero_range_restores_nominal_position_and_empty_reset_is_noop(randomizer):
    term, env, asset, view, authored = setup(randomizer, (3, 7))
    term(env, None, {"x": (.005, .005)}, asset)
    term(env, [], {}, asset)
    assert not torch.equal(view.coms, authored)
    term(env, None, {}, asset)
    assert torch.equal(view.coms, authored)


def test_domain_randomization_uses_the_shape_aware_term():
    source = (Path(__file__).resolve().parents[3] /
              "ExtrinsicDexterity/ExtrinsicDexterity/envs/randomization.py")
    tree = ast.parse(source.read_text())
    apply = next(node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "apply_domain_randomization")
    callbacks = [keyword.value for node in ast.walk(apply) if isinstance(node, ast.Call)
                 for keyword in node.keywords if keyword.arg == "func"]
    assert any(isinstance(value, ast.Name) and value.id == "randomize_center_of_mass" for value in callbacks)
    assert not any(isinstance(value, ast.Attribute) and value.attr == "randomize_rigid_body_com"
                   for value in callbacks)


def test_seed_reproduces_offsets_and_nominal_is_available_for_recording(randomizer):
    term, env, asset, view, authored = setup(randomizer, (3, 7))
    ranges = {axis: (-.005, .005) for axis in 'xyz'}
    torch.manual_seed(712); term(env, None, ranges, asset)
    first = view.coms.clone()
    torch.manual_seed(712); term(env, None, ranges, asset)
    assert torch.equal(view.coms, first)
    assert torch.equal(env.scene['object']._extdex_nominal_com, authored)


def test_collector_com_opt_in_does_not_enable_mass_or_pose_randomization():
    source = Path(__file__).resolve().parents[3]/'ExtrinsicDexterity/ExtrinsicDexterity/envs/randomization.py'
    node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'configure_collection_com')
    marker = object()
    namespace = dict(EventTerm=SimpleNamespace, SceneEntityCfg=lambda name: SimpleNamespace(name=name),
                     randomize_center_of_mass=marker)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    configure = namespace['configure_collection_com']
    cfg = SimpleNamespace(events=SimpleNamespace())
    configure(cfg, 0.)
    assert not vars(cfg.events)
    configure(cfg, .005)
    assert list(vars(cfg.events)) == ['dr_com_manipulated_object']
    event = cfg.events.dr_com_manipulated_object
    assert event.func is marker and event.mode == 'reset'
    assert event.params['asset_cfg'].name == 'manipulated_object'
    assert event.params['com_range'] == {a: (-.005, .005) for a in 'xyz'}
    with pytest.raises(ValueError):
        configure(SimpleNamespace(payload_body_names=('shell', 'weight')), .005)


@pytest.mark.parametrize('span', [-.001, float('nan'), float('inf')])
def test_invalid_collection_com_range_rejected(span):
    from extdex_data_collection.autonomous.config import CollectionConfig
    with pytest.raises(ValueError, match='com_range_m'):
        CollectionConfig(com_range_m=span)


@pytest.mark.parametrize('options', [dict(com_mode='dynamic'), dict(com_size_fraction=0),
    dict(com_size_fraction=.6), dict(com_size_fraction=float('nan')),
    dict(com_max_offset_m=0), dict(com_max_offset_m=float('inf'))])
def test_invalid_geometry_com_configuration(options):
    from extdex_data_collection.autonomous.config import CollectionConfig
    with pytest.raises(ValueError, match='com_'):
        CollectionConfig(**options)


def geometry_term(randomizer, monkeypatch, nominal=None):
    # Distinct geometry and off-centre authored COM in each environment.
    bounds = torch.tensor([[[-.01, -.10, -.03], [.01, .10, .03]],
                           [[-.05, -.04, -.02], [.05, .04, .02]]])
    stage = SimpleNamespace(GetPrimAtPath=lambda path: int(path))
    monkeypatch.setitem(sys.modules, 'isaaclab.sim', SimpleNamespace(get_current_stage=lambda: stage))
    monkeypatch.setitem(sys.modules, 'com_test.com_geometry', SimpleNamespace(collision_bounds_m=lambda i: bounds[i].tolist()))
    authored = torch.tensor([[.009, 0., 0., 0., 0., .6, .8], [0., 0., 0., 0., 0., 0., 1.]]) if nominal is None else nominal
    view = PhysicsView(authored); view.prim_paths = ['0', '1']
    asset = SimpleNamespace(name='object', body_ids=slice(None))
    obj = SimpleNamespace(root_physx_view=view)
    env = SimpleNamespace(scene={'object': obj})
    params = dict(asset_cfg=asset, com_mode='geometry', com_size_fraction=.15, com_max_offset_m=.015)
    term = randomizer(SimpleNamespace(params=params), env)
    return term, env, asset, view, authored, bounds


def test_geometry_ranges_scale_cap_and_guard_nominal_clearance(randomizer, monkeypatch):
    term, env, asset, view, authored, bounds = geometry_term(randomizer, monkeypatch)
    half = torch.tensor([[.0008, .015, .009], [.015, .012, .006]])
    torch.testing.assert_close(env.scene['object']._extdex_com_half_ranges_m, half)
    for _ in range(100):
        term(env, [1, 0], {}, asset, com_mode='geometry')
        assert ((view.coms[:, :3] - authored[:, :3]).abs() <= half + 1e-8).all()
        assert (view.coms[:, :3] > bounds[:, 0]).all()
        assert (view.coms[:, :3] < bounds[:, 1]).all()
        assert torch.equal(view.coms[:, 3:], authored[:, 3:])
    previous = view.coms.clone()
    term(env, [1], {}, asset, com_mode='geometry')
    assert torch.equal(view.coms[0], previous[0])
    torch.manual_seed(712); term(env, None, {}, asset, com_mode='geometry')
    first = view.coms.clone()
    torch.manual_seed(712); term(env, None, {}, asset, com_mode='geometry')
    assert torch.equal(first, view.coms)


def test_geometry_rejects_nominal_com_outside_object(randomizer, monkeypatch):
    nominal = torch.zeros(2, 7); nominal[:, 0] = 1.
    with pytest.raises(ValueError, match='Authored COM'):
        geometry_term(randomizer, monkeypatch, nominal)


def test_com_readback_failure_is_not_silent(randomizer):
    term, env, asset, view, authored = setup(randomizer, (3, 7))
    view.set_coms = lambda *args: None
    with pytest.raises(RuntimeError, match='readback mismatch'):
        term(env, None, {'x': (.005, .005)}, asset)
