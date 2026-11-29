"""Composite payload properties must include the movable internal ballast."""
import sys
from types import SimpleNamespace

import pytest
import torch

from extdex_data_collection.autonomous.objects.payload import (
    payload_properties, payload_mass, translate_payload_parts, apply_payload_mass, payload_release_state)


def body(mass, position, inertia=None, quaternion=(1., 0., 0., 0.)):
    inertia = torch.eye(3, dtype=torch.float64)*.001 if inertia is None else inertia
    mass = torch.tensor([[mass]], dtype=torch.float64)
    com = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]], dtype=torch.float64)
    state = torch.tensor([[*position, *quaternion, 0., 0., 0., 0., 0., 0.]], dtype=torch.float64)
    return SimpleNamespace(data=SimpleNamespace(root_pos_w=state[:, :3], root_quat_w=state[:, 3:7],
        root_state_w=state, default_mass=mass), root_physx_view=SimpleNamespace(
        get_masses=lambda: mass, get_coms=lambda: com, get_inertias=lambda: inertia.reshape(1, 9)))


def context(shell, weight):
    return SimpleNamespace(object=shell, env=SimpleNamespace(
        cfg=SimpleNamespace(payload_body_names=("shell", "weight")), scene={"shell": shell, "weight": weight}))


@pytest.fixture(autouse=True)
def quaternion_math(monkeypatch):
    def rotation(q):
        if q.ndim > 1:
            return torch.stack([rotation(row) for row in q])
        w,x,y,z=q
        return q.new_tensor([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", SimpleNamespace(matrix_from_quat=rotation))


def test_passive_articulation_combines_both_links_and_release_momentum():
    root = body(.02, (1., 2., 3.))
    masses = torch.tensor([[.02, .04]], dtype=torch.float64)
    root.root_physx_view.get_masses = lambda: masses
    inertias = torch.diag_embed(torch.tensor([[[.001, .001, .001], [.002, .003, .004]]], dtype=torch.float64))
    root.root_physx_view.get_inertias = lambda: inertias
    root.data.body_quat_w = torch.tensor([[[1., 0., 0., 0.], [2**-.5, 0., 0., 2**-.5]]], dtype=torch.float64)
    root.data.body_com_pos_w = torch.tensor([[[1., 2., 3.], [1.03, 2., 3.]]], dtype=torch.float64)
    root.data.body_com_lin_vel_w = torch.tensor([[[1., 0., 0.], [0., 2., 0.]]], dtype=torch.float64)
    ctx = SimpleNamespace(object=root, env=SimpleNamespace(cfg=SimpleNamespace(payload_articulation=True)))
    mass, center, inertia = payload_properties(ctx)
    assert payload_mass(ctx) == pytest.approx(.06)
    assert float(mass) == pytest.approx(.06)
    torch.testing.assert_close(center, torch.tensor([.02, 0., 0.], dtype=torch.float64))
    torch.testing.assert_close(inertia, torch.diag(torch.tensor([.004, .003012, .005012], dtype=torch.float64)))
    state = payload_release_state(ctx)
    torch.testing.assert_close(state[:3], torch.tensor([1.02, 2., 3.], dtype=torch.float64))
    torch.testing.assert_close(state[7:10], torch.tensor([1/3, 4/3, 0.], dtype=torch.float64))


def test_slider_six_cm_travel_shifts_com_four_cm_without_changing_total_mass():
    shell = body(.1, (2., -3., 1.))
    centers = []
    for z in (-.03, .03):
        ctx = context(shell, body(.2, (2., -3., 1.+z)))
        mass, center, inertia = payload_properties(ctx)
        assert payload_mass(ctx) == pytest.approx(.3)
        assert float(mass) == pytest.approx(.3)
        assert center[2] == pytest.approx(2*z/3)
        # Parallel-axis contribution is mu*d^2, where mu=m1*m2/(m1+m2).
        torch.testing.assert_close(inertia.diag(), torch.tensor([.00206, .00206, .002], dtype=torch.float64))
        centers.append(center)
    assert centers[1][2]-centers[0][2] == pytest.approx(.04)


def test_combined_properties_are_in_shell_axes_after_whole_assembly_rotation():
    q=(2**-.5, 0., 2**-.5, 0.)
    ctx = context(body(.1,(4.,2.,3.), quaternion=q), body(.2,(4.03,2.,3.), quaternion=q))
    _, center, _ = payload_properties(ctx)
    torch.testing.assert_close(center, torch.tensor([0.,0.,.02], dtype=torch.float64), atol=1e-12, rtol=0)


def test_inertia_rotates_individual_bodies_before_combining():
    shell = body(.1, (0.,0.,0.))
    weight = body(.2, (0.,0.,0.), torch.diag(torch.tensor([1.,2.,3.],dtype=torch.float64)),
                  (2**-.5,0.,0.,2**-.5))
    _, _, inertia = payload_properties(context(shell,weight))
    torch.testing.assert_close(inertia.diag(), torch.tensor([2.001,1.001,3.001],dtype=torch.float64))


def test_mass_override_scales_both_bodies_with_nominal_ratio(monkeypatch):
    calls=[]
    monkeypatch.setitem(sys.modules, "extdex_data_collection.autonomous.collection.throwing", SimpleNamespace(
        apply_mass=lambda obj,mass,env_id: calls.append((obj,mass,env_id))))
    shell,weight=body(.1,(0.,0.,0.)),body(.2,(0.,0.,-.03))
    apply_payload_mass(context(shell,weight), .6)
    assert [x[1] for x in calls] == pytest.approx([.2,.4])


def test_position_override_translates_internal_weight_without_recentering_it():
    shell,weight=body(.1,(1.,2.,3.)),body(.2,(1.,2.,2.97))
    saved=[]
    weight.write_root_pose_to_sim=lambda pose,env_ids: saved.append(pose)
    translate_payload_parts(context(shell,weight),torch.tensor([.2,-.1,0.]))
    torch.testing.assert_close(saved[0][0,:3],torch.tensor([1.2,1.9,2.97],dtype=torch.float64))


def test_existing_single_body_properties_unchanged():
    shell=body(.35,(1.,2.,3.))
    mass,center,inertia=payload_properties(SimpleNamespace(object=shell))
    assert float(mass)==pytest.approx(.35)
    torch.testing.assert_close(center,torch.zeros(3,dtype=torch.float64))
    torch.testing.assert_close(inertia,torch.eye(3,dtype=torch.float64)*.001)


def test_release_feedback_uses_combined_linear_momentum():
    shell,weight=body(.1,(1.,2.,3.)),body(.2,(1.,2.,3.03))
    shell.data.root_state_w[0,7:10]=torch.tensor([1.,0.,0.])
    weight.data.root_state_w[0,7:10]=torch.tensor([1.,0.,.3])
    state=payload_release_state(context(shell,weight))
    torch.testing.assert_close(state[:3],torch.tensor([1.,2.,3.02],dtype=torch.float64))
    torch.testing.assert_close(state[7:10],torch.tensor([1.,0.,.2],dtype=torch.float64))


def test_fluid_mass_properties_and_release_include_particle_momentum():
    shell = body(.1, (1., 2., 3.))
    shell.data.root_state_w[0, 7] = 1.
    ctx = SimpleNamespace(object=shell, env=SimpleNamespace(
        cfg=SimpleNamespace(payload_body_names=('shell',)), scene={'shell': shell}))
    ctx.env.fluid_payload = SimpleNamespace(mass=.05, particle_mass=.025,
        properties=lambda: (torch.tensor(.05, dtype=torch.float64),
            torch.tensor([1.,2.,2.97],dtype=torch.float64), torch.zeros(3,3,dtype=torch.float64)),
        state=lambda: {'velocities': torch.tensor([[0.,0.,.3],[0.,0.,.6]],dtype=torch.float64)})
    mass, center, inertia = payload_properties(ctx)
    assert payload_mass(ctx) == pytest.approx(.15)
    assert float(mass) == pytest.approx(.15)
    torch.testing.assert_close(center, torch.tensor([0.,0.,-.01],dtype=torch.float64))
    torch.testing.assert_close(inertia.diag(), torch.tensor([.00103,.00103,.001],dtype=torch.float64))
    state = payload_release_state(ctx)
    torch.testing.assert_close(state[:3], torch.tensor([1.,2.,2.99],dtype=torch.float64))
    torch.testing.assert_close(state[7:10], torch.tensor([2/3,0.,.15],dtype=torch.float64))


def test_fluid_mass_override_rejects_silent_shell_only_scaling(monkeypatch):
    monkeypatch.setitem(sys.modules, 'extdex_data_collection.autonomous.collection.throwing', SimpleNamespace(apply_mass=None))
    shell = body(.1, (0.,0.,0.))
    ctx = SimpleNamespace(object=shell, env=SimpleNamespace(fluid_payload=SimpleNamespace(mass=.05)))
    apply_payload_mass(ctx, .15)
    with pytest.raises(ValueError, match='fill volume'):
        apply_payload_mass(ctx, .3)


def test_water_point_mass_inertia_is_about_com_and_translation_invariant():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[3] / 'ExtrinsicDexterity/ExtrinsicDexterity/suites/dynamic_mass_object/static_destination/throw_water/fluid.py'
    spec = importlib.util.spec_from_file_location('water_mass_properties', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    positions = torch.tensor([[-.01,0.,0.],[.01,0.,0.]],dtype=torch.float64)
    mass, center, inertia = module.point_mass_properties(positions, .05)
    assert float(mass) == pytest.approx(.1)
    torch.testing.assert_close(center, torch.zeros(3,dtype=torch.float64))
    torch.testing.assert_close(inertia, torch.diag(torch.tensor([0.,1e-5,1e-5],dtype=torch.float64)))
    _, shifted, shifted_inertia = module.point_mass_properties(positions+positions.new_tensor([2.,-3.,1.]), .05)
    torch.testing.assert_close(shifted, torch.tensor([2.,-3.,1.],dtype=torch.float64))
    torch.testing.assert_close(shifted_inertia, inertia)
