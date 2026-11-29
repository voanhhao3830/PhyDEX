"""The task requires a real downward passage through the live overlap."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


def context():
    source = (Path(__file__).resolve().parents[3]/"ExtrinsicDexterity/ExtrinsicDexterity/"
              "suites/uniform_object/dynamic_destination/throw_timed_aperture/env.py")
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == "ApertureThrowContext")
    progress = NS(detached=torch.tensor([False]), failed=torch.tensor([False]), success=torch.tensor([False]))
    class Base:
        def __init__(self, cfg, env):
            self.env, self.progress = env, progress
            self.object = NS(data=NS(root_pos_w=torch.tensor([[3.2, 0., 1.5]]),
                root_quat_w=torch.tensor([[1., 0., 0., 0.]]), root_lin_vel_w=torch.tensor([[0., 0., -1.]])))
            self.spec = NS(half_extents=lambda r: torch.full((1, 3), .025))
            self.last_step = -1
            self.box_center = torch.tensor([3.2, 0., 1.05])
        def update(self, env): self.last_step = env.common_step_counter
        def destination_volume(self): return self.box_center, torch.tensor([.32, .32, .22])
        def status(self, env_id=0): return "success" if self.progress.success[env_id] else "grasping"
    namespace = {"torch": torch, "MovingTargetContext": Base,
                 "matrix_from_quat": lambda q: torch.eye(3)[None]}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    class Scene(dict): env_origins = torch.zeros(1, 3)
    scene = Scene(gate_contact=NS(data=NS(net_forces_w=torch.zeros(1, 1, 3))),
                  gate_wall=NS(cfg=NS(init_state=NS(pos=(3.42, 0., 1.27))),
                                data=NS(root_pos_w=torch.tensor([[3.42, 0., 1.27]]))))
    gate = {"center": (3.42, 0., 1.27), "body_names": ("gate_wall",), "wall_size": (.34, .36), "thickness": .02}
    env = NS(num_envs=1, device="cpu", scene=scene, common_step_counter=0, cfg=NS(aperture=gate))
    return namespace["ApertureThrowContext"](None, env)


def advance(ctx, z):
    ctx.object.data.root_pos_w[0, 2] = z
    ctx.progress.detached[0] = True
    ctx.env.common_step_counter += 1
    ctx.update(ctx.env)


def test_downward_passage_then_landing_succeeds():
    ctx = context()
    advance(ctx, 1.5)
    advance(ctx, 1.27)
    advance(ctx, 1.22)
    ctx.progress.success[0] = True
    advance(ctx, .965)
    assert ctx.progress.gate_passed[0] and ctx.progress.success[0]
    assert not ctx.progress.failed[0]


@pytest.mark.parametrize("cause", ["wall_blocks", "box_moved", "contact", "low_release", "bypass"])
def test_closed_or_bypassed_aperture_is_rejected(cause):
    ctx = context()
    if cause == "low_release":
        advance(ctx, 1.27)
        assert ctx.progress.gate_invalid_launch[0]
    else:
        advance(ctx, 1.5)
        if cause == "wall_blocks":
            ctx.env.scene["gate_wall"].data.root_pos_w[0, 0] = 3.2
        elif cause == "box_moved":
            ctx.box_center[1] = .2
        elif cause == "contact":
            ctx.env.scene["gate_contact"].data.net_forces_w[0, 0, 0] = 1.
        elif cause == "bypass":
            ctx.progress.success[0] = True
        advance(ctx, .965 if cause == "bypass" else 1.27)
    assert ctx.progress.failed[0] and not ctx.progress.success[0]


def test_gap_bounds_follow_relative_wall_and_box_positions():
    ctx = context()
    low, high = ctx.gap_bounds()
    torch.testing.assert_close(low, torch.tensor([3.04, -.16]))
    torch.testing.assert_close(high, torch.tensor([3.25, .16]))
    ctx.env.scene["gate_wall"].data.root_pos_w[0, 0] = 3.1
    low, high = ctx.gap_bounds()
    assert high[0] < low[0]  # no robot-side opening remains


def test_solid_wall_geometry_has_exactly_one_unperforated_body():
    source = (Path(__file__).resolve().parents[3]/"ExtrinsicDexterity/ExtrinsicDexterity/"
              "suites/uniform_object/dynamic_destination/throw_timed_aperture/throw_timed_aperture_env_cfg.py")
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "configure_panels")
    namespace = {"fixed_cuboid": lambda prim, pos, size, color:
                 NS(prim=prim, pos=pos, size=size, spawn=NS())}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    cfg = NS(scene=NS(), aperture={"kind": "sliding_wall_gap", "center": (0, 0, 1.27),
                                  "wall_size": (.34, .36), "thickness": .02})
    assert namespace["configure_panels"](cfg) == ("GateWall",)
    assert list(vars(cfg.scene)) == ["gate_wall"]
    assert cfg.scene.gate_wall.size == (.34, .36, .02)
    cfg.aperture.pop("kind")
    with pytest.raises(ValueError, match="perforated"):
        namespace["configure_panels"](cfg)
