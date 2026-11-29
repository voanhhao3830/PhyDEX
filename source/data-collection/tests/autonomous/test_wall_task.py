"""Wall scoring rejects contact, low crossing, and release beyond the barrier."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


def context():
    source = (Path(__file__).resolve().parents[3]/"ExtrinsicDexterity/ExtrinsicDexterity/"
              "suites/uniform_object/static_destination/throw_over_wall/throw_over_wall_env_cfg.py")
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == "WallThrowContext")
    progress = NS(detached=torch.tensor([False]), failed=torch.tensor([False]), success=torch.tensor([False]))
    class Base:
        def __init__(self, cfg, env):
            self.env, self.progress = env, progress
            self.object = NS(data=NS(root_pos_w=torch.tensor([[2.70, -3.17, 1.6]]),
                                    root_quat_w=torch.tensor([[1., 0., 0., 0.]])))
            self.spec = NS(half_extents=lambda r: torch.full((1, 3), .025))
            self.last_step = -1
        def update(self, env): self.last_step = env.common_step_counter
        def status(self, env_id=0): return "success" if self.progress.success[env_id] else "grasping"
    namespace = {"torch": torch, "MovingTargetContext": Base,
                 "matrix_from_quat": lambda q: torch.eye(3)[None]}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    class Scene(dict): env_origins = torch.zeros(1, 3)
    scene = Scene(wall_contact=NS(data=NS(net_forces_w=torch.zeros(1, 1, 3))))
    wall = NS(init_state=NS(pos=(2.94, -3.17, 1.145)), spawn=NS(size=(.04, .68, .45)))
    env = NS(num_envs=1, device="cpu", scene=scene, common_step_counter=0,
             cfg=NS(scene=NS(throw_wall=wall)))
    return namespace["WallThrowContext"](None, env)


def advance(ctx, x, z, *, detached=True):
    ctx.object.data.root_pos_w[0, [0, 2]] = torch.tensor([x, z])
    ctx.progress.detached[0] = detached
    ctx.env.common_step_counter += 1
    ctx.update(ctx.env)


def test_high_free_flight_can_clear_wall_then_succeed():
    ctx = context()
    advance(ctx, 2.75, 1.6)
    advance(ctx, 2.94, 1.5)
    advance(ctx, 3., 1.45)
    ctx.progress.success[0] = True  # base task has verified landing dwell
    advance(ctx, 3.2, .965)
    assert ctx.progress.wall_cleared[0] and ctx.progress.success[0]
    assert not ctx.progress.failed[0]


@pytest.mark.parametrize("cause", ["low", "contact", "late_release", "bypass"])
def test_invalid_wall_passage_cannot_succeed(cause):
    ctx = context()
    if cause == "late_release":
        advance(ctx, 3., 1.6)
        assert ctx.status() == "released_past_wall"
    else:
        advance(ctx, 2.75, 1.6)
        if cause == "contact":
            ctx.env.scene["wall_contact"].data.net_forces_w[0, 0, 0] = 1.
        if cause == "bypass":
            ctx.progress.success[0] = True
            advance(ctx, 3.2, .965)
        else:
            advance(ctx, 2.94, 1.38 if cause == "low" else 1.6)
    assert ctx.progress.failed[0] and not ctx.progress.success[0]
