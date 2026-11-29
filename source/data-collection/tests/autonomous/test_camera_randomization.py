"""Randomized cameras must keep projection metadata current and isolate resets."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import torch


class BaseTerm:
    def __init__(self, cfg, env):
        pass


class Camera:
    def __init__(self):
        self.cfg = SimpleNamespace(spawn=SimpleNamespace(focal_length=16.), update_latest_camera_pose=False)
        self.image_shape = (480, 640)
        self.data = SimpleNamespace(
            pos_w=torch.tensor([[1., 2., 3.], [9., 2., 3.]]),
            quat_w_world=torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]]),
            intrinsic_matrices=torch.tensor([[[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]]] * 2))
        self.positions = self.data.pos_w.clone()
        self.calibration_calls = 0
        self.resets = []

    def set_world_poses(self, positions, orientations, env_ids, convention):
        assert convention == "world"
        self.positions[env_ids] = positions

    def set_intrinsic_matrices(self, matrices, focal_length, env_ids):
        self.calibration_calls += 1
        self.data.intrinsic_matrices[env_ids] = matrices

    def reset(self, ids):
        self.resets.append(ids.clone())
        self.data.pos_w[ids] = self.positions[ids]


def build():
    source = Path(__file__).resolve().parents[3] / "ExtrinsicDexterity/ExtrinsicDexterity/envs/randomization.py"
    cls = next(node for node in ast.parse(source.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "randomize_camera_pose")
    namespace = dict(torch=torch, math=math, ManagerTermBase=BaseTerm,
                     EventTerm=SimpleNamespace, ManagerBasedEnv=SimpleNamespace)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace)
    camera = Camera()
    env = SimpleNamespace(scene=SimpleNamespace(sensors={"camera": camera}))
    return namespace[cls.name](SimpleNamespace(), env), env, camera


def test_partial_camera_reset_updates_calibration_and_preserves_other_slot():
    term, env, camera = build()
    original_pos = camera.data.pos_w.clone()
    original_k = camera.data.intrinsic_matrices.clone()
    term(env, torch.tensor([1]), "camera", .05, 5.)
    assert camera.cfg.update_latest_camera_pose
    assert camera.calibration_calls == 1 and camera.resets[-1].tolist() == [1]
    assert torch.equal(camera.data.pos_w[0], original_pos[0])
    assert torch.equal(camera.data.intrinsic_matrices[0], original_k[0])
    assert (camera.data.pos_w[1] - original_pos[1]).abs().max() <= .05
    actual = camera.data.intrinsic_matrices[1]
    assert actual[0, 0] == actual[1, 1]
    assert actual[0, 2] == 320 and actual[1, 2] == 240
    nominal_fov = 2 * math.atan(640 / 1000)
    actual_fov = 2 * math.atan(640 / (2 * float(actual[0, 0])))
    assert abs(actual_fov - nominal_fov) <= math.radians(5)


def test_camera_randomization_stays_anchored_to_authored_pose_and_intrinsics():
    term, env, camera = build()
    expected = None
    with torch.random.fork_rng(devices=[]):
        for _ in range(5):
            torch.manual_seed(42)
            term(env, None, "camera", .05, 5.)
            current = camera.data.pos_w.clone(), camera.data.intrinsic_matrices.clone()
            if expected is not None:
                assert all(torch.equal(a, b) for a, b in zip(current, expected))
            expected = current


def test_empty_camera_reset_does_not_modify_other_slots():
    term, env, camera = build()
    term(env, [], "camera", .05, 5.)
    assert not camera.resets and camera.calibration_calls == 0


def test_robot_mounted_camera_is_excluded_from_fixed_camera_randomization():
    source = Path(__file__).resolve().parents[3] / "ExtrinsicDexterity/ExtrinsicDexterity/envs/randomization.py"
    fn = next(node for node in ast.parse(source.read_text()).body
              if isinstance(node, ast.FunctionDef) and node.name == "_fixed_camera_names")
    namespace = dict(CameraCfg=SimpleNamespace)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), namespace)
    scene = SimpleNamespace(front=SimpleNamespace(prim_path="/env/Camera"),
                            left=SimpleNamespace(prim_path="/env/Left"),
                            wrist=SimpleNamespace(prim_path="/env/wrist_cam", mount_body_name="robotiq_base_link"),
                            legacy_wrist=SimpleNamespace(prim_path="/env/Robot/wrist_3_link/Camera"))
    assert namespace[fn.name](scene) == ["front", "left"]
