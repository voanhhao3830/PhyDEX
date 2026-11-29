from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from extdex_data_collection.autonomous.config import CollectionConfig, ManualGraspConfig, dependencies
from extdex_data_collection.autonomous.grasping.perception import manual_grasp_pose, grasp_wrist_pose


def test_manual_tip_tracks_rotated_object_and_preserves_wrist_calibration():
    definition = ManualGraspConfig(position=(0.01, 0.02, 0.03))
    grasp = manual_grasp_pose(definition)
    object_rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    object_position = np.array([0.46, 0.1, 0.02])
    # Read the actual task calibration: the physical Robotiq closes along wrist X.
    import ast
    from pathlib import Path
    task_path = Path(__file__).resolve().parents[3] / "ExtrinsicDexterity/ExtrinsicDexterity/suites/uniform_object/static_destination/throw_object/task.py"
    cls = next(n for n in ast.parse(task_path.read_text()).body if isinstance(n, ast.ClassDef))
    mapping = np.array(ast.literal_eval(next(n.value for n in cls.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'grasp_to_wrist_rotation' for t in n.targets))))
    tcp = np.array([0., 0., .14])
    position, rotation = grasp_wrist_pose(grasp, object_rotation, object_position, mapping, tcp)
    np.testing.assert_allclose(position + rotation @ tcp, object_position + object_rotation @ definition.position)
    np.testing.assert_allclose(rotation[:, 2], [0, 0, -1])
    np.testing.assert_allclose(rotation[:, 0], [-1, 0, 0])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3))
    assert np.linalg.det(rotation) == pytest.approx(1)


def test_manual_mode_skips_sdk_and_checkpoint_but_still_requires_motion_planner():
    config = CollectionConfig(grasp_source="manual", manual_grasp=ManualGraspConfig())
    with patch("extdex_data_collection.autonomous.config.importlib.util.find_spec",
               side_effect=lambda name: None if name in ("gsnet", "curobo") else object()) as lookup:
        assert dependencies(config) == ["Missing module: curobo"]
        assert "gsnet" not in [call.args[0] for call in lookup.call_args_list]
        errors = dependencies(replace(config, grasp_source="anygrasp", manual_grasp=None))
        assert "Missing module: gsnet" in errors
        assert any("checkpoint" in error for error in errors)


@pytest.mark.parametrize("values", [
    {"approach": (0, 0, 0)}, {"closing": (0, 0, -1)},
    {"position": (0, float("nan"), 0)}, {"width": .1},
])
def test_invalid_grasp_geometry_is_rejected(values):
    with pytest.raises(ValueError):
        ManualGraspConfig(**values)


def test_yaml_requires_explicit_manual_source_and_preserves_definition(tmp_path):
    path = tmp_path / "manual.yaml"
    path.write_text("grasp_source: manual\nmanual_grasp:\n  position: [0.01, 0.02, 0.03]\n")
    config = CollectionConfig.load(path)
    assert config.manual_grasp.position == [0.01, 0.02, 0.03]
    with pytest.raises(ValueError):
        replace(config, grasp_source="anygrasp")
    with pytest.raises(ValueError):
        CollectionConfig(grasp_source="manual")
