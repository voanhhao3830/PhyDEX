"""The licensed detector must fail cleanly before simulator startup."""
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from extdex_data_collection.autonomous.config import CollectionConfig, configure_anygrasp_imports, dependencies
from extdex_data_collection.autonomous.grasping.perception import AnyGraspDetector


def test_explicit_sdk_path_does_not_change_working_directory(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "gsnet.so").touch()
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.chdir(tmp_path)
    configure_anygrasp_imports(str(sdk))
    assert sys.path[0] == str(sdk)
    assert tmp_path.samefile(".")
    with pytest.raises(ValueError, match="gsnet"):
        configure_anygrasp_imports(str(tmp_path / "missing"))


def test_preflight_reports_missing_inference_dependency(tmp_path):
    checkpoint = tmp_path / "checkpoint.tar"
    checkpoint.touch()
    with patch("extdex_data_collection.autonomous.config.importlib.util.find_spec",
               side_effect=lambda name: None if name == "MinkowskiEngine" else object()):
        assert dependencies(CollectionConfig(checkpoint=str(checkpoint))) == ["Missing module: MinkowskiEngine"]


def test_rejected_license_is_not_a_usable_detector(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.tar"
    checkpoint.touch()
    monkeypatch.setitem(sys.modules, "gsnet", SimpleNamespace(create_detector=lambda config: None))
    with pytest.raises(RuntimeError, match="license must match this machine"):
        AnyGraspDetector(checkpoint)


def test_runtime_failure_does_not_launch_simulator(tmp_path, monkeypatch, capsys):
    from extdex_data_collection.autonomous.collection import collect
    import torch

    config = tmp_path / "manual.yaml"
    config.write_text("grasp_source: manual\nmanual_grasp: {}\n")
    monkeypatch.setattr(sys, "argv", ["collect", "--config", str(config), "--check_runtime"])
    monkeypatch.setattr(collect, "dependencies", lambda config: [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # A failed preflight must not even import Isaac Lab's application launcher.
    monkeypatch.setitem(sys.modules, "isaaclab.app", None)
    with pytest.raises(SystemExit) as error:
        collect.main()
    assert error.value.code == 2
    assert "Runtime preflight failed: CUDA is unavailable" in capsys.readouterr().err


def test_collection_leaves_curobo_import_until_after_kit(tmp_path, monkeypatch):
    from extdex_data_collection.autonomous.collection import collect
    import torch

    config = tmp_path / "manual.yaml"
    config.write_text(f"grasp_source: manual\nmanual_grasp: {{}}\noutput_dir: {tmp_path / 'new-run'}\n")
    monkeypatch.setattr(sys, "argv", ["collect", "--config", str(config)])
    monkeypatch.setattr(collect, "dependencies", lambda config: [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setitem(sys.modules, "curobo.wrap.reacher.motion_gen", None)

    class LauncherReached(Exception):
        pass

    def launch(**kwargs):
        raise LauncherReached

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=launch))
    with pytest.raises(LauncherReached):
        collect.main()
