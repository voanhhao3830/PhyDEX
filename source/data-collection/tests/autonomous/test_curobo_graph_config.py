"""Graph experiments must not silently change existing or unsupported collectors."""
from dataclasses import asdict

import pytest

from extdex_data_collection.autonomous.config import CollectionConfig


def test_graph_mode_is_opt_in_and_survives_config_roundtrip():
    assert CollectionConfig().curobo_cuda_graph is False
    config = CollectionConfig(curobo_cuda_graph=True)
    assert CollectionConfig.from_dict(asdict(config)).curobo_cuda_graph is True


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_graph_flag_requires_a_boolean(value):
    with pytest.raises(ValueError, match="curobo_cuda_graph must be a boolean"):
        CollectionConfig(curobo_cuda_graph=value)


@pytest.mark.parametrize("source", ["ik", "hybrid"])
def test_graph_mode_rejects_unsupported_motion_sources(source):
    with pytest.raises(ValueError, match="requires motion_source: curobo"):
        CollectionConfig(motion_source=source, curobo_cuda_graph=True)


def test_self_collision_penalty_can_be_disabled_without_changing_defaults():
    assert CollectionConfig().curobo_self_collision_opt is True
    config = CollectionConfig(curobo_cuda_graph=True, curobo_self_collision_opt=False)
    assert CollectionConfig.from_dict(asdict(config)).curobo_self_collision_opt is False


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_self_collision_penalty_flag_requires_boolean(value):
    with pytest.raises(ValueError, match="curobo_self_collision_opt must be a boolean"):
        CollectionConfig(curobo_self_collision_opt=value)


@pytest.mark.parametrize("source", ["ik", "hybrid"])
def test_self_collision_penalty_setting_rejects_unsupported_backends(source):
    with pytest.raises(ValueError, match="requires motion_source: curobo"):
        CollectionConfig(motion_source=source, curobo_self_collision_opt=False)
