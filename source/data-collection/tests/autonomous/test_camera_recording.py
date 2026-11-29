"""Independent camera clocks and per-environment calibration survive recording."""
import ast
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest

from extdex_data_collection.autonomous.sensors.cameras import camera_views, configure_capture


def test_tiled_camera_world_pose_writes_are_mirrored_to_renderer(monkeypatch):
    from types import SimpleNamespace
    from extdex_data_collection.autonomous.sensors import cameras
    view = SimpleNamespace(_sync_usd_on_fabric_write=False)
    camera = SimpleNamespace(_view=view)
    env = SimpleNamespace(scene=SimpleNamespace(sensors={'left':camera,'contact':object()}))
    rig = object()
    monkeypatch.setattr(cameras,'MountedCameras',lambda env:rig)
    assert cameras.configure_cameras(env) is rig
    assert view._sync_usd_on_fabric_write
    assert cameras.configure_cameras(env) is rig
from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.runtime.profiling import stage


class Episode:
    def __init__(self):
        self.values = {}

    def add(self, key, value):
        self.values.setdefault(key, []).append(value.clone() if isinstance(value, torch.Tensor) else value)


class Scene(dict):
    env_origins = torch.tensor([[0., 0., 0.], [8., 0., 0.]])


def recorder_class():
    source = Path(__file__).resolve().parents[2]/"extdex_data_collection/autonomous/recording/recording.py"
    nodes = [n for n in ast.parse(source.read_text()).body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in ("AttemptRecorder", "env_slice")]
    namespace = dict(torch=torch, EpisodeData=Episode, camera_views=camera_views, stage=stage)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["AttemptRecorder"]


def test_physics_profile_removes_cameras_and_reset_events(monkeypatch):
    import sys
    class Camera:
        pass
    monkeypatch.setitem(sys.modules, 'isaaclab.sensors', SimpleNamespace(CameraCfg=Camera))
    cfg = SimpleNamespace(scene=SimpleNamespace(front=Camera(), wrist=Camera(), robot=object()),
        camera_views={'front': 'front', 'wrist': 'wrist'}, camera_mounts={'wrist': {}},
        events=SimpleNamespace(camera_reset=SimpleNamespace(params={'sensor_name': 'front'}),
                               object_reset=object()))
    config = SimpleNamespace(capture_profile='physics', camera_sync_render_only=True, record_front_camera=False)
    configure_capture(cfg, config)
    assert cfg.scene.front is None and cfg.scene.wrist is None
    assert cfg.camera_views == {} and cfg.camera_mounts == {}
    assert cfg.events.camera_reset is None and cfg.events.object_reset is not None


def test_compound_recorder_saves_all_component_physics_without_catalog_task():
    import json
    physics = SimpleNamespace(get_masses=lambda: torch.tensor([[.1]]),
        get_material_properties=lambda: torch.tensor([[[.5, .4, .1]]]),
        get_inertias=lambda: torch.eye(3).reshape(1, 9),
        get_coms=lambda: torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]))
    compound = {'actual_mass_kg': .12, 'nominal_mass_kg': .175,
                'bodies': {'shell': {'masses': [.1]}, 'fill': {'masses': [.02]}},
                'sampled': {'mass_scale': .12/.175}}
    env = SimpleNamespace(scene=Scene(), cfg=SimpleNamespace(camera_views={}),
        _compound_randomizer=SimpleNamespace(metadata=lambda env, index: compound))
    recorder = recorder_class()(env, SimpleNamespace(camera_name='camera', object=SimpleNamespace(
        root_physx_view=physics)), 0, 0, 713, initial_state={})
    encoded = recorder.episode.values['autonomous/compound_randomization_json_utf8'][0]
    assert json.loads(bytes(encoded.tolist())) == compound


@pytest.mark.parametrize('with_com', [False, True])
def test_relative_mass_metadata_works_with_or_without_com_randomization(with_com):
    import json
    com = torch.tensor([[.002, 0., 0., 0., 0., 0., 1.]])
    physics = SimpleNamespace(get_masses=lambda: torch.tensor([[.39]]),
        get_material_properties=lambda: torch.tensor([[[.5, .5, 0.]]]),
        get_inertias=lambda: torch.eye(3).reshape(1, 9), get_coms=lambda: com)
    obj = SimpleNamespace(root_physx_view=physics, _extdex_nominal_mass=torch.tensor([[.195]]),
                          _extdex_mass_scale_range=(.5, 2.))
    if with_com:
        obj._extdex_nominal_com = com.clone()
    instruction = {'task_prompt': 'Throw the coffee box.'}
    env = SimpleNamespace(scene=Scene(camera=SimpleNamespace()), cfg=SimpleNamespace(
        camera_views={'front': 'camera'}, episode_task=instruction, collection_com_range_m=.005))
    recorder = recorder_class()(env, SimpleNamespace(camera_name='camera', object=obj),
                                2, 1, 712, initial_state={})
    values = recorder.episode.values
    encoded = values['autonomous/task_json_utf8'][0].numpy().tobytes().decode('utf-8')
    metadata = json.loads(encoded)['physics_randomization']
    assert metadata['mass_randomized'] is True
    assert metadata['nominal_mass_kg'] == pytest.approx(.195)
    assert metadata['actual_mass_kg'] == pytest.approx(.39)
    assert metadata['mass_scale'] == pytest.approx(2.)
    assert metadata['mass_scale_range'] == [.5, 2.]
    assert metadata['inertia_scaling'] == 'same_as_mass'
    assert float(values['autonomous/mass_scale'][0]) == pytest.approx(2.)
    assert 'physics_randomization' not in instruction


@pytest.mark.parametrize('randomized_friction', [False, True])
@pytest.mark.parametrize('geometry_com', [False, True])
def test_com_randomization_is_recorded_per_episode_without_changing_nominal_metadata(randomized_friction, geometry_com):
    import json
    nominal = torch.tensor([[.001, -.002, .003, 0., 0., 0., 1.]])
    actual = nominal.clone(); actual[0, :3] += torch.tensor([.004, -.003, .002])
    materials = torch.tensor([[[.4, .3, .1], [.5, .4, .2]]])
    physics = SimpleNamespace(get_masses=lambda: torch.tensor([[.2]]),
        get_material_properties=lambda: materials,
        get_inertias=lambda: torch.eye(3).reshape(1, 9), get_coms=lambda: actual)
    context = SimpleNamespace(camera_name='camera', object=SimpleNamespace(
        root_physx_view=physics, _extdex_nominal_com=nominal))
    if randomized_friction:
        context.object._extdex_nominal_material = materials * torch.tensor([2., 2., 1.])
        context.object._extdex_friction_scale_range = (.5, 1.5)
    instruction = {'task_prompt': 'Pick up the can and throw it into the wooden box.'}
    env = SimpleNamespace(scene=Scene(camera=SimpleNamespace()), cfg=SimpleNamespace(
        camera_views={'front': 'camera'}, episode_task=instruction, collection_com_range_m=.005))
    if geometry_com:
        env.cfg.collection_com_range_m = None
        context.object._extdex_com_mode = 'geometry'
        context.object._extdex_com_size_fraction = .15
        context.object._extdex_com_max_offset_m = .015
        context.object._extdex_com_half_ranges_m = torch.tensor([[.01, .005, .015]])
        context.object._extdex_com_size_m = torch.tensor([[.1, .04, .2]])
        context.object._extdex_com_bounds_m = torch.tensor([[[-.05, -.02, -.1], [.05, .02, .1]]])
    recorder = recorder_class()(env, context, 2, 1, 712, initial_state={})
    values = recorder.episode.values
    assert torch.allclose(values['autonomous/com_offset_m'][0], torch.tensor([.004, -.003, .002]))
    assert torch.equal(values['autonomous/com_nominal'][0], nominal[0])
    encoded = values['autonomous/task_json_utf8'][0].numpy().tobytes().decode('utf-8')
    metadata = json.loads(encoded)['physics_randomization']
    assert metadata['com_range_m'] == (None if geometry_com else .005)
    assert metadata['com_frame'] == 'source_body_local'
    assert metadata['com_mode'] == ('geometry' if geometry_com else 'fixed')
    if geometry_com:
        assert metadata['com_half_ranges_m'] == pytest.approx([.01, .005, .015])
        assert metadata['com_object_size_m'] == pytest.approx([.1, .04, .2])
        assert metadata['com_collision_bounds_m'] == context.object._extdex_com_bounds_m[0].tolist()
        assert metadata['com_size_fraction'] == .15 and metadata['com_max_offset_m'] == .015
    assert metadata['actual_mass_kg'] == pytest.approx(.2)
    assert metadata['com_actual_pose'] == pytest.approx(actual[0].tolist())
    assert metadata['object_material']['actual_per_shape'] == materials[0].tolist()
    assert metadata['object_material']['friction_randomized'] is randomized_friction
    assert metadata['object_material']['nominal_per_shape'] == (
        context.object._extdex_nominal_material[0].tolist() if randomized_friction else None)
    assert 'physics_randomization' not in instruction


def test_training_capture_keeps_physics_and_perception_but_removes_unused_views():
    views = {"front": "camera", "left": "left_camera", "right": "right_camera", "wrist": "wrist_cam", "unused": "unused_camera"}
    cfg = SimpleNamespace(
        sim=SimpleNamespace(dt=1/240, render_interval=8), decimation=1,
        camera_views=views,
        scene=SimpleNamespace(**{name: SimpleNamespace(
            data_types=["rgb", "distance_to_image_plane"], update_period=1/30)
            for name in views.values()}),
        events=SimpleNamespace(
            left_reset=SimpleNamespace(params={"sensor_name": "left_camera"}),
            unused_reset=SimpleNamespace(params={"sensor_name": "unused_camera"}),
            front_reset=SimpleNamespace(params={"sensor_name": "camera"})),
    )
    configure_capture(cfg, CollectionConfig(capture_profile="training", lerobot_hz=10))
    assert cfg.sim.dt == 1/240 and cfg.decimation == 1
    assert cfg.sim.render_interval == 24
    assert cfg.camera_views == {key: value for key, value in views.items() if key != "unused"}
    assert cfg.scene.unused_camera is None and cfg.events.unused_reset is None
    assert cfg.events.left_reset is not None
    assert cfg.scene.left_camera.data_types == cfg.scene.right_camera.data_types == ["rgb"]
    assert cfg.events.front_reset is not None
    assert cfg.scene.camera.data_types == ["rgb", "distance_to_image_plane"]
    assert cfg.scene.wrist_cam.data_types == ["rgb"]
    assert cfg.scene.camera.update_period == cfg.scene.wrist_cam.update_period
    assert 23 * cfg.sim.dt < cfg.scene.camera.update_period <= 24 * cfg.sim.dt


@pytest.mark.parametrize("kwargs", [
    {"capture_profile": "unknown"}, {"capture_profile": "training"},
])
def test_capture_profile_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        CollectionConfig(**kwargs)


@pytest.mark.parametrize("record_depth", [False, True])
def test_recorder_captures_each_view_once_per_new_frame_with_its_own_pose(record_depth):
    scene = Scene()
    views = {"front": "camera", "left": "left_camera", "right": "right_camera", "wrist": "wrist_cam"}
    for i, name in enumerate(views.values()):
        scene[name] = SimpleNamespace(frame=torch.zeros(2, dtype=torch.long), data=SimpleNamespace(
            output={"rgb": torch.full((2, 2, 2, 3), i, dtype=torch.uint8),
                    "distance_to_image_plane": torch.full((2, 2, 2, 1), float(i))},
            pos_w=scene.env_origins+torch.tensor([float(i), 0., 1.]),
            quat_w_ros=torch.tensor([[1., 0., 0., 0.]]*2),
            intrinsic_matrices=torch.eye(3).repeat(2, 1, 1)*(i+1)))
    physics = SimpleNamespace(get_masses=lambda: torch.ones(2, 1),
                              get_inertias=lambda: torch.ones(2, 9), get_coms=lambda: torch.zeros(2, 7))
    context = SimpleNamespace(camera_name="camera", object=SimpleNamespace(root_physx_view=physics))
    env = SimpleNamespace(scene=scene, cfg=SimpleNamespace(camera_views=views), step_dt=1/240,
                          obs_buf={"policy": {"q": torch.zeros(2, 6)}})
    recorder = recorder_class()(env, context, 0, 0, 0, env_id=1, initial_state={}, record_depth=record_depth)
    recorder.before(torch.zeros(8), 0)
    scene["wrist_cam"].frame[1] += 1
    scene["wrist_cam"].data.pos_w[1, 0] += .1
    recorder.step = 8
    recorder.before(torch.zeros(8), 1)
    values = recorder.episode.values
    assert len(values["sensors/rgb"]) == 1
    assert "sensors/views/front/rgb" not in values
    for i, view in enumerate(views):
        prefix = "sensors" if view == "front" else f"sensors/views/{view}"
        assert int(values[f"{prefix}/rgb"][0][0, 0, 0]) == i
        assert (f"{prefix}/distance_to_image_plane" in values) == record_depth
        assert torch.equal(values[f"{prefix}/position"][0], torch.tensor([float(i), 0., 1.]))
    assert len(values["sensors/views/wrist/rgb"]) == 2
    assert values["sensors/views/wrist/timestamps"][1] == 8/240
    assert torch.allclose(values["sensors/views/wrist/position"][1], torch.tensor([3.1, 0., 1.]))


def test_wrench_is_pre_action_per_environment_and_invalidated_after_reset():
    scene = Scene()
    robot = SimpleNamespace(joint_pos=torch.arange(6).reshape(2, 3).float(),
                            joint_vel=torch.ones(2, 3),
                            body_incoming_joint_wrench_b=torch.arange(36).reshape(2, 3, 6).float())
    scene["robot"] = SimpleNamespace(data=robot)
    physics = SimpleNamespace(get_masses=lambda: torch.ones(2, 1),
                              get_inertias=lambda: torch.ones(2, 9), get_coms=lambda: torch.zeros(2, 7))
    context = SimpleNamespace(camera_name="camera", object=SimpleNamespace(root_physx_view=physics))
    env = SimpleNamespace(scene=scene, cfg=SimpleNamespace(camera_views={}), step_dt=1/240,
                          obs_buf={"policy": {}}, _autonomous_ft={"body_ids": [1, 2]})
    recorder = recorder_class()(env, context, 0, 0, 0, env_id=1, initial_state={})
    recorder.before(torch.zeros(8), 0)
    recorder.step = 1
    recorder.before(torch.zeros(8), 1)
    recorder.step = 2
    recorder.reset_wrench_history()
    recorder.before(torch.zeros(8), 2)
    values = recorder.episode.values
    assert [bool(value) for value in values["obs/wrist_wrench_valid"]] == [False, True, False]
    assert not values["obs/wrist_wrench"][0].any()
    torch.testing.assert_close(values["obs/wrist_wrench"][1], robot.body_incoming_joint_wrench_b[1, [1, 2]])
    assert not values["obs/wrist_wrench"][2].any()
    robot.joint_pos[:] = 99
    torch.testing.assert_close(values["obs/robot_joint_pos"][1], torch.tensor([3., 4., 5.]))


@pytest.mark.parametrize('perception', [True, False])
def test_front_video_can_be_removed_while_retaining_depth_perception(perception):
    views = dict(front='camera', left='left_camera', right='right_camera', wrist='wrist_cam')
    cfg = SimpleNamespace(sim=SimpleNamespace(dt=1/240), camera_views=views,
        scene=SimpleNamespace(**{n: SimpleNamespace() for n in views.values()}), events=SimpleNamespace())
    config = CollectionConfig(capture_profile='training', lerobot_hz=10,
                              camera_sync_render_only=True, record_front_camera=False)
    configure_capture(cfg, config, perception=perception)
    if perception:
        assert cfg.scene.camera.data_types == ['distance_to_image_plane']
    else:
        assert cfg.scene.camera is None
    assert set(camera_views(SimpleNamespace(cfg=cfg), SimpleNamespace(camera_name='camera'))) == {'left', 'right', 'wrist'}
    assert cfg.camera_sync_render_only is True
    assert cfg.sim.render_interval == 24


def test_geometry_grasps_remove_front_sensor_and_render_requested_rgb_shape():
    from extdex_data_collection.autonomous.sensors.cameras import sample_unused_camera_pose
    def randomize_camera_pose():
        pass
    views = dict(front='camera', left='left_camera', right='right_camera', wrist='wrist_cam')
    cfg = SimpleNamespace(sim=SimpleNamespace(dt=1/240), camera_views=views,
        scene=SimpleNamespace(**{n: SimpleNamespace(height=480, width=640) for n in views.values()}),
        events=SimpleNamespace(front_pose=SimpleNamespace(func=randomize_camera_pose,
            params=dict(sensor_name='camera', position_range_m=.01, fov_range_deg=2))))
    config = CollectionConfig(capture_profile='training', lerobot_hz=10,
        record_front_camera=False, record_image_height=256, record_image_width=352,
        grasp_source='graspgenx', grasp_bank_mode='reuse', grasp_bank_dir='grasps',
        grasp_observation='geometry')
    configure_capture(cfg, config)
    assert cfg.scene.camera is None
    assert set(cfg.camera_views) == {'left', 'right', 'wrist'}
    assert cfg.events.front_pose.func is sample_unused_camera_pose
    assert cfg.events.front_pose.params['sensor_name'] == 'camera'
    for name in cfg.camera_views.values():
        camera = getattr(cfg.scene, name)
        assert (camera.height, camera.width) == (256, 352)
        assert camera.data_types == ['rgb']
    assert cfg.sim.dt == 1/240 and cfg.sim.render_interval == 24


@pytest.mark.parametrize('height,width', [(256, None), (None, 352), (0, 352), (256, 1.5)])
def test_recording_dimensions_must_be_paired_positive_integers(height, width):
    with pytest.raises(ValueError, match='positive integers'):
        CollectionConfig(record_image_height=height, record_image_width=width)


def test_tiled_capture_preserves_calibration_and_uses_tiled_sensor_class(monkeypatch):
    from dataclasses import dataclass
    import sys
    @dataclass
    class Camera:
        class_type: str = 'ordinary'
        height: int = 480
        width: int = 640
        offset: tuple = (.1, .2, .3)
        spawn: object = None
        data_types: object = None
        update_period: float = 0.
    @dataclass
    class TiledCamera(Camera):
        class_type: str = 'tiled'
    monkeypatch.setitem(sys.modules, 'isaaclab.sensors', SimpleNamespace(CameraCfg=Camera, TiledCameraCfg=TiledCamera))
    calibration = object()
    views = dict(front='front', left='left', right='right', wrist='wrist')
    cfg = SimpleNamespace(sim=SimpleNamespace(dt=1/240), camera_views=views,
        scene=SimpleNamespace(**{n: Camera(spawn=calibration) for n in views}), events=SimpleNamespace())
    config = CollectionConfig(capture_profile='training', lerobot_hz=10, record_tiled_cameras=True,
        record_front_camera=False, record_image_height=256, record_image_width=352)
    configure_capture(cfg, config, perception=False)
    assert cfg.scene.front is None
    for name in cfg.camera_views.values():
        sensor = getattr(cfg.scene, name)
        assert isinstance(sensor, TiledCamera) and sensor.class_type == 'tiled'
        assert sensor.spawn is calibration and sensor.offset == (.1, .2, .3)
        assert (sensor.height, sensor.width, sensor.data_types) == (256, 352, ['rgb'])


def test_mounted_camera_sync_precedes_every_render_and_restores_method():
    from extdex_data_collection.autonomous.sensors.cameras import MountedCameras
    events = []
    sim = SimpleNamespace(render=lambda *a, **kw: events.append(('render', a, kw)),
                          add_physics_callback=lambda *a: pytest.fail('Should not install physics callback'))
    original = sim.render
    rig = MountedCameras.__new__(MountedCameras)
    rig.env = SimpleNamespace(sim=sim, cfg=SimpleNamespace(camera_sync_render_only=True))
    rig.mounts = [object()]
    rig._original_render = None
    rig.sync = lambda: events.append('sync')
    rig._install_sync()
    assert events == ['sync']
    events.clear()
    sim.render(mode='test')
    sim.render()
    assert events == ['sync', ('render', (), {'mode': 'test'}), 'sync', ('render', (), {})]
    rig.close()
    assert sim.render is original
    rig.close()


@pytest.mark.parametrize('name', ['camera_sync_render_only', 'record_front_camera'])
@pytest.mark.parametrize('value', ['false', 0, None])
def test_camera_flags_require_booleans(name, value):
    with pytest.raises(ValueError, match=name):
        CollectionConfig(**{name: value})
