"""Physics-independent task scoring tests, using the task's actual implementation."""
import importlib.util
import ast
from pathlib import Path
import sys
import math
import numpy as np
import pytest
import torch
from types import SimpleNamespace
from dataclasses import replace
from extdex_data_collection.autonomous.planning.motion import validate_lift_geometry, MotionFailure

path = Path(__file__).resolve().parents[3] / "ExtrinsicDexterity/ExtrinsicDexterity/suites/uniform_object/static_destination/throw_object/progress.py"
spec = importlib.util.spec_from_file_location("throw_task_progress", path)
task = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = task
spec.loader.exec_module(task)


def sample(progress, position=(0., 0., .3), fingers=False, robot=False, forbidden=False,
           extent=(.02, .02, .02), center_only=False):
    progress.update(torch.tensor([position]), torch.tensor([extent]), torch.tensor([0., 0., .3]),
        torch.tensor([.15, .15, .11]), torch.tensor([[fingers, fingers]]), torch.tensor([robot]),
        torch.tensor([forbidden]), torch.tensor([False]), containment_center_only=center_only)


def lifted(progress):
    for _ in range(progress.grasp_steps):
        sample(progress, fingers=True, robot=True)


def test_containment_without_lift_never_succeeds():
    p = task.ThrowProgress(1, "cpu", 1/240)
    for _ in range(200):
        sample(p)
    assert not p.success.item()


def test_ordered_physical_sequence_and_dwell():
    p = task.ThrowProgress(1, "cpu", 1/240)
    lifted(p)
    assert p.lifted.item()
    for _ in range(p.release_steps+p.containment_steps-2):
        sample(p)
    assert not p.success.item()
    sample(p)
    assert p.success.item()


def test_forbidden_contact_invalidates_first_detached_sample():
    p = task.ThrowProgress(1, "cpu", 1/240)
    lifted(p)
    sample(p, forbidden=True)
    assert p.failed.item()
    for _ in range(200):
        sample(p)
    assert not p.success.item()


def test_partial_reset_leaves_other_slot_state():
    p = task.ThrowProgress(2, "cpu", 1/240)
    p.lifted[:] = True
    p.containment_count[:] = 50
    p.reset(torch.tensor([1]))
    assert p.lifted.tolist() == [True, False]
    assert p.containment_count.tolist() == [50, 0]


def test_rotated_cuboid_support_and_corner_outside():
    obj = task.ObjectSpec("cuboid", (.2, .2, .04), .1)
    c = math.sqrt(.5)
    rotation = torch.tensor([[[c, -c, 0.], [c, c, 0.], [0., 0., 1.]]])
    extent = obj.half_extents(rotation)[0]
    assert extent[0] == pytest.approx(math.sqrt(.02))
    p = task.ThrowProgress(1, "cpu", 1/240)
    lifted(p)
    for _ in range(200):
        sample(p, position=(.03, 0., .3), extent=extent.tolist())
    assert not p.inside.item() and not p.success.item()


def test_bottle_cylinder_extents_do_not_grow_when_rolling():
    from scipy.spatial.transform import Rotation
    obj = task.ObjectSpec("cylinder", (.051121101, .051121101, .176), .35)
    # Lying on its side, then rolling about its own long axis.
    rotations = Rotation.from_euler("x", -90, degrees=True) * Rotation.from_euler(
        "z", [0, 30, 45, 90], degrees=True)
    extents = obj.half_extents(torch.tensor(rotations.as_matrix()))
    expected = torch.tensor([obj.size[0]/2, obj.size[2]/2, obj.size[0]/2], dtype=extents.dtype)
    assert torch.allclose(extents, expected.expand_as(extents))
    assert obj.radius == pytest.approx(math.hypot(obj.size[0], obj.size[2])/2)
    with pytest.raises(ValueError, match="equal X/Y"):
        task.ObjectSpec("cylinder", (.05, .06, .18), .35)


def test_bottle_point_mask_excludes_bounding_box_corners():
    from extdex_data_collection.autonomous.grasping.perception import object_mask
    points = np.array([[.024, 0, 0], [.024, .024, 0], [0, 0, .09], [0, 0, .08]])
    assert object_mask(points, np.zeros(3), np.eye(3), (.05, .05, .176),
                       "cylinder", tolerance=0).tolist() == [True, False, False, True]


def test_containment_resets_when_object_leaves():
    p = task.ThrowProgress(1, "cpu", 1/240)
    lifted(p)
    for _ in range(50):
        sample(p)
    sample(p, position=(.5, 0., .3))
    assert p.containment_count.item() == 0


def test_center_rule_accepts_overhang_only_after_release_and_dwell():
    p = task.ThrowProgress(1, "cpu", 1/240)
    for _ in range(200):
        sample(p, center_only=True)
    assert not p.success.item()  # Centre inside alone cannot bypass pickup.
    lifted(p)
    for _ in range(p.release_steps + p.containment_steps - 2):
        sample(p, position=(.14, 0., .3), center_only=True)
    assert not p.success.item()
    sample(p, position=(.14, 0., .3), center_only=True)
    assert p.success.item()  # Centre fits, despite the 2 cm radius overhang.


@pytest.mark.parametrize("position", [(x, y, z) for x, y, z in
    ((.151, 0., .3), (-.151, 0., .3), (0., .151, .3), (0., -.151, .3),
     (0., 0., .411), (0., 0., .189))])
def test_center_outside_any_box_face_resets_dwell(position):
    p = task.ThrowProgress(1, "cpu", 1/240)
    lifted(p)
    for _ in range(50):
        sample(p, center_only=True)
    assert p.containment_count.item() > 0
    sample(p, position=position, center_only=True)
    assert not p.inside.item()
    assert p.containment_count.item() == 0
    assert not p.success.item()


def test_center_rule_still_rejects_forbidden_contact():
    p = task.ThrowProgress(1, "cpu", 1/240)
    lifted(p)
    for _ in range(200):
        sample(p, center_only=True, forbidden=True)
    assert p.failed.item() and not p.success.item()


@pytest.mark.parametrize("position", [
    (3.207915306, -3.138630629, .965442777),
    (3.315654993, -3.098790169, .976755917)])
def test_recorded_bottle_landings_pass_center_rule(robocasa_box, position):
    cfg = robocasa_box
    progress = task.ThrowProgress(1, "cpu", 1/240, cfg.criteria)
    progress.lifted[:] = True
    for _ in range(progress.release_steps + progress.containment_steps):
        progress.update(torch.tensor([position]), torch.tensor([[.1, .1, .1]]),
            torch.tensor(cfg.destination_box.center), torch.tensor(cfg.destination_box.size)/2,
            torch.tensor([[False, False]]), torch.tensor([False]), torch.tensor([False]),
            torch.tensor([False]), containment_center_only=True)
    assert progress.success.item()


@pytest.mark.parametrize("kwargs", [{"mass": -1}, {"size": (1, 2, 3)}, {"shape": "mesh"}])
def test_invalid_objects_fail_early(kwargs):
    with pytest.raises(ValueError):
        task.ObjectSpec(**kwargs)


@pytest.mark.parametrize("support", ["table", "work_surface"])
def test_lift_off_allows_support_but_rejects_penetration(support):
    q = torch.zeros((2, 6), dtype=torch.float64)
    q[:, 2] = torch.tensor([.02, .15])
    model = SimpleNamespace(reference_joint_positions=q[0],
        forward=lambda x: (x[:, :3], torch.eye(3, dtype=x.dtype).expand(len(x), 3, 3)))
    world = {"cuboid": {support: {"pose": [0, 0, -.05, 1, 0, 0, 0], "dims": [2, 2, .1]}}}
    obj = task.ObjectSpec("cuboid", (.04, .05, .04), .05)
    validate_lift_geometry(model, q, q.new_zeros(3), torch.eye(3, dtype=q.dtype), obj, world)
    q[1, 2] = .01
    with pytest.raises(MotionFailure, match="penetrates"):
        validate_lift_geometry(model, q, q.new_zeros(3), torch.eye(3, dtype=q.dtype), obj, world)


@pytest.mark.parametrize("yaw", [0., math.pi/4])
def test_lift_can_exit_initial_cradle_contact_but_cannot_enter_deeper(yaw):
    from scipy.spatial.transform import Rotation
    rotation = torch.tensor(Rotation.from_euler("z", yaw).as_matrix(), dtype=torch.float64)
    q = torch.zeros((3, 6), dtype=torch.float64)
    q[:, 0] = .011
    q[:, 2] = torch.tensor([.05, .10, .18])
    model = SimpleNamespace(reference_joint_positions=q[0],
        forward=lambda x: (x[:, :3] @ rotation.T, rotation.expand(len(x), 3, 3)))
    center = rotation @ q.new_tensor([.03, 0., .02])
    world = {"cuboid": {"cradle": {
        "pose": [*center.tolist(), math.cos(yaw/2), 0., 0., math.sin(yaw/2)],
        "dims": [.02, .12, .04]}}}
    obj = task.ObjectSpec("cuboid", (.04, .04, .10), .1)
    args = (model, q, q.new_zeros(3), torch.eye(3, dtype=q.dtype), obj, world)
    validate_lift_geometry(*args, pickup_supports=("cradle",))
    with pytest.raises(MotionFailure, match="intersects"):
        validate_lift_geometry(*args)
    q[1, :3] = q.new_tensor([.016, 0., .06])
    with pytest.raises(MotionFailure, match="penetrates pickup support"):
        validate_lift_geometry(*args, pickup_supports=("cradle",))
    q[1, :3] = q.new_tensor([.011, 0., .04])
    with pytest.raises(MotionFailure, match="penetrates pickup support"):
        validate_lift_geometry(*args, pickup_supports=("cradle",))
    q[1, 2], q[2, 2] = .15, .05
    with pytest.raises(MotionFailure, match="penetrates pickup support"):
        validate_lift_geometry(*args, pickup_supports=("cradle",))


def test_hammer_grasp_region_keeps_handle_and_excludes_head_and_fixture():
    from scipy.spatial.transform import Rotation
    from extdex_data_collection.autonomous.grasping.perception import object_mask, transform_points
    rotation = Rotation.from_euler("xyz", [10., -5., 45.], degrees=True).as_matrix()
    center = np.array([2.55, -3.17, 1.])
    local = np.array([[0., 0., .05], [0., 0., -.04], [.04, 0., .05]])
    mask = object_mask(transform_points(local, rotation, center), center, rotation,
                       (.028, .112, .152), "cuboid", local_z_min=.01)
    assert mask.tolist() == [True, False, False]


def test_mesh_support_ignores_empty_box_corners_but_rejects_real_penetration():
    from scipy.spatial.transform import Rotation
    rotation = torch.tensor(Rotation.from_euler("x", 10., degrees=True).as_matrix(), dtype=torch.float64)
    # A raised handle and an asymmetric head: the box's lower-back corner is
    # empty. Tilting this mesh must not invent contact at that empty corner.
    vertices = torch.tensor([
        [-.014, .025, -.076], [.014, .025, -.076],
        [0., -.055, -.04], [0., .055, -.065], [0., 0., .076]], dtype=torch.float64)
    bottom = (vertices @ rotation.T)[:, 2].min()
    q = torch.zeros((2, 6), dtype=torch.float64)
    q[:, 2] = -bottom + torch.tensor([0., .15])
    model = SimpleNamespace(reference_joint_positions=q[0],
        forward=lambda x: (x[:, :3], rotation.expand(len(x), 3, 3)))
    world = {"cuboid": {"work_surface": {"pose": [0, 0, -.01, 1, 0, 0, 0], "dims": [2, 2, .02]}}}
    obj = task.ObjectSpec("cuboid", (.028, .112, .152), .35)
    args = (model, q, q.new_zeros(3), torch.eye(3, dtype=q.dtype), obj, world)
    with pytest.raises(MotionFailure, match="penetrates"):
        validate_lift_geometry(*args)
    validate_lift_geometry(*args, support_vertices=vertices.tolist())
    q[1, 2] = -bottom - .004
    with pytest.raises(MotionFailure, match="penetrates"):
        validate_lift_geometry(*args, support_vertices=vertices.tolist())


@pytest.fixture
def robocasa_factory():
    """Run the actual scene factory with lightweight asset configs, without Kit.

    Extract only the factory function to avoid importing simulator-dependent
    decorators. Its wall placement and scoring-volume construction execute unchanged.
    """
    source = path.parent.parent / "throw_object_robocasa/throw_object_robocasa_env_cfg.py"
    factory = next(node for node in ast.parse(source.read_text()).body
                   if isinstance(node, ast.FunctionDef) and node.name == "throw_object_robocasa_env_cfg")
    cfg = SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(physics_material=None),
                          object_spec=task.ObjectSpec("cuboid", (.04, .05, .035), .05),
                          criteria=task.ThrowCriteria(), viewer=SimpleNamespace())
    namespace = dict(
        ThrowObjectSceneVariant=SimpleNamespace, RobocasaThrowEnvCfg=lambda: cfg,
        ObjectSpec=task.ObjectSpec,
        BOX_WALL_THICKNESS=.02, BOX_FLOOR_THICKNESS=.02,
        spawn_uwlab_robotiq=None, replace=replace, DestinationBox=SimpleNamespace,
        fixed_cuboid=lambda name, pos, size, *args: SimpleNamespace(
            init_state=SimpleNamespace(pos=pos), spawn=SimpleNamespace(size=size)),
        _object_cfg=lambda *args: None, scene_camera=lambda *args, **kwargs: None)
    namespace.update(wrist_camera=lambda *args, **kwargs: SimpleNamespace(),
                     WRIST_MOUNT=SimpleNamespace(body_name="robotiq_base_link", pos=(0, 0, 0),
                                                rot=(1, 0, 0, 0), focal_length=24.55))
    exec(compile(ast.Module(body=[factory], type_ignores=[]), str(source), "exec"), namespace)
    variant = SimpleNamespace(
        stage_cfg=lambda: None, ur5e_cfg=lambda **kwargs: SimpleNamespace(spawn=SimpleNamespace()),
        surface_z=.92, box_inner_size=(.30, .30, .22),
        placement=lambda name: SimpleNamespace(pos=(3.2049295, -3.1714643, 1.05)),
        camera=lambda name: SimpleNamespace(eye=(0, 0, 0), target=(0, 0, 0)),
        apply_viewer=lambda viewer: None)
    return namespace["throw_object_robocasa_env_cfg"], variant


@pytest.fixture
def robocasa_box(robocasa_factory):
    factory, variant = robocasa_factory
    return factory(variant)


def test_robocasa_replacement_object_rests_above_counter(robocasa_factory):
    factory, variant = robocasa_factory
    hammer = task.ObjectSpec("cuboid", (.0281528334, .1115219135, .1524891982), .35)
    cfg = factory(variant, object_spec=hammer,
                  object_factory=lambda spec, position: SimpleNamespace(spec=spec, position=position))
    obj = cfg.scene.manipulated_object
    assert obj.spec is hammer and cfg.object_spec is hammer
    assert obj.position[:2] == variant.placement("manipulated_object").pos[:2]
    assert obj.position[2] - hammer.size[2]/2 == pytest.approx(variant.surface_z + .001)
    assert cfg.criteria.table_height == variant.surface_z


def test_robocasa_scoring_bounds_match_physical_inner_wall_faces(robocasa_box):
    cfg = robocasa_box
    center, size = np.asarray(cfg.destination_box.center), np.asarray(cfg.destination_box.size)
    for axis, low_name, high_name in ((0, "box_front", "box_back"), (1, "box_left", "box_right")):
        low, high = getattr(cfg.scene, low_name), getattr(cfg.scene, high_name)
        assert center[axis] - size[axis]/2 == pytest.approx(low.init_state.pos[axis] + low.spawn.size[axis]/2)
        assert center[axis] + size[axis]/2 == pytest.approx(high.init_state.pos[axis] - high.spawn.size[axis]/2)
    floor, wall = cfg.scene.destination, cfg.scene.box_back
    assert center[2] - size[2]/2 == pytest.approx(floor.init_state.pos[2] + floor.spawn.size[2]/2)
    assert center[2] + size[2]/2 == pytest.approx(wall.init_state.pos[2] + wall.spawn.size[2]/2)


def landing_progress(cfg, position, extent):
    progress = task.ThrowProgress(1, "cpu", 1/240, cfg.criteria)
    progress.lifted[:] = True  # Isolate release/containment after a verified pickup.
    for _ in range(progress.release_steps + progress.containment_steps):
        progress.update(torch.tensor([position]), torch.tensor([extent]),
                        torch.tensor(cfg.destination_box.center), torch.tensor(cfg.destination_box.size)/2,
                        torch.tensor([[False, False]]), torch.tensor([False]),
                        torch.tensor([False]), torch.tensor([False]))
    return progress


@pytest.mark.parametrize("position, extent", [
    # Recorded final poses/extents from the two visually successful rejected throws.
    ((3.34023, -3.2287157, .965), (.02166894, .01943487, .02500002)),
    ((3.340631, -3.1235635, .965), (.02234683, .02405833, .02500002)),
])
def test_recorded_wall_side_landings_succeed(robocasa_box, position, extent):
    assert landing_progress(robocasa_box, position, extent).success.item()


@pytest.mark.parametrize("axis, sign", [(0, -1), (0, 1), (1, -1), (1, 1)])
def test_extending_past_a_physical_inner_wall_still_fails(robocasa_box, axis, sign):
    position = np.asarray(robocasa_box.destination_box.center).copy()
    position[axis] += sign * (robocasa_box.destination_box.size[axis]/2 - .02 + .002)
    progress = landing_progress(robocasa_box, position.tolist(), (.02, .02, .02))
    assert not progress.inside.item() and not progress.success.item()


def test_relaxed_grasp_accepts_both_inner_knuckles_but_not_one_side_or_arm():
    paths = ['/Robot/left_inner_finger', '/Robot/right_inner_finger',
             '/Robot/left_inner_knuckle', '/Robot/right_inner_knuckle', '/Robot/wrist_3_link', '/Table']
    loaded = torch.tensor([[False, False, True, True, False, False],
                           [True, False, True, False, True, False],
                           [False, False, False, False, True, True]])
    strict = task.grasp_side_contacts(loaded, task.grasp_contact_columns(paths))
    relaxed = task.grasp_side_contacts(loaded, task.grasp_contact_columns(paths, 'fingers_or_inner_knuckles'))
    assert strict.all(-1).tolist() == [False, False, False]
    assert relaxed.all(-1).tolist() == [True, False, False]


def test_relaxed_contacts_still_require_height_dwell_and_release():
    paths = ['/Robot/left_inner_finger', '/Robot/right_inner_finger',
             '/Robot/left_inner_knuckle', '/Robot/right_inner_knuckle']
    fingers = task.grasp_side_contacts(torch.tensor([[False, False, True, True]]),
                 task.grasp_contact_columns(paths, 'fingers_or_inner_knuckles'))
    p = task.ThrowProgress(1, 'cpu', 1/240)
    def update(z, forbidden=False):
        p.update(torch.tensor([[0., 0., z]]), torch.tensor([[.02, .02, .02]]),
                 torch.tensor([0.,0.,.3]), torch.tensor([.15,.15,.11]), fingers,
                 torch.tensor([True]), torch.tensor([forbidden]), torch.tensor([False]))
    for _ in range(30):update(.03)  # bottom only 1 cm above table
    assert not p.lifted.item()
    for _ in range(23):update(.3)
    assert not p.lifted.item()
    update(.3)
    assert p.lifted.item() and not p.success.item() and not p.released.item()
    update(.3, forbidden=True)
    assert not p.lifted.item()
