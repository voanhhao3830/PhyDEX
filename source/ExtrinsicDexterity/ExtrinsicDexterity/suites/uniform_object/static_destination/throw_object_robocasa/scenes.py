# Copyright (c) 2026, Extrinsic Dexterity Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""The validated bottle-throw arrangement across all 100 RoboCasa kitchens.

Kitchen stages are rigidly aligned to the common workcell. Robot-relative object
poses and the planner's +X throwing direction consequently remain the same.
Fixed side cameras use the arm-relative poses from kitchen_8_8.xml.
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import isaaclab.sim as sim
from isaaclab.utils import configclass

from .....assets.objects import ObjectGeometry
from .....envs.scene_variant import CameraPose, ObjectPlacement, SceneVariant

ROBOT_POS = (1.9135381, -3.2930801, 0.92)
BOTTLE_XY = (2.390533208847046, -3.1372671127319336)
BOTTLE_YAW = 2 * math.atan2(0.28708270, 0.95790571)
BOX_POS = (3.2049295, -3.1714643, 0.92)
SURFACE_LOWER_XY = (1.80, -3.50)
SURFACE_TOP = 0.92

# Arm attachment frame in kitchen_8_8.xml: Panda base yaw -90 degrees,
# on a 0.70 m mount. The mobile chassis origin is on the floor.
REFERENCE_ARM_POS = (2.1065413, -2.6979, 0.70)
REFERENCE_ARM_YAW = -math.pi / 2
REFERENCE_CAMERAS = {
    "left_camera": (
        (2.874932, -2.6089661, 1.74),
        (-0.82016282, 0.57213018, 0.0, -0.3497268, -0.50134206, 0.79142106),
    ),
    "right_camera": (
        (1.60, -2.61, 1.74),
        (-0.64836103, -0.76133303, 0.0, 0.43963711, -0.37440063, 0.81642108),
    ),
}
CAMERA_FOV_Y = 65.0


def rotate_z(point, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * point[0] - s * point[1], s * point[0] + c * point[1], point[2])


def reference_camera(name):
    """Map a fixed MuJoCo camera from the reference arm frame to the UR5e base."""
    eye, axes = REFERENCE_CAMERAS[name]
    offset = rotate_z(tuple(a - b for a, b in zip(eye, REFERENCE_ARM_POS)), -REFERENCE_ARM_YAW)
    eye = tuple(a + b for a, b in zip(ROBOT_POS, offset))
    x, y = axes[:3], axes[3:]
    # MuJoCo cameras look along -Z; xyaxes contains their world-space X and Y axes.
    direction = (-(x[1] * y[2] - x[2] * y[1]), -(x[2] * y[0] - x[0] * y[2]), -(x[0] * y[1] - x[1] * y[0]))
    direction = rotate_z(direction, -REFERENCE_ARM_YAW)
    return eye, tuple(a + b for a, b in zip(eye, direction))


@dataclass(frozen=True)
class CounterPlacement:
    stage_pos: tuple[float, float, float]
    stage_rot: tuple[float, float, float, float]
    surface_center: tuple[float, float, float]
    surface_size: tuple[float, float, float]


def align_counter(lower, upper, heading, *, preserve_stage=False):
    """Align a native rectangular counter with the fixed throwing frame, without scaling."""
    yaw = -heading
    corners = [rotate_z((x, y, upper[2]), yaw) for x in (lower[0], upper[0]) for y in (lower[1], upper[1])]
    low = tuple(min(p[i] for p in corners) for i in range(3))
    high = tuple(max(p[i] for p in corners) for i in range(3))
    stage_pos = (
        (0.0, 0.0, 0.0)
        if preserve_stage
        else (SURFACE_LOWER_XY[0] - low[0], SURFACE_LOWER_XY[1] - low[1], SURFACE_TOP - upper[2])
    )
    center = tuple((low[i] + high[i]) / 2 + stage_pos[i] for i in range(3))
    return CounterPlacement(
        stage_pos,
        (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)),
        (center[0], center[1], center[2] - 0.01),
        (high[0] - low[0], high[1] - low[1], 0.02),
    )


def read_counter_bounds(usd_path, prim_path):
    """Read a rectangular countertop's authored world bounds from its scene USD."""
    # USD is available after Kit starts; geometry-only callers can supply the USD runtime.
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsA(UsdGeom.Cube):
        raise ValueError(f"Expected rectangular countertop {prim_path} in {usd_path}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lower, upper = tuple(bounds.GetMin()), tuple(bounds.GetMax())
    if not all(math.isfinite(v) for v in (*lower, *upper)) or any(a >= b for a, b in zip(lower, upper)):
        raise ValueError(f"Invalid countertop bounds for {prim_path}: {lower}, {upper}")
    return lower, upper


def place_on_counter(geometry: ObjectGeometry, rotation, preferred_xy, surface_z, center, size, surface_rotation):
    """Place the hull 1 mm above a horizontal counter with at least 2 mm edge clearance."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    points = Rotation.from_quat(np.asarray(rotation)[[1, 2, 3, 0]]).apply(geometry.support_vertices)
    surface = Rotation.from_quat(np.asarray(surface_rotation)[[1, 2, 3, 0]])
    position = np.asarray([*preferred_xy, surface_z - points[:, 2].min() + 0.001])
    local_points = surface.inv().apply(points)
    local_position = surface.inv().apply(position - np.asarray(center))
    half = np.asarray(size[:2]) / 2
    lower = -half - local_points[:, :2].min(axis=0) + 0.002
    upper = half - local_points[:, :2].max(axis=0) - 0.002
    if np.any(lower > upper):
        raise ValueError("Object collision hull does not fit the selected counter with 2 mm edge clearance")
    local_position[:2] = np.clip(local_position[:2], lower, upper)
    return tuple(np.asarray(center) + surface.apply(local_position))


def require_surface_support(center, size, lower, upper, name, *, rotation=(1.0, 0.0, 0.0, 0.0)):
    """Reject an object footprint extending beyond the counter, allowing USD float noise."""
    yaw = 2 * math.atan2(rotation[3], rotation[0])
    corners = [
        rotate_z((x - center[0], y - center[1], 0.0), -yaw) for x in (lower[0], upper[0]) for y in (lower[1], upper[1])
    ]
    for axis in (0, 1):
        if any(abs(corner[axis]) > size[axis] / 2 + 0.0002 for corner in corners):
            raise ValueError(f"{name} extends beyond the selected counter on axis {axis}")


def apply_kitchen_edits(root, removed_prims, moved_prims):
    """Apply counter clearance edits to a composed stage without changing source assets."""
    from pxr import Gf, UsdGeom

    for name in removed_prims:
        prim = root.GetPrimAtPath(name)
        if not prim:
            raise ValueError(f"Missing kitchen prim to remove: {root.GetPath()}/{name}")
        prim.SetActive(False)
    for name, offset in moved_prims.items():
        prim = root.GetPrimAtPath(name)
        if not prim:
            raise ValueError(f"Missing kitchen prim to move: {root.GetPath()}/{name}")
        xform = UsdGeom.Xformable(prim)
        transform = xform.GetLocalTransformation()
        transform.SetTranslateOnly(transform.ExtractTranslation() + Gf.Vec3d(*offset))
        xform.MakeMatrixXform().Set(transform)


def repair_fixture_rigid_bodies(root):
    """Keep redundant fixture colliders and markers in their parent rigid body."""
    from pxr import Usd, UsdGeom, UsdPhysics

    for prim in Usd.PrimRange(root):
        if (
            not prim.HasAPI(UsdPhysics.RigidBodyAPI)
            or not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
        ):
            continue
        parent = prim.GetParent()
        handle_collider = (
            prim.HasAPI(UsdPhysics.CollisionAPI)
            and parent.GetName() == "Collisions"
            and parent.GetParent().GetName() == "CabinetHandle003"
        )
        fixture_sites = prim.GetName() == "Sites" and parent.GetName() in (
            "CoffeeMachine051",
            "Stove003",
            "Sink007_spout",
        )
        if not (handle_collider or fixture_sites):
            continue
        ancestor = prim
        while ancestor != root:
            xform = UsdGeom.Xformable(ancestor)
            if xform and xform.GetResetXformStack():
                break
            ancestor = ancestor.GetParent()
            if (
                ancestor.HasAPI(UsdPhysics.RigidBodyAPI)
                and UsdPhysics.RigidBodyAPI(ancestor).GetRigidBodyEnabledAttr().Get()
            ):
                # These fixture children share the parent's motion; retain their colliders and transforms.
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
                break


@sim.clone
def spawn_kitchen(prim_path, cfg, translation=None, orientation=None, **kwargs):
    prim = sim.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    apply_kitchen_edits(prim, cfg.removed_prims, cfg.moved_prims)
    repair_fixture_rigid_bodies(prim)
    return prim


@configclass
class KitchenUsdCfg(sim.UsdFileCfg):
    """Kitchen-relative prim paths and translation offsets, applied before cloning."""

    func: Callable = spawn_kitchen
    removed_prims: tuple[str, ...] = ()
    moved_prims: dict[str, tuple[float, float, float]] = {}


# Counter selection is shared by visual styles; bounds are read from each USD
# because appliance styles can change the usable length of a split countertop.
COUNTERS = {
    4: ("/world/island_island_group/top_geometry", math.pi / 2),
    7: ("/world/island_island_group/top_geometry_left", -math.pi / 2),
    8: ("/world/counter_1_front_group/top_geometry", 0.0),
    9: ("/world/counter_1_front_group/top_geometry", 0.0),
    10: ("/world/counter_1_dining_area_group/top_geometry", 0.0),
}

# These counters require style-specific placements and kitchen edits to fit the
# complete workcell. Paths are relative to the downloaded kitchen's root prim.
NATIVE_COUNTERS = {
    (row["layout"], row["style"]): row
    for row in json.loads(Path(__file__).with_name("counter_placements.json").read_text())
}


@dataclass(frozen=True)
class ThrowObjectSceneVariant(SceneVariant):
    """A workcell whose support surface is resolved from the selected kitchen."""

    surface_z: float = SURFACE_TOP
    surface_center: tuple[float, float, float] = (2.75, -3.175, 0.91)
    surface_size: tuple[float, float, float] = (1.90, 0.65, 0.02)
    surface_rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    removed_prims: tuple[str, ...] = ()
    moved_prims: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    camera_fov_y: float = CAMERA_FOV_Y
    object_asset_id: str | None = None

    def stage_cfg(self, prim_path: str = "{ENV_REGEX_NS}/Scene"):
        cfg = super().stage_cfg(prim_path)
        cfg.spawn = KitchenUsdCfg(
            usd_path=cfg.spawn.usd_path,
            scale=self.stage_scale,
            removed_prims=self.removed_prims,
            moved_prims=self.moved_prims,
        )
        return cfg


def resolve_counter(variant: ThrowObjectSceneVariant) -> ThrowObjectSceneVariant:
    """Load this style's counter geometry when the environment is constructed."""
    layout = int(variant.metadata["layout"])
    native = NATIVE_COUNTERS.get((layout, int(variant.metadata["style"])))
    if native is not None:
        return replace(
            variant,
            stage_pos=tuple(native["stage_pos"]),
            stage_rot=tuple(native["stage_rot"]),
            surface_center=tuple(native["surface_center"]),
            surface_size=tuple(native["surface_size"]),
            surface_rot=tuple(native["surface_rot"]),
            removed_prims=tuple(native["removed_prims"]),
            moved_prims={name: tuple(offset) for name, offset in native["moved_prims"].items()},
        )

    from .....assets.scenes import scene_stage_path

    prim, heading = COUNTERS[layout]
    bounds = read_counter_bounds(scene_stage_path(variant.collection, variant.scene_id), prim)
    placement = align_counter(*bounds, heading, preserve_stage=layout == 8)
    return replace(
        variant,
        stage_pos=placement.stage_pos,
        stage_rot=placement.stage_rot,
        surface_center=placement.surface_center,
        surface_size=placement.surface_size,
    )


def _robocasa_variant(layout: int, style: int) -> ThrowObjectSceneVariant:
    native = NATIVE_COUNTERS.get((layout, style))
    cameras = {name: CameraPose(*reference_camera(name)) for name in ("left_camera", "right_camera")}
    # The primary overview sits between the two reference cameras, aimed at
    # the bottle/box midpoint; the named side views retain their reference axes.
    eye = tuple((a + b) / 2 for a, b in zip(cameras["left_camera"].eye, cameras["right_camera"].eye))
    target = ((BOTTLE_XY[0] + BOX_POS[0]) / 2, (BOTTLE_XY[1] + BOX_POS[1]) / 2, SURFACE_TOP + 0.10)
    cameras["camera"] = CameraPose(eye, target)
    return ThrowObjectSceneVariant(
        slug=f"Robocasa-{layout}-{style}",
        collection="robocasa",
        scene_id=f"robocasa-robocasakitchen-{layout}-{style}",
        robot_pos=ROBOT_POS,
        robot_yaw=0.0,
        viewer_eye=cameras["right_camera"].eye,
        viewer_lookat=cameras["right_camera"].target,
        objects={
            "manipulated_object": ObjectPlacement(pos=(*BOTTLE_XY, SURFACE_TOP), yaw=BOTTLE_YAW),
            "destination": ObjectPlacement(pos=BOX_POS),
        },
        cameras=cameras,
        metadata={
            "room": "kitchen",
            "layout": str(layout),
            "style": str(style),
            "workspace": "/world/" + native["prim"] if native is not None else COUNTERS[layout][0],
            "reference": "box_support_200_validation/demo_0 initial object/root poses",
            "camera_reference": "kitchen_8_8.xml side cameras relative to robot0_link0",
            "coordinate_frame": "kitchen transformed into the shared +X throwing frame",
        },
    )


SCENE_VARIANTS = [_robocasa_variant(layout, style) for layout in range(1, 11) for style in range(1, 11)]
ROBOCASA_8_8 = next(variant for variant in SCENE_VARIANTS if variant.slug == "Robocasa-8-8")


def throw_object_robocasa_task_variants() -> list[ThrowObjectSceneVariant]:
    """Return all ten layouts and ten styles, without loading simulator assets."""
    return list(SCENE_VARIANTS)


# Resting orientations are wxyz quaternions shared across kitchens; positions follow each counter's geometry.
OBJECT_ROTATIONS: dict[str, tuple[float, float, float, float]] = {
    # Exactly upright on the supported +Y edge; XY/yaw randomization is applied later.
    # The other edges topple much more often in randomized 128-environment holds.
    "rigid_object/book/base0": (0.7071067811865476, -0.7071067811865476, 0.0, 0.0),
    "rigid_object/book/base1": (0.7071067811865476, -0.7071067811865476, 0.0, 0.0),
    "rigid_object/boxed_food/boxed_food_0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "rigid_object/boxed_food/boxed_food_1": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/boxed_food/boxed_food_2": (
        0.5052988765456107,
        0.5052988765456107,
        -0.4946443625088066,
        -0.49464436250880667,
    ),
    "rigid_object/boxed_food/boxed_food_4": (
        0.5075843979275352,
        -0.5244404952441152,
        0.4771304158959117,
        -0.48955777203067957,
    ),
    "rigid_object/boxed_food/boxed_food_6": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/boxed_food/boxed_food_7": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/boxed_food/boxed_food_8": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/boxed_food/boxed_food_9": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/boxed_food/boxed_food_10": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/boxed_food/boxed_food_11": (
        0.5052988765456107,
        0.5052988765456107,
        -0.4946443625088066,
        -0.49464436250880667,
    ),
    "rigid_object/can/base0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "rigid_object/can/base1": (0.9996801191823603, 0.0011441635527263995, 3.871790664388738e-05, -0.025265563564466676),
    "rigid_object/can/base2": (0.999941953722255, -0.0010976399990848824, 3.774728484779471e-06, 0.010718412116698772),
    "rigid_object/can/base3": (0.23283684025621598, -0.6601944878585096, -0.25906774962735224, 0.6654428188234967),
    "rigid_object/can/base5": (0.39906977516290926, 0.0005489157715869109, -0.000112323310086139, -0.9169203894703043),
    "rigid_object/can/base6": (0.3664191125158577, -0.6140334204397493, 0.35288954427181746, -0.6034641348993182),
    "rigid_object/cereal/cereal_0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "rigid_object/cereal/cereal_1": (0.5052988765456107, 0.5052988765456107, -0.4946443625088066, -0.49464436250880667),
    "rigid_object/cereal/cereal_2": (0.5052988765456107, 0.5052988765456107, -0.4946443625088066, -0.49464436250880667),
    "rigid_object/cereal/cereal_3": (0.5052988765456107, 0.5052988765456107, -0.4946443625088066, -0.49464436250880667),
    "rigid_object/cereal/cereal_4": (0.5052988765456107, 0.5052988765456107, -0.4946443625088066, -0.49464436250880667),
    "rigid_object/cereal/cereal_5": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/cereal/cereal_6": (0.5052988765456107, 0.5052988765456107, -0.4946443625088066, -0.49464436250880667),
    "rigid_object/cereal/cereal_7": (0.5052988765456107, 0.5052988765456107, -0.4946443625088066, -0.49464436250880667),
    "rigid_object/cereal/cereal_8": (0.5052988765456107, 0.5052988765456107, -0.4946443625088066, -0.49464436250880667),
    "rigid_object/cereal/cereal_9": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/cereal/cereal_10": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/cereal/cereal_11": (
        0.5052988765456107,
        0.5052988765456107,
        -0.4946443625088066,
        -0.49464436250880667,
    ),
    "rigid_object/cereal/cereal_12": (0.7146005242626908, 0.0, 0.0, -0.6995327660113481),
    "rigid_object/cereal/cereal_13": (
        0.5052988765456107,
        0.5052988765456107,
        -0.4946443625088066,
        -0.49464436250880667,
    ),
    "rigid_object/coffee_box/base0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "rigid_object/coffee_box/base1": (
        0.6999718099133737,
        1.4124935575553934e-06,
        -7.177915986233098e-05,
        -0.7141704699666269,
    ),
    "rigid_object/coffee_box/base2": (0.008071290138950115, 0.0079900112874013, 0.7021173212994662, 0.7119707024354177),
    "rigid_object/coffee_box/base3": (
        0.0007214387180453272,
        -0.9995395733675394,
        -0.03033348637462161,
        2.0069233540933405e-05,
    ),
    "rigid_object/coffee_box/base4": (
        -3.6951078262823704e-07,
        0.9999961403405132,
        0.002775171250220285,
        0.00013314830804561742,
    ),
    "rigid_object/coffee_box/base5": (
        0.0062472853396202295,
        0.006247285339620227,
        -0.7070791832785669,
        -0.7070791832785672,
    ),
    "rigid_object/coffee_box/base6": (
        0.6975005441581299,
        -7.14392101320356e-05,
        -6.953667799879477e-05,
        -0.7165842455428408,
    ),
    "rigid_object/cup/cup_2": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "rigid_object/cup/cup_3": (0.0711129387385729, 9.896436056358223e-05, 3.700484933525139e-05, 0.9974682645481311),
    "rigid_object/cup/cup_4": (3.174468744250846e-17, 0.518430088815981, 0.8551200167287947, 5.236099956868748e-17),
    "rigid_object/cup/cup_5": (0.510963085504848, -0.48844811031812185, 0.5112909577986451, -0.4887910854868012),
    "rigid_object/fruit/apple_0": (
        0.8711215615123171,
        0.0060400300428111175,
        0.049964920365378834,
        -0.48848157574089296,
    ),
    "rigid_object/fruit/apple_1": (0.34777473453289465, 0.5700168633284497, -0.1894679060949428, -0.7198857007204463),
    "rigid_object/fruit/apple_2": (0.664051601433261, 0.006872913203152897, 0.0035334126429101323, -0.7476468074519669),
    "rigid_object/fruit/apple_3": (0.3886113442346156, 0.31992832355134887, -0.857405486029146, 0.1071584035384638),
    "rigid_object/fruit/apple_4": (0.6903717099886804, 0.006742132422364131, 0.003777128196439463, -0.7234135601440523),
    "rigid_object/fruit/apple_5": (0.03207745232232624, 0.5748621893964995, -0.8167797911850816, -0.03708467293136827),
    "rigid_object/fruit/apple_6": (
        0.6796468289953105,
        0.006797008467217259,
        0.0036774614762911145,
        -0.7334987830866566,
    ),
    "rigid_object/fruit/apple_7": (
        0.22950317303674958,
        -0.0016513304889433553,
        -0.0007546791396832899,
        0.9733062196108049,
    ),
    "rigid_object/fruit/apple_8": (
        0.693994557950616,
        0.00017815483352882154,
        -0.00018485356340501962,
        -0.7199801994672802,
    ),
    "rigid_object/fruit/apple_9": (
        0.7695339816714786,
        0.02268538068438744,
        -0.0016457638342243976,
        -0.6382006863185332,
    ),
    "rigid_object/fruit/apple_10": (
        0.9972858083932086,
        -0.005004043043472503,
        -0.005902902424194126,
        -0.07321974920534761,
    ),
    "rigid_object/fruit/apple_11": (0.6749624326432645, 0.006776014385926711, -0.1300161559274973, -0.7262751540202687),
    "rigid_object/fruit/apple_12": (
        0.8055295219390157,
        -0.005937054533837982,
        -0.004674734919732878,
        -0.5925074577771938,
    ),
    "rigid_object/fruit/apple_13": (
        0.05867351624904284,
        -0.928755974849763,
        -0.34667438286179425,
        -0.11741648069684871,
    ),
    "rigid_object/fruit/apple_14": (
        0.003655892544101612,
        0.31889191417037316,
        -0.9274174177480908,
        -0.19542649458024988,
    ),
    "rigid_object/fruit/apple_15": (
        0.9733696341136969,
        0.009974556218663633,
        -0.020274770308494762,
        0.22812495984119444,
    ),
    "rigid_object/fruit/apple_17": (0.4980857099991006, 0.0, 0.0, -0.8671278022844683),
    "rigid_object/fruit/apple_18": (
        0.042376283860042135,
        -0.01022648834425969,
        -0.9434667476902532,
        -0.3285881396294365,
    ),
    "rigid_object/fruit/apple_19": (
        0.6640515031940337,
        0.0068729346396825125,
        0.0035335274799669163,
        -0.7476468939671529,
    ),
    "rigid_object/fruit/apple_20": (0.877253476960502, 0.1183439708060411, 0.459195588217979, 0.07456844839282344),
    "rigid_object/fruit/apple_21": (-0.07295084686620687, -0.20210501216336785, -0.974628969001181, 0.0626905956555133),
    "rigid_object/fruit/apple_22": (
        0.013041178708145694,
        0.024261631378228718,
        0.0217922019119524,
        -0.9993830100800182,
    ),
    "rigid_object/fruit/base4": (0.5978997060214928, 0.39868640437093406, -0.5592176441924104, -0.4133288266417903),
    "rigid_object/hamburger/base0": (
        0.165791089810839,
        -7.090096490571285e-05,
        1.8153084528896565e-06,
        0.9861608943316968,
    ),
    "rigid_object/hamburger/base1": (
        0.020767804996139075,
        0.004704507768784094,
        0.6989313787029103,
        -0.7148716624309184,
    ),
    "rigid_object/hamburger/base2": (0.6090420257587293, 0.47498308343811946, 0.3802410288117173, -0.5087982324217788),
    "rigid_object/hamburger/base3": (
        0.7100103475635252,
        -0.0031213689563170228,
        -0.0035587633959743422,
        -0.7041753322942036,
    ),
    "rigid_object/hamburger/base4": (
        0.019610331639590972,
        -1.3031019920401277e-05,
        2.1778102451888306e-05,
        0.9998076986345384,
    ),
    "rigid_object/hamburger/base5": (-0.4035225454592689, 0.584646485394616, 0.5597144095270832, 0.4267057794189621),
    "rigid_object/jam_jar/jam_0": (
        6.111355288666498e-17,
        0.9980600599162895,
        0.062258467696310126,
        3.8122316592052544e-18,
    ),
    "rigid_object/jam_jar/jam_1": (
        4.283403197532818e-17,
        -0.6995328286515083,
        -0.7146004629433286,
        4.3756658480638204e-17,
    ),
    "rigid_object/jam_jar/jam_2": (
        6.111355288666499e-17,
        0.9980600599162897,
        0.06225846769630879,
        3.812231659205173e-18,
    ),
    "rigid_object/jam_jar/jam_3": (
        6.111355288666498e-17,
        0.9980600599162895,
        0.06225846769631102,
        3.812231659205309e-18,
    ),
    "rigid_object/jam_jar/jam_4": (
        6.111355288666499e-17,
        0.9980600599162897,
        0.06225846769630879,
        3.812231659205173e-18,
    ),
    "rigid_object/jam_jar/jam_5": (
        0.00017484595829077317,
        -0.9516266597573981,
        -0.3072566818517607,
        3.640486151914521e-05,
    ),
    "rigid_object/jam_jar/jam_6": (
        4.283403197532818e-17,
        -0.6995328286515083,
        -0.7146004629433286,
        4.3756658480638204e-17,
    ),
    "rigid_object/milk_box/base0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "rigid_object/milk_box/base1": (
        0.015388588905807679,
        -1.2016667579305471e-05,
        -1.8494145657563359e-07,
        -0.9998815885828949,
    ),
    "rigid_object/milk_box/base2": (0.1962307502927482, 0.6684268803895175, 0.1896689712629865, -0.6918993276137239),
    "rigid_object/milk_box/base3": (0.3187803981559985, -0.6311870847594023, 0.31882967862661016, 0.6311335499015106),
    "rigid_object/mouse/base0": (0.7147100113928754, 5.584758105162333e-05, 7.225447700373328e-07, -0.6994209008138961),
    "rigid_object/mouse/base1": (0.714915258490238, 6.935467927294112e-05, -6.93956855536034e-06, -0.6992111042593696),
    "rigid_object/mouse/base2": (
        0.7125424068991247,
        -1.904217806939449e-05,
        -6.818322631010551e-05,
        -0.7016290425565673,
    ),
    "rigid_object/notebook/base0": (
        0.0072021514460704275,
        -0.007297858099492759,
        0.7076794125079613,
        -0.706459283606702,
    ),
    "rigid_object/notebook/base1": (
        0.007740748879762045,
        -0.0077197091891736975,
        0.706101648142598,
        -0.7080260937190956,
    ),
    "rigid_object/notebook/base2": (0.4150080509434407, -0.40046404963750737, -0.5837348815939931, -0.5715334203793347),
    "rigid_object/pet_collar/base0": (-0.25303284015117, -0.26342361120503305, 0.6568692788108657, -0.6596249945379763),
    "rigid_object/pet_collar/base1": (
        -0.19383743740309628,
        -0.20449396963646446,
        0.6771160294809845,
        -0.6797964010372726,
    ),
    "rigid_object/pet_collar/base2": (-0.3196144794666058, 0.33590822601608583, 0.6325031929561176, 0.6204449686397121),
    "rigid_object/pet_collar/base3": (
        0.32788641732772106,
        0.31937571060410747,
        0.6322183752392869,
        -0.6251316491891201,
    ),
    "rigid_object/rubiks_cube/base0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "rigid_object/rubiks_cube/base1": (
        0.6687821511852516,
        2.919658865386428e-05,
        -5.726392915376699e-05,
        -0.7434584252831014,
    ),
    "rigid_object/rubiks_cube/base2": (
        0.4744923784892481,
        0.47453247293785894,
        -0.5242241399822404,
        -0.5242756583544356,
    ),
    "rigid_object/sauce_can/base0": (
        7.309145065854062e-05,
        -0.7531161102841291,
        0.6578876188712279,
        4.908071697211232e-06,
    ),
    "rigid_object/sauce_can/base2": (
        1.6927740955390603e-05,
        -0.9981332933234074,
        -0.06107314019077427,
        4.478679130824254e-06,
    ),
    "rigid_object/sauce_can/base4": (
        0.7477000385010668,
        6.617444264543992e-05,
        3.631836298544316e-05,
        -0.6640366305614643,
    ),
    "rigid_object/sauce_can/base5": (
        2.0899244510945116e-05,
        0.01083148541285973,
        0.9999413059330816,
        0.0002513479974571119,
    ),
    "rigid_object/sauce_can/base6": (
        1.3534189991078394e-05,
        0.01643205957299317,
        -0.9998649730091054,
        -0.00015160645179438653,
    ),
    "rigid_object/soap/base0": (
        1.9968057788728727e-05,
        0.012341235158552753,
        -0.9999238018448862,
        -0.0002898622201224622,
    ),
    "rigid_object/soap/base1": (
        0.011367840022039489,
        -1.2198589838492672e-05,
        1.3341860031680715e-05,
        -0.9999353838555881,
    ),
    "rigid_object/soap/base2": (0.01125511916051954, 3.86023107469892e-06, -0.0002992036977216399, -0.999936614368595),
    "rigid_object/soap/base3": (
        0.010813873939358109,
        -7.083365093816289e-05,
        -7.660309649219392e-07,
        -0.999941525846602,
    ),
    "rigid_object/tea_box/base0": (0.7071067811865476, 0.7071067811865475, 0.0, 0.0),
    "rigid_object/tea_box/base1": (0.47717807884490604, -0.5218777168942212, -0.477056133890658, -0.5218832961462345),
    "rigid_object/tea_box/base2": (0.5038098063118875, -0.5037536688290171, 0.49616179323458703, -0.49621708469128933),
    "rigid_object/tea_box/base3": (
        8.807019113570611e-07,
        -0.017084414941389257,
        -0.9998540494035647,
        5.154249503408447e-05,
    ),
    "rigid_object/tea_box/base4": (0.5324027510275614, -0.4663376493736734, -0.5244189102335891, -0.4733511530189151),
    "rigid_object/tea_box/base5": (-0.5119272765474832, -0.4873813934378826, -0.5156146044161398, 0.48428444180049024),
    "rigid_object/whiteboard_eraser/base0": (
        0.5364274467458706,
        0.4622278824747708,
        0.46953280744884707,
        -0.5273802440078691,
    ),
    "irregular_object/brush/base0": (
        0.46808403439076945,
        -0.5797826590509012,
        -0.46922385175695863,
        -0.4738970161909559,
    ),
    "irregular_object/brush/base1": (0.47468295305503033, 0.5181524453120889, 0.5600532438103161, -0.43878753582297814),
    "irregular_object/brush/base2": (
        0.0016148895451207235,
        0.9967135413693278,
        0.010913916301597156,
        -0.08025207170990857,
    ),
    "irregular_object/brush/base3": (
        -0.05935658756907908,
        -0.6987041253204213,
        0.09218627849538974,
        -0.7069590022268263,
    ),
    "irregular_object/candlestick/base0": (
        0.15844658627316563,
        -0.6113351089399787,
        -0.14577649178333849,
        0.7615203728851034,
    ),
    "irregular_object/candlestick/base1": (
        -0.015236876182120353,
        0.7086160282985529,
        0.015561731289645116,
        0.7052581049246185,
    ),
    "irregular_object/candlestick/base2": (
        0.008784900554811426,
        -0.5974597221651277,
        -0.006545855089340406,
        -0.8018240815127468,
    ),
    "irregular_object/candlestick/base3": (
        0.29784562525833613,
        0.6070040844647886,
        -0.2416938617193524,
        -0.696001510174167,
    ),
    "irregular_object/candlestick/base4": (
        0.6720831418504689,
        -0.74034851649174,
        -0.010559651496021644,
        0.008764606617794877,
    ),
    "irregular_object/drill/base0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "irregular_object/drill/base1": (
        0.7361437116239085,
        -0.6767462224072746,
        -0.0070002434723984526,
        0.007614649393552405,
    ),
    "irregular_object/drill/base2": (
        0.7130570996060874,
        0.0022724122321193356,
        -0.0022343025693787985,
        -0.701098721105687,
    ),
    "irregular_object/drill/base3": (0.6391657713148191, 0.3189900229115755, -0.3124929428951326, -0.6261474608294314),
    "irregular_object/drill/base4": (0.7140766084470597, 0.0, 0.0, -0.7000675662168221),
    "irregular_object/drill/base5": (0.5705061347705941, -0.4297711316788527, 0.4211078808231581, -0.5590059724843948),
    "irregular_object/drill/base6": (
        0.7146358589751269,
        -6.240768256949646e-05,
        6.108560765581927e-05,
        -0.6994966629232139,
    ),
    "irregular_object/hammer/hammer_seed_712": (
        0.5695253122175317,
        -0.5604660008706223,
        -0.4311355492975403,
        -0.4190953575781091,
    ),
    "irregular_object/knife/base0": (0.5066625174103193, 0.5039312400601829, -0.49330586744952626, -0.4959795559120502),
    "irregular_object/ladle/ladle_0": (
        0.2233319268486333,
        0.6985023977056783,
        -0.6697450000517587,
        -0.11687123579035492,
    ),
    "irregular_object/ladle/ladle_1": (
        0.5629027025588011,
        0.43312598876799935,
        0.24238067600931434,
        -0.6609039515716402,
    ),
    "irregular_object/ladle/ladle_2": (
        -0.04730725478372287,
        0.7059304698782003,
        -0.6675132242067873,
        -0.23205665440023682,
    ),
    "irregular_object/ladle/ladle_3": (
        0.10736257182660834,
        -0.6837189889938142,
        -0.7190216766630702,
        -0.06332022385210184,
    ),
    "irregular_object/ladle/ladle_4": (
        -0.020825324532196973,
        0.6832950178899683,
        0.695844288503464,
        0.22017027624541954,
    ),
    "irregular_object/payment_sign/base0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "irregular_object/payment_sign/base1": (
        0.01037611883987793,
        1.311856092559476e-07,
        -1.2642352030304033e-05,
        -0.999946166549967,
    ),
    "irregular_object/payment_sign/base2": (
        0.6028975722192985,
        -0.79764688316061,
        0.01321117780043647,
        -0.009971558422093187,
    ),
    "irregular_object/payment_sign/base3": (0.01409979223260501, 0.0, 0.0, -0.9999005929886218),
    "irregular_object/peeler/peeler001": (
        0.7170693527728885,
        0.009115690497716664,
        -0.014845944460763042,
        -0.6967840737514661,
    ),
    "irregular_object/peeler/peeler002": (
        0.0011369560781685248,
        0.7138557095312261,
        -0.7002911688216621,
        -0.0010060670636494744,
    ),
    "irregular_object/peeler/peeler003": (
        0.7124506649998031,
        -0.0032085862183988995,
        0.003141903470349967,
        -0.7017078333312238,
    ),
    "irregular_object/peeler/peeler004": (
        0.4658082783464934,
        -0.45314342025938464,
        -0.5428268975240879,
        -0.53199872915626,
    ),
    "irregular_object/peeler/peeler005": (
        0.7570913829256499,
        -0.009515175719458369,
        0.02450553412638473,
        -0.6527798848983748,
    ),
    "irregular_object/peeler/peeler006": (
        0.5548282680171945,
        0.545331449173167,
        0.45012621623572796,
        -0.43836696158474364,
    ),
    "irregular_object/phone_stand/base0": (1.0, 0.0, 0.0, 0.0),
    "irregular_object/phone_stand/base1": (
        0.2939438342539067,
        0.649897083853234,
        -0.6385867718453009,
        -0.2888559113595772,
    ),
    "irregular_object/phone_stand/base2": (
        0.4296683349027164,
        -0.5713344442876112,
        0.5588511844936899,
        -0.420294454332309,
    ),
    "irregular_object/phone_stand/base3": (
        -0.01349428021208901,
        0.7635842560988135,
        0.16746869925557473,
        0.6234670985779642,
    ),
    "irregular_object/phone_stand/base4": (
        0.7205073935938608,
        -4.077610906462303e-05,
        6.526168646979636e-05,
        -0.6934472509533817,
    ),
    "irregular_object/phone_stand/base5": (
        0.4912812511768249,
        -0.5144806494868758,
        0.5082461411924011,
        -0.4854258475902677,
    ),
    "irregular_object/phone_stand/base6": (
        0.7087088881405333,
        4.63466442052041e-06,
        -4.61368638803099e-06,
        -0.7055010360218068,
    ),
    "irregular_object/pizza_cutter/pizzacutter001": (
        0.3163569497439621,
        0.6568758283597951,
        0.6473575496118056,
        -0.22217252176164373,
    ),
    "irregular_object/pizza_cutter/pizzacutter002": (
        0.5066281156219649,
        0.5066281156219647,
        -0.4932828321169681,
        -0.4932828321169682,
    ),
    "irregular_object/pizza_cutter/pizzacutter003": (
        0.007671467785114896,
        0.007666660962443239,
        -0.7068435696223531,
        -0.7072867445210878,
    ),
    "irregular_object/pizza_cutter/pizzacutter004": (
        -0.03145055464930531,
        0.8676538336504762,
        0.4952153004069623,
        -0.030813857381462216,
    ),
    "irregular_object/pizza_cutter/pizzacutter005": (
        0.007828099227202878,
        0.007823732997670122,
        -0.7068662034504811,
        -0.7072606877834884,
    ),
    "irregular_object/pizza_cutter/pizzacutter006": (
        0.02610793468655983,
        0.027348719268111457,
        -0.7065777010027943,
        -0.70662463567753,
    ),
    "irregular_object/rack/base0": (0.7071067811865476, 0.0, 0.7071067811865475, 0.0),
    "irregular_object/scanner/base0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "irregular_object/scanner/base1": (
        0.17860458537324614,
        -0.6922424181563067,
        0.677373968477275,
        -0.17339360835425174,
    ),
    "irregular_object/scanner/base2": (
        0.012405447291175464,
        -0.7143292593339958,
        0.6995981595359467,
        -0.011925993072551707,
    ),
    "irregular_object/scanner/base3": (
        0.7080817577782483,
        0.01201640455438846,
        0.02119245161337048,
        -0.7057100752560264,
    ),
    "irregular_object/scanner/base4": (
        0.22174939416660241,
        0.6594433562598714,
        -0.6841306405191419,
        -0.2189222071292217,
    ),
    "irregular_object/screwdriver/043_phillips_screwdriver_google_16k": (
        -0.11637674559185265,
        0.18255957658069166,
        -0.7245603880832834,
        -0.6543246121801699,
    ),
    "irregular_object/screwdriver/base0": (
        0.490805657876064,
        0.5192246028633102,
        -0.5084488966802239,
        -0.48061974308484756,
    ),
    "irregular_object/small_shovel/base0": (
        0.48187680542541156,
        0.2990947329668958,
        0.6011470686560266,
        -0.562991373780032,
    ),
    "irregular_object/small_shovel/base1": (
        0.03508714133003415,
        0.7174255932239302,
        -0.6949219412554825,
        -0.03395447337671694,
    ),
    "irregular_object/small_shovel/base2": (
        0.11280144866544382,
        0.7154802874472296,
        -0.68105353362719,
        -0.1073772591721581,
    ),
    "irregular_object/small_shovel/base3": (
        0.07868562937094987,
        0.7042197462796668,
        -0.7012502530279571,
        -0.07830200066745,
    ),
    "irregular_object/spatula/spatula_0": (
        0.003661944137702794,
        0.6845980151060699,
        -0.6820040381056489,
        -0.25725986839293524,
    ),
    "irregular_object/spatula/spatula_1": (0.7146001702007583, 0.0, 0.0, -0.6995331276995016),
    "irregular_object/spatula/spatula_2": (
        -0.04618021942797278,
        0.6935384078847121,
        0.7129171691741163,
        0.09284920042244665,
    ),
    "irregular_object/spatula/spatula_3": (
        0.0015340961869476034,
        0.7147187309815654,
        -0.6994086991372062,
        -0.0015012342225742593,
    ),
    "irregular_object/spatula/spatula_4": (
        0.02493132764834631,
        -0.7142685529715276,
        0.6990018446912613,
        -0.024398447816714797,
    ),
    "irregular_object/spatula/spatula_5": (
        0.8660038203763941,
        -0.00654584135214142,
        -0.0030232343264144407,
        0.4999853948953813,
    ),
    "irregular_object/spatula/spatula_6": (
        0.0023040542148294253,
        0.721318642108751,
        -0.6925959157574636,
        -0.002237265438690504,
    ),
    "irregular_object/spatula/spatula_7": (
        0.7134360813008142,
        0.02804143450832314,
        -0.027498349889248968,
        -0.6996188080678092,
    ),
    "irregular_object/spatula/spatula_8": (
        0.7145316489319092,
        -0.008282871082060345,
        0.008108705942246447,
        -0.6995070876047124,
    ),
    "irregular_object/spatula/spatula_9": (
        0.044243253259628246,
        -0.7132295831854982,
        0.6981907396708533,
        -0.043310359591114636,
    ),
    "irregular_object/spatula/spatula_10": (
        0.7116088054876435,
        0.06532087896654228,
        -0.06394355110347,
        -0.6966041293272425,
    ),
    "irregular_object/spatula/spatula_11": (
        -0.081864465362413,
        0.6930229570317405,
        0.7110597429521929,
        0.08608967586575204,
    ),
    "irregular_object/spatula/spatula_12": (
        0.713484219026754,
        0.029908476366229737,
        -0.029318854411884632,
        -0.6994184420053624,
    ),
    "irregular_object/spatula/spatula_13": (
        0.012904055335228974,
        -0.7184675453806958,
        0.6953386522956955,
        -0.011917642977923044,
    ),
    "irregular_object/tea_strainer/base1": (
        0.5519681443523151,
        0.27923390504416806,
        0.46419240638409554,
        -0.6339440067934935,
    ),
    "irregular_object/tea_strainer/base4": (
        0.5961748200837783,
        0.2780123089859595,
        0.49425304326104275,
        -0.5683297187175486,
    ),
    "irregular_object/tea_strainer/base5": (
        0.5496891902975344,
        0.3103936795690741,
        0.505387355368169,
        -0.5882866467867343,
    ),
    "irregular_object/tea_strainer/base6": (
        0.6049594541607363,
        -0.19632904333682177,
        -0.3628495031720445,
        -0.6810427325886333,
    ),
    "irregular_object/tea_strainer/base7": (
        0.9858371362644441,
        0.1677042620684289,
        0.00010884590339884605,
        0.0006398426156691234,
    ),
    "irregular_object/trophy/base0": (0.7071067811865476, 0.0, 0.7071067811865475, 0.0),
    "irregular_object/trophy/base1": (0.3597431188004385, 0.6039616743055436, -0.3304236752590961, -0.6297899485336753),
    "irregular_object/trophy/base2": (
        0.6504531283276683,
        -0.30020654160898874,
        0.6311714865959172,
        -0.29733703895112107,
    ),
    "irregular_object/trophy/base3": (
        0.004785852233293438,
        -0.6706325157284119,
        -0.004326926253945711,
        -0.7417616882634039,
    ),
    "irregular_object/trophy/base4": (0.5084023601535621, 0.5015579084185533, -0.4915026579836128, -0.4983892473640834),
    "irregular_object/wooden_mallet/base0": (0.9238795325112867, 0.0, 0.0, 0.3826834323650898),
    "irregular_object/wooden_mallet/base1": (
        0.13968039832014512,
        0.699177844529133,
        -0.6875826324879885,
        -0.1373675782184744,
    ),
    "irregular_object/wooden_mallet/base2": (
        0.7118355786729533,
        0.06269869518975965,
        -0.06137824081579503,
        -0.6968440959864707,
    ),
    "irregular_object/wooden_mallet/base3": (
        0.05008706214258071,
        0.7128043091650651,
        -0.6978515156932835,
        -0.049036364936914885,
    ),
    "irregular_object/wooden_mallet/base4": (
        0.6735968871205693,
        0.2401662601582585,
        -0.23474557576041233,
        -0.6583934354198765,
    ),
}


def throw_object_model_variants() -> list[ThrowObjectSceneVariant]:
    """Combine each kitchen with each throwing object without opening any assets."""
    return [
        replace(scene, slug=f"{scene.slug}-{asset_id.replace('/', '-')}", object_asset_id=asset_id)
        for scene in SCENE_VARIANTS
        for asset_id in OBJECT_ROTATIONS
    ]
