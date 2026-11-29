# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain randomization, applied to every task and configured from one YAML file.

:func:`apply_domain_randomization` reads the configuration, inspects an environment configuration
to see what it actually contains - lights, fixed cameras, manipulable objects, a robot - and adds the
matching event terms. It is called for every task from
:func:`ExtrinsicDexterity.utils.registration.register_scene_variants`, so a task gets randomized
without having to ask for it.

Isaac Lab 2.3 ships event terms for object poses and joint states but none for lights or cameras,
so those two are implemented here as class-based terms that remember each entity's nominal value
and perturb around it. Perturbing around the nominal rather than the current value is what stops
the randomization from drifting across resets.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import yaml

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import LightCfg
from isaaclab.sim.utils import find_matching_prims, safe_set_attribute_on_usd_prim

from . import mdp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

##
# Configuration.
##

CONFIG_ENV_VAR = "EXTRINSIC_DEXTERITY_DR_CONFIG"
"""Environment variable pointing at the randomization YAML file."""

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "domain_randomization.yaml")
"""The YAML shipped with the extension, used when the environment variable is unset."""


ROBOT_ENTITY = "robot"
"""Scene entity name of the robot."""


@dataclass(frozen=True)
class GroupCfg:
    """One switchable group of randomization."""

    enabled: bool = False
    values: dict = field(default_factory=dict)

    def get(self, key: str, default):
        return self.values.get(key, default)


@dataclass(frozen=True)
class DomainRandomizationCfg:
    """The parsed contents of the randomization YAML."""

    enabled: bool = False
    camera: GroupCfg = field(default_factory=GroupCfg)
    light: GroupCfg = field(default_factory=GroupCfg)
    target_object: GroupCfg = field(default_factory=GroupCfg)
    robot: GroupCfg = field(default_factory=GroupCfg)

    def active(self, group: GroupCfg) -> bool:
        """Whether a group should be applied: both it and the global switch must be on."""
        return self.enabled and group.enabled


def config_path() -> str:
    """Path of the randomization YAML currently in effect."""
    return os.path.expanduser(os.environ.get(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH))


def load_config(path: str | None = None) -> DomainRandomizationCfg:
    """Read the randomization YAML.

    A missing file is not an error: randomization simply stays off, which is the safe default for
    something that silently changes what gets recorded.
    """
    path = path or config_path()
    if not os.path.isfile(path):
        print(f"[ExtrinsicDexterity] no domain randomization config at {path}; randomization disabled")
        return DomainRandomizationCfg()
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    def group(name: str) -> GroupCfg:
        values = raw.get(name) or {}
        return GroupCfg(enabled=bool(values.get("enabled", False)), values=values)

    return DomainRandomizationCfg(
        enabled=bool(raw.get("enabled", False)),
        camera=group("camera"),
        light=group("light"),
        target_object=group("target_object"),
        robot=group("robot"),
    )


##
# Custom event terms.
##


class randomize_center_of_mass(ManagerTermBase):
    """Perturb authored CoM positions for rigid objects and articulations.

    PhysX returns (environments, 7) for rigid objects and
    (environments, bodies, 7) for articulations. Only the XYZ offset changes;
    inertia-frame rotations and unselected environments/bodies are preserved.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._asset = env.scene[cfg.params["asset_cfg"].name]
        nominal = self._asset.root_physx_view.get_coms().cpu().clone()
        if nominal.ndim not in (2, 3) or nominal.shape[-1] != 7:
            raise ValueError(f"Expected rigid-body CoM shape (N, 7) or (N, B, 7), got {nominal.shape}")
        self._nominal = nominal[:, None, :] if nominal.ndim == 2 else nominal
        # Expose the authored reference for per-episode recording of actual offsets.
        self._asset._extdex_nominal_com = nominal.clone()
        self._geometry_ranges = None
        self._asset._extdex_com_mode = cfg.params.get('com_mode', 'fixed')
        if self._asset._extdex_com_mode == 'geometry':
            from isaaclab.sim import get_current_stage
            from .com_geometry import collision_bounds_m
            if self._nominal.shape[1] != 1:
                raise ValueError('Geometry-relative COM requires a single rigid body')
            bounds = torch.tensor([collision_bounds_m(get_current_stage().GetPrimAtPath(path))
                                   for path in self._asset.root_physx_view.prim_paths], dtype=nominal.dtype)
            if bounds.shape != (len(nominal), 2, 3):
                raise ValueError('COM collision bounds do not match the rigid-body view')
            size = bounds[:, 1] - bounds[:, 0]
            center = self._nominal[:, 0, :3]
            clearance = torch.minimum(center - bounds[:, 0], bounds[:, 1] - center)
            if not torch.isfinite(clearance).all() or (clearance <= 0).any():
                raise ValueError('Authored COM must lie strictly inside collision bounds')
            fraction, cap = cfg.params['com_size_fraction'], cfg.params['com_max_offset_m']
            if not math.isfinite(fraction) or not 0 < fraction <= .5 or not math.isfinite(cap) or cap <= 0:
                raise ValueError('Geometry COM requires fraction in (0, .5] and positive finite cap')
            half = torch.minimum(torch.clamp(size * fraction, max=cap), .8 * clearance)
            self._geometry_ranges = torch.stack((-half, half), dim=-1)[:, None]
            self._asset._extdex_com_bounds_m = bounds
            self._asset._extdex_com_size_m = size
            self._asset._extdex_com_half_ranges_m = half
            self._asset._extdex_com_size_fraction = fraction
            self._asset._extdex_com_max_offset_m = cap

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None,
                 com_range: dict[str, tuple[float, float]], asset_cfg: SceneEntityCfg,
                 com_mode: str = 'fixed', com_size_fraction: float = .15,
                 com_max_offset_m: float = .015) -> None:
        ids = (torch.arange(len(self._nominal), dtype=torch.long) if env_ids is None
               else torch.as_tensor(env_ids, dtype=torch.long, device="cpu"))
        if not len(ids):
            return
        coms = self._asset.root_physx_view.get_coms().cpu().clone()
        bodies = coms[:, None, :] if coms.ndim == 2 else coms
        body_ids = torch.arange(bodies.shape[1], dtype=torch.long)[asset_cfg.body_ids]
        ranges = (torch.tensor([com_range.get(axis, (0.0, 0.0)) for axis in "xyz"], dtype=coms.dtype)
                  if self._geometry_ranges is None else self._geometry_ranges[ids])
        offsets = torch.rand((len(ids), len(body_ids), 3), dtype=coms.dtype)
        offsets = ranges[..., 0] + offsets * (ranges[..., 1] - ranges[..., 0])
        bodies[ids[:, None], body_ids, :3] = self._nominal[ids[:, None], body_ids, :3] + offsets
        self._asset.root_physx_view.set_coms(coms, ids)
        actual = self._asset.root_physx_view.get_coms().cpu()
        if not torch.allclose(actual[ids], coms[ids], atol=1e-7, rtol=1e-5):
            raise RuntimeError('COM randomization readback mismatch')
        if self._geometry_ranges is not None:
            import json
            actual_bodies = actual[:, None, :] if actual.ndim == 2 else actual
            print('Object COM: ' + json.dumps(dict(mode='geometry', env_ids=ids.tolist(),
                half_ranges_m=self._asset._extdex_com_half_ranges_m[ids].tolist(),
                offsets_m=(actual_bodies[ids, 0, :3]-self._nominal[ids, 0, :3]).tolist())), flush=True)


class randomize_object_mass(ManagerTermBase):
    """Uniformly scale authored mass and inertia without compounding across resets."""

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        import hashlib
        self._asset = env.scene[cfg.params['asset_cfg'].name]
        view = self._asset.root_physx_view
        self._masses = view.get_masses().cpu().clone()
        self._inertias = view.get_inertias().cpu().clone()
        if self._masses.ndim != 2 or self._masses.shape[1] != 1:
            raise ValueError('Object mass scaling requires a single rigid body per environment')
        if not torch.isfinite(self._masses).all() or not (self._masses > 0).all():
            raise ValueError('Authored object masses must be finite and positive')
        salt = int.from_bytes(hashlib.sha256(
            ('mass:' + cfg.params['asset_cfg'].name).encode()).digest()[:4], 'little')
        self._rng = torch.Generator(device='cpu').manual_seed((int(env.cfg.seed) + salt) % (2**63 - 1))
        self._asset._extdex_nominal_mass = self._masses.clone()
        self._asset._extdex_nominal_inertia = self._inertias.clone()
        self._asset._extdex_mass_scale_range = tuple(cfg.params['scale_range'])

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None,
                 scale_range: tuple[float, float], asset_cfg: SceneEntityCfg) -> None:
        ids = (torch.arange(len(self._masses), dtype=torch.long) if env_ids is None
               else torch.as_tensor(env_ids, dtype=torch.long, device='cpu'))
        if not len(ids):
            return
        scales = torch.empty(len(ids), dtype=self._masses.dtype).uniform_(
            *scale_range, generator=self._rng)
        view = self._asset.root_physx_view
        masses = view.get_masses().cpu().clone()
        inertias = view.get_inertias().cpu().clone()
        # PhysX diagonalizes actor-frame inertia and may permute principal axes.
        # Keep that new rotation: restoring the old quaternion would rotate the
        # new diagonal moments into the wrong actor-frame inertia tensor.
        coms = view.get_coms().cpu().clone()
        masses[ids] = self._masses[ids] * scales[:, None]
        inertias[ids] = self._inertias[ids] * scales.reshape(
            (len(ids),) + (1,) * (inertias.ndim - 1))
        view.set_masses(masses, ids)
        view.set_inertias(inertias, ids)
        refactored_coms = view.get_coms().cpu().clone()
        if not torch.equal(refactored_coms[ids, :3], coms[ids, :3]):
            refactored_coms[ids, :3] = coms[ids, :3]
            view.set_coms(refactored_coms, ids)
        for field, expected in (('masses', masses), ('inertias', inertias), ('coms', refactored_coms)):
            actual = getattr(view, f'get_{field}')().cpu()
            if not torch.allclose(actual[ids], expected[ids], atol=1e-6, rtol=1e-5):
                raise RuntimeError(f'Object mass randomization {field} readback mismatch')
        print(f'Object mass: scales={scales.tolist()}; mass_kg={masses[ids, 0].tolist()}', flush=True)


def configure_object_mass(env_cfg, settings, entity_names):
    """Install relative mass scaling for explicitly selected source objects."""
    bounds = settings.get('mass_scale_range', [0.5, 2.0])
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       and math.isfinite(v) for v in bounds)
            or not 0 < bounds[0] <= bounds[1]):
        raise ValueError('mass_scale_range must contain two finite positive ordered values')
    added = []
    for entity_name in entity_names:
        name = f'dr_mass_{entity_name}'
        setattr(env_cfg.events, name, EventTerm(func=randomize_object_mass, mode='reset',
            params={'asset_cfg': SceneEntityCfg(entity_name), 'scale_range': tuple(bounds)}))
        added.append(name)
    return added


def configure_collection_mass(cfg):
    """Opt only the thrown source into relative mass/inertia randomization."""
    if len(getattr(cfg, 'payload_body_names', ())) > 1:
        raise ValueError('Collection mass randomization requires a single rigid source body')
    configure_object_mass(cfg, load_config().target_object.values, ['manipulated_object'])


class randomize_object_friction(ManagerTermBase):
    """Scale an object's authored friction, preserving restitution and shape ratios.

    One of 64 fixed scale buckets is selected per object/environment on reset.
    A private RNG avoids changing mass/CoM or other randomization draws when this
    term is enabled. The collector's checkpoints preserve the sampled material
    through pickup retries and throw corrections.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        import hashlib
        self._asset = env.scene[cfg.params['asset_cfg'].name]
        self._nominal = self._asset.root_physx_view.get_material_properties().cpu().clone()
        if self._nominal.ndim != 3 or self._nominal.shape[-1] != 3:
            raise ValueError('Object friction requires material tensors shaped (env, shape, 3)')
        low, high = cfg.params['scale_range']
        self._buckets = torch.linspace(low, high, 64, dtype=self._nominal.dtype)
        salt = int.from_bytes(hashlib.sha256(cfg.params['asset_cfg'].name.encode()).digest()[:4], 'little')
        self._rng = torch.Generator(device='cpu').manual_seed((int(env.cfg.seed) + salt) % (2**63 - 1))
        self._asset._extdex_nominal_material = self._nominal.clone()
        self._asset._extdex_friction_scale_range = (low, high)

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None,
                 scale_range: tuple[float, float], asset_cfg: SceneEntityCfg,
                 bucket_index_range: tuple[int, int] | None = None) -> None:
        ids = (torch.arange(len(self._nominal), dtype=torch.long) if env_ids is None
               else torch.as_tensor(env_ids, dtype=torch.long, device='cpu'))
        if not len(ids):
            return
        low, high = (0, 64) if bucket_index_range is None else bucket_index_range
        if not 0 <= low < high <= 64:
            raise ValueError('Friction bucket range must be a nonempty subset of [0, 64)')
        scales = self._buckets[torch.randint(low, high, (len(ids),), generator=self._rng)]
        materials = self._asset.root_physx_view.get_material_properties().cpu().clone()
        materials[ids, :, :2] = self._nominal[ids, :, :2] * scales[:, None, None]
        self._asset.root_physx_view.set_material_properties(materials, ids)
        actual = self._asset.root_physx_view.get_material_properties().cpu()
        if not torch.allclose(actual[ids], materials[ids], atol=1e-6, rtol=0):
            raise RuntimeError(f'Object friction readback mismatch: requested={materials[ids].tolist()}, actual={actual[ids].tolist()}')
        print(f'Object friction: scales={scales.tolist()}; material={actual[ids, 0].tolist()}', flush=True)


def configure_object_friction(env_cfg, settings, entity_names):
    """Shared object-only friction configuration for domain DR and collection."""
    bounds = settings.get('friction_scale_range', [0.5, 1.5])
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bounds)
            or not 0 < bounds[0] <= bounds[1]):
        raise ValueError('friction_scale_range must contain two finite positive ordered values')
    added = []
    for entity_name in entity_names:
        name = f'dr_friction_{entity_name}'
        setattr(env_cfg.events, name, EventTerm(func=randomize_object_friction, mode='reset',
            params={'asset_cfg': SceneEntityCfg(entity_name), 'scale_range': tuple(bounds)}))
        added.append(name)
    return added


def configure_collection_friction(cfg):
    """Opt only the thrown source into the shared YAML friction settings.

    Throwing tasks disable general domain DR to preserve their reset contract;
    this explicit collection opt-in does not enable mass/pose/robot DR.
    """
    if len(getattr(cfg, 'payload_body_names', ())) > 1:
        raise ValueError('Collection friction randomization requires a single rigid source body')
    settings = load_config().target_object.values
    configure_object_friction(cfg, settings, ['manipulated_object'])


def configure_collection_com(cfg, span, mode='fixed', size_fraction=.15, max_offset_m=.015):
    """Opt a rigid-source collector into CoM-only reset randomization."""
    if mode == 'fixed' and span <= 0:
        return
    if len(getattr(cfg, 'payload_body_names', ())) > 1:
        raise ValueError('Collection CoM randomization currently supports a single rigid source body')
    cfg.collection_com_range_m = float(span) if mode == 'fixed' else None
    cfg.collection_com_mode = mode
    cfg.events.dr_com_manipulated_object = EventTerm(
        func=randomize_center_of_mass, mode='reset',
        params={'asset_cfg': SceneEntityCfg('manipulated_object'),
                'com_range': {axis: (-float(span), float(span)) for axis in 'xyz'},
                'com_mode': mode, 'com_size_fraction': size_fraction, 'com_max_offset_m': max_offset_m})



class randomize_supported_source_pose(ManagerTermBase):
    """Resample only the source pose, without perturbing the mass/COM RNG stream."""

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        import numpy as np
        self._asset = env.scene[cfg.params['asset_cfg'].name]
        self._nominal = self._asset.data.default_root_state[:, :7].cpu().numpy().copy()
        self._rng = np.random.default_rng(np.random.SeedSequence([int(env.cfg.seed), 9137]))

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None,
                 asset_cfg: SceneEntityCfg, spawn_spec: dict) -> None:
        import json
        from .spawn_pose import sample_supported_pose
        ids = (torch.arange(len(self._nominal), device=env.device) if env_ids is None
               else torch.as_tensor(env_ids, dtype=torch.long, device=env.device))
        if not len(ids):
            return
        poses, yaws = [], []
        for index in ids.cpu().tolist():
            pose, yaw = sample_supported_pose(self._rng, self._nominal[index], **spawn_spec)
            poses.append(pose.tolist()); yaws.append(yaw)
        local = torch.tensor(poses, dtype=self._asset.data.default_root_state.dtype, device=env.device)
        world = local.clone()
        world[:, :3] += env.scene.env_origins[ids]
        self._asset.write_root_pose_to_sim(world, env_ids=ids)
        self._asset.write_root_velocity_to_sim(torch.zeros((len(ids), 6), device=env.device), env_ids=ids)
        print('Object spawn: '+json.dumps(dict(env_ids=ids.cpu().tolist(), local_poses=poses,
              world_yaw_offsets_deg=yaws)), flush=True)


def configure_collection_pose(cfg):
    """Opt a rigid source into supported XY/yaw jitter; preserve other reset terms."""
    if len(getattr(cfg, 'payload_body_names', ())) > 1 or getattr(cfg, 'compound_object_name', None):
        raise ValueError('Collection spawn randomization requires a single rigid source body')
    surface = getattr(cfg.scene, 'work_surface', None) or getattr(cfg.scene, 'table', None)
    vertices = getattr(cfg, 'object_support_vertices', ())
    if surface is None or not len(vertices):
        raise ValueError('Collection spawn randomization needs counter geometry and a source collision hull')
    settings = load_config().target_object.values
    cfg.events.dr_pose_manipulated_object = EventTerm(func=randomize_supported_source_pose, mode='reset',
        params=dict(asset_cfg=SceneEntityCfg('manipulated_object'), spawn_spec=dict(
            support_vertices=vertices, surface_center=surface.init_state.pos,
            surface_size=surface.spawn.size, surface_rotation=surface.init_state.rot,
            position_range_m=float(settings.get('position_range_m', .10)),
            yaw_range_deg=float(settings.get('yaw_range_deg', 180.)),
            pickup_constraints=getattr(cfg, 'pickup_spawn_constraints', None))))


class randomize_light_intensity(ManagerTermBase):
    """Scale every matching light's intensity, relative to the value it was configured with.

    Lights are plain USD prims rather than scene assets with a physics view, so this reaches the
    stage directly. The nominal intensity is read once, on the first call, so repeated resets do
    not compound.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._prims: list = []
        self._nominal: list[float] = []

    def _resolve(self, prim_path_expr: str) -> None:
        """Find the lights and remember how bright they started."""
        from pxr import UsdLux

        self._prims = find_matching_prims(prim_path_expr)
        for prim in self._prims:
            light = UsdLux.LightAPI(prim)
            attr = light.GetIntensityAttr()
            self._nominal.append(float(attr.Get()) if attr and attr.Get() is not None else 1000.0)
        if not self._prims:
            print(f"[ExtrinsicDexterity] no lights matched '{prim_path_expr}'; intensity is not randomized")

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        prim_path_expr: str,
        intensity_scale_range: tuple[float, float],
    ) -> None:
        if not self._prims and not self._nominal:
            self._resolve(prim_path_expr)
        low, high = intensity_scale_range
        for prim, nominal in zip(self._prims, self._nominal):
            scale = float(torch.empty(1).uniform_(low, high).item())
            safe_set_attribute_on_usd_prim(prim, "inputs:intensity", nominal * scale, camel_case=True)


class randomize_camera_pose(ManagerTermBase):
    """Randomize selected cameras around their nominal pose and calibration.

    Use the camera API for intrinsics so RGB-D projection matches the rendered
    field of view. Moving a camera also requires live pose refresh: the default
    fixed-camera buffer otherwise retains the pose from before reset events.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._nominal_pos: torch.Tensor | None = None
        self._nominal_quat: torch.Tensor | None = None
        self._nominal_intrinsics: torch.Tensor | None = None
        self._nominal_focal: float | None = None

    def _capture(self, env: ManagerBasedEnv, sensor_name: str) -> None:
        sensor = env.scene.sensors[sensor_name]
        self._nominal_pos = sensor.data.pos_w.clone()
        self._nominal_quat = sensor.data.quat_w_world.clone()
        self._nominal_intrinsics = sensor.data.intrinsic_matrices.clone()
        self._nominal_focal = float(getattr(sensor.cfg.spawn, "focal_length", 24.0))

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None,
                 sensor_name: str, position_range_m: float, fov_range_deg: float) -> None:
        if self._nominal_pos is None:
            self._capture(env, sensor_name)
        sensor = env.scene.sensors[sensor_name]
        ids = (torch.arange(len(self._nominal_pos), device=self._nominal_pos.device) if env_ids is None
               else torch.as_tensor(env_ids, dtype=torch.long, device=self._nominal_pos.device))
        if not len(ids):
            return
        sensor.cfg.update_latest_camera_pose = True
        if position_range_m > 0.0:
            positions = self._nominal_pos[ids]
            offset = torch.empty_like(positions).uniform_(-position_range_m, position_range_m)
            sensor.set_world_poses(positions=positions + offset,
                                   orientations=self._nominal_quat[ids], env_ids=ids, convention="world")
        if fov_range_deg > 0.0:
            # Derive FOV from the actual nominal calibration, preserving pixel aspect.
            matrices = self._nominal_intrinsics[ids].clone()
            width = sensor.image_shape[1]
            nominal_fov = 2 * torch.atan(width / (2 * matrices[:, 0, 0]))
            delta = torch.empty_like(nominal_fov).uniform_(-fov_range_deg, fov_range_deg)
            fov = (nominal_fov + torch.deg2rad(delta)).clamp(math.radians(5), math.radians(170))
            focal_pixels = width / (2 * torch.tan(fov / 2))
            scale = focal_pixels / matrices[:, 0, 0]
            matrices[:, 0, 0] *= scale
            matrices[:, 1, 1] *= scale
            sensor.set_intrinsic_matrices(matrices, focal_length=self._nominal_focal, env_ids=ids)
        # Invalidate sensor frames after changing optics/pose, before the next render.
        sensor.reset(ids)



##
# Application.
##


def _light_prim_paths(scene_cfg) -> list[str]:
    """Prim paths of every light entity in a scene configuration.

    Matched on :class:`~isaaclab.sim.LightCfg`, the base of every light spawner (dome, distant,
    disk, cylinder, sphere), rather than on the class name.
    """
    return [
        entity.prim_path
        for entity in vars(scene_cfg).values()
        if isinstance(getattr(entity, "spawn", None), LightCfg)
    ]


def _is_kinematic(entity) -> bool:
    """Whether a rigid object is pinned in place rather than simulated."""
    rigid_props = getattr(getattr(entity, "spawn", None), "rigid_props", None)
    return bool(getattr(rigid_props, "kinematic_enabled", False))


def _rigid_object_names(scene_cfg) -> list[str]:
    """Names of the manipulable objects in a scene configuration.

    Matched on :class:`~isaaclab.assets.RigidObjectCfg` rather than on a fixed entity name, so a
    task is free to call its object what it actually is - ``book``, ``mug``, ``lid`` - and still
    get randomized. Static props are excluded two ways: as
    :class:`~isaaclab.assets.AssetBaseCfg` they have no rigid body at all, and as kinematic rigid
    bodies they have one that physics never moves. The second case matters - a task that builds a
    fixture out of kinematic boxes (a target bin, a work surface) would otherwise have its scenery
    scattered and re-massed on every reset, which is not what randomizing "the object" means.
    """
    return [
        name
        for name, entity in vars(scene_cfg).items()
        if isinstance(entity, RigidObjectCfg) and not _is_kinematic(entity)
    ]


def _fixed_camera_names(scene_cfg) -> list[str]:
    """Names of the fixed cameras in a scene configuration.

    Cameras parented to a robot link - wrist cameras - are skipped: their pose is a property of the
    robot, not a free viewpoint to jitter.
    """
    names = []
    for name, entity in vars(scene_cfg).items():
        if (isinstance(entity, CameraCfg) and "/Robot/" not in entity.prim_path
                and not getattr(entity, "mount_body_name", None)):
            names.append(name)
    return names


def apply_domain_randomization(env_cfg, cfg: DomainRandomizationCfg | None = None) -> list[str]:
    """Add the configured randomization terms to a fully-built environment configuration.

    Must be called *after* the scene entities have been filled in, since it decides what to
    randomize by looking at what the scene actually contains.

    Args:
        env_cfg: The environment configuration to modify in place.
        cfg: Parsed randomization settings. Defaults to the shipped YAML.

    Returns:
        Names of the event terms that were added, in the order they were added.
    """
    cfg = cfg if cfg is not None else load_config()
    if not cfg.enabled:
        return []

    scene_cfg = env_cfg.scene
    events = env_cfg.events
    added: list[str] = []

    # lights
    if cfg.active(cfg.light):
        scale_range = tuple(cfg.light.get("intensity_scale_range", [0.5, 1.5]))
        for index, prim_path in enumerate(_light_prim_paths(scene_cfg)):
            name = f"dr_light_intensity_{index}"
            setattr(
                events,
                name,
                EventTerm(
                    func=randomize_light_intensity,
                    mode="reset",
                    params={"prim_path_expr": prim_path, "intensity_scale_range": scale_range},
                ),
            )
            added.append(name)

    # fixed cameras
    if cfg.active(cfg.camera):
        position_range = float(cfg.camera.get("position_range_m", 0.05))
        fov_range = float(cfg.camera.get("fov_range_deg", 5.0))
        for sensor_name in _fixed_camera_names(scene_cfg):
            name = f"dr_camera_{sensor_name}"
            setattr(
                events,
                name,
                EventTerm(
                    func=randomize_camera_pose,
                    mode="reset",
                    params={
                        "sensor_name": sensor_name,
                        "position_range_m": position_range,
                        "fov_range_deg": fov_range,
                    },
                ),
            )
            added.append(name)

    # target objects: override whatever per-scene jitter the task set up
    if cfg.active(cfg.target_object):
        span = float(cfg.target_object.get("position_range_m", 0.10))
        yaw = math.radians(float(cfg.target_object.get("yaw_range_deg", 180.0)))
        pose_range = {"x": (-span, span), "y": (-span, span), "yaw": (-yaw, yaw)}
        for entity_name in _rigid_object_names(scene_cfg):
            existing = _term_randomizing(events, entity_name)
            if existing is not None:
                existing_name = _term_name(events, existing)
                existing.params["pose_range"] = pose_range
                added.append(f"{existing_name} (range replaced by domain randomization)")
            else:
                name = f"dr_object_{entity_name}"
                setattr(
                    events,
                    name,
                    EventTerm(
                        func=mdp.reset_root_state_uniform,
                        mode="reset",
                        params={
                            "pose_range": pose_range,
                            "velocity_range": {},
                            "asset_cfg": SceneEntityCfg(entity_name),
                        },
                    ),
                )
                added.append(name)

    # ...and their inertial properties, from the same group
    if cfg.active(cfg.target_object):
        if cfg.target_object.get('friction_enabled', False):
            added.extend(configure_object_friction(env_cfg, cfg.target_object.values,
                                                   _rigid_object_names(scene_cfg)))
        mass_mode = cfg.target_object.get('mass_mode', 'absolute')
        if mass_mode not in ('absolute', 'scale'):
            raise ValueError('mass_mode must be absolute or scale')
        if mass_mode == 'scale':
            added.extend(configure_object_mass(env_cfg, cfg.target_object.values,
                                                _rigid_object_names(scene_cfg)))
        low, high = cfg.target_object.get("mass_range_kg", [0.01, 0.25])
        com_span = float(cfg.target_object.get("com_range_m", 0.0))
        com_mode = cfg.target_object.get('com_mode', 'fixed')
        if com_mode not in ('fixed', 'geometry'):
            raise ValueError('com_mode must be fixed or geometry')
        for entity_name in _rigid_object_names(scene_cfg):
            name = f"dr_mass_{entity_name}"
            if mass_mode == 'absolute':
                setattr(
                    events,
                    name,
                    EventTerm(
                        func=mdp.randomize_rigid_body_mass,
                        mode="reset",
                        params={
                            "asset_cfg": SceneEntityCfg(entity_name),
                            "mass_distribution_params": (float(low), float(high)),
                            "operation": "abs",
                            "distribution": "uniform",
                            "recompute_inertia": True,
                        },
                    ),
                )
                added.append(name)
            if com_mode == 'geometry' or com_span > 0.0:
                name = f"dr_com_{entity_name}"
                setattr(
                    events,
                    name,
                    EventTerm(
                        func=randomize_center_of_mass,
                        mode="reset",
                        params={
                            "asset_cfg": SceneEntityCfg(entity_name),
                            "com_range": {axis: (-com_span, com_span) for axis in "xyz"},
                            'com_mode': com_mode,
                            'com_size_fraction': cfg.target_object.get('com_size_fraction', .15),
                            'com_max_offset_m': cfg.target_object.get('com_max_offset_m', .015),
                        },
                    ),
                )
                added.append(name)

    # robot starting configuration
    if cfg.active(cfg.robot) and hasattr(scene_cfg, ROBOT_ENTITY):
        joint_span = float(cfg.robot.get("joint_position_range_rad", 0.05))
        vel_span = float(cfg.robot.get("joint_velocity_range_rad_s", 0.0))
        setattr(
            events,
            "dr_robot_joints",
            EventTerm(
                func=mdp.reset_joints_by_offset,
                mode="reset",
                params={
                    "position_range": (-joint_span, joint_span),
                    "velocity_range": (-vel_span, vel_span),
                    "asset_cfg": SceneEntityCfg(ROBOT_ENTITY),
                },
            ),
        )
        added.append("dr_robot_joints")

    return added


def _term_name(events, term) -> str:
    """Name under which an event term is stored, for logging."""
    for name, candidate in vars(events).items():
        if candidate is term:
            return name
    return "<unnamed>"


def _term_randomizing(events, entity_name: str):
    """Find an existing reset term that already randomizes ``entity_name``, if there is one."""
    for term in vars(events).values():
        params = getattr(term, "params", None)
        if not params or "pose_range" not in params:
            continue
        asset_cfg = params.get("asset_cfg")
        if asset_cfg is not None and getattr(asset_cfg, "name", None) == entity_name:
            return term
    return None
