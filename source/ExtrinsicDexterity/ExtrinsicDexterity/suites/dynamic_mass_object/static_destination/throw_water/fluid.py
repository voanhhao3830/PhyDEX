"""Observable PBD water state; positions and velocities are kept in world axes."""
import numpy as np
import torch


def point_mass_properties(positions, particle_mass):
    """COM and inertia of equal-mass particles, about their COM."""
    center = positions.mean(0)
    delta = positions-center
    inertia = particle_mass*(torch.eye(3, dtype=positions.dtype, device=positions.device)
        * delta.square().sum() - delta.T @ delta)
    return positions.new_tensor(len(positions)*particle_mass), center, inertia


class FluidPayload:
    def __init__(self, env, prim_path, particle_mass, initial_points):
        from pxr import UsdGeom, PhysxSchema
        self.env = env
        self.points = UsdGeom.Points.Get(env.sim.stage, prim_path)
        self.api = PhysxSchema.PhysxParticleSetAPI(self.points.GetPrim())
        self.particle_mass = particle_mass
        self.initial = torch.tensor(initial_points, dtype=torch.float64)
        transform = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.points.GetPrim()))
        self.rotation = torch.tensor(transform[:3, :3].T, dtype=torch.float64)
        self.origin = torch.tensor(transform[3, :3], dtype=torch.float64)

    @property
    def mass(self):
        return len(self.initial)*self.particle_mass

    def state(self):
        import omni.physx
        import carb
        import omni.physx.bindings._physx as bindings
        for name in ('SETTING_UPDATE_TO_USD', 'SETTING_UPDATE_PARTICLES_TO_USD', 'SETTING_UPDATE_VELOCITIES_TO_USD'):
            carb.settings.get_settings().set(getattr(bindings, name), True)
        carb.settings.get_settings().set(bindings.SETTING_SUPPRESS_READBACK, False)
        # Isaac Lab's physics-only step fetches tensors but does not publish USD.
        omni.physx.get_physx_interface().update_transformations(False, True, True, False)
        # This asset deliberately disables particle-position smoothing; the
        # isosurface smooths its mesh separately, keeping these physical points.
        points = self.points.GetPointsAttr().Get()
        pos = torch.from_numpy(np.array(points, dtype=np.float64))
        vel = torch.from_numpy(np.array(self.points.GetVelocitiesAttr().Get(), dtype=np.float64))
        if pos.shape != self.initial.shape or vel.shape != pos.shape:
            raise RuntimeError('Water particle state is unavailable or its particle count changed.')
        if not torch.isfinite(pos).all() or not torch.isfinite(vel).all():
            raise RuntimeError('Water particle state is nonfinite.')
        return {'positions': pos @ self.rotation.T+self.origin,
                'velocities': vel @ self.rotation.T}

    def restore(self, state):
        from pxr import Vt
        pos = (state['positions'].double().cpu()-self.origin) @ self.rotation
        vel = state['velocities'].double().cpu() @ self.rotation
        values = Vt.Vec3fArray.FromNumpy(pos.float().numpy())
        self.points.GetPointsAttr().Set(values)
        self.points.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(vel.float().numpy()))
        import omni.physx
        omni.physx.get_physx_simulation_interface().flush_changes()

    def reset(self):
        from isaaclab.utils.math import matrix_from_quat
        shell = self.env.scene['manipulated_object']
        rotation = matrix_from_quat(shell.data.root_quat_w[0].double()).cpu()
        positions = self.initial @ rotation.T+shell.data.root_pos_w[0].double().cpu()
        self.restore({'positions': positions, 'velocities': torch.zeros_like(positions)})

    def translate(self, displacement):
        state = self.state()
        state['positions'] += displacement.double().cpu()
        self.restore(state)

    def properties(self):
        return point_mass_properties(self.state()['positions'], self.particle_mass)
