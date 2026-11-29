"""Observable particle-cloth state for the six-net target's correction retries."""
import numpy as np
import torch


class TargetCloth:
    def __init__(self, env):
        from pxr import UsdGeom, PhysxSchema
        self.env = env
        self.meshes = {}
        for prim in env.sim.stage.Traverse():
            if '/env_0/Destination/' in str(prim.GetPath()) and prim.HasAPI(PhysxSchema.PhysxParticleClothAPI):
                self.meshes[prim.GetName()] = UsdGeom.Mesh(prim)
        if len(self.meshes) != 6:
            raise RuntimeError(f'Expected six target nets, found {len(self.meshes)}')
        self.initial = self.state()

    def state(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False, True, True, False)
        result = {}
        for name, mesh in self.meshes.items():
            positions = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
            values = mesh.GetVelocitiesAttr().Get()
            velocities = np.array(values, dtype=np.float64) if values else np.zeros_like(positions)
            if positions.shape != velocities.shape or not np.isfinite(positions).all() or not np.isfinite(velocities).all():
                raise RuntimeError('Invalid target cloth state')
            result[name] = {'positions': torch.from_numpy(positions.copy()),
                            'velocities': torch.from_numpy(velocities.copy())}
        return result

    def restore(self, state):
        from pxr import Vt
        import omni.physx
        for name, mesh in self.meshes.items():
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(state[name]['positions'].float().numpy()))
            mesh.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(state[name]['velocities'].float().numpy()))
        omni.physx.get_physx_simulation_interface().flush_changes()

    def reset(self):
        self.restore(self.initial)
