"""PBD fluids need PhysX readback; keep planning on CUDA and state tensors on CPU."""
import torch
from isaaclab.envs import ManagerBasedRLEnv


class WaterThrowEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        requested = str(cfg.sim.device)
        if not requested.startswith('cuda') or cfg.scene.num_envs != 1:
            raise ValueError('The water task requires one CUDA environment.')
        cfg.planning_device = requested
        cfg.scene.manipulated_object.spawn.fluid_device = requested
        # GPU PhysX dynamics are enabled by the spawner before the first reset.
        # CPU tensor buffers allow particle readback, which Direct GPU API disables.
        cfg.sim.device = 'cpu'
        torch.cuda.set_device(requested)
        super().__init__(cfg, **kwargs)
