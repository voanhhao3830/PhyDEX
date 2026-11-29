"""Throw a configurable rigid object into an open destination."""
import gymnasium as gym

for shape in ("Sphere", "Cuboid"):
    gym.register(
        id=f"ExtDex-Inertial-ThrowObject-{shape}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{shape}ThrowEnvCfg"},
    )
