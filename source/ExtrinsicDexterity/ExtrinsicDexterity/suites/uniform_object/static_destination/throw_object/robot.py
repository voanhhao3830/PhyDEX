# Adapted from IsaacLab-Extrinsic-Dexterity. See REFERENCE_LICENSE.txt and the repository README for provenance.
"""Close the calibrated gripper loops without redundant mimic constraints."""
from pxr import PhysxSchema, Usd, UsdPhysics
import isaaclab.sim as sim_utils

@sim_utils.clone
def spawn_uwlab_robotiq(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the gripper with its passive joints driven by the existing four-bar loops."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    for side in ("left", "right"):
        loop = UsdPhysics.RevoluteJoint(prim.GetChild(f"{side}_inner_finger_joint"))
        if not loop or not loop.GetJointEnabledAttr().Get() or not loop.GetExcludeFromArticulationAttr().Get():
            raise ValueError(f"Expected an enabled external {side} gripper loop joint under {prim.GetPath()}")
        for name in (f"{side}_inner_knuckle_joint", f"{side}_inner_finger_knuckle_joint"):
            joint = prim.GetChild(name)
            if not joint or not joint.HasAPI(PhysxSchema.PhysxMimicJointAPI, "rotZ"):
                raise ValueError(f"Expected the referenced Robotiq rotZ mimic schema on {prim.GetPath()}/{name}")
            # The calibrated four-bar loop determines these passive angles, including the mirrored right side.
            joint.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotZ")
    return prim


