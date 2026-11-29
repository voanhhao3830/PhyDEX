"""Reuse compound payload physics with the batched moving destination."""
from isaaclab.managers import EventTermCfg
from .....utils.registration import register_scene_variants
from ....dynamic_mass_object.static_destination.throw_compound.task import CompoundThrowContext
from ....dynamic_mass_object.static_destination.throw_compound.throw_compound_env_cfg import throw_compound_env_cfg
from ...static_destination.throw_object_robocasa.scenes import throw_object_robocasa_task_variants
from .env import MovingTargetContext, reset_target


class MovingCompoundContext(MovingTargetContext, CompoundThrowContext):
    # MRO retains compound state/contact scoring and moving-target prediction.
    def destination_volume(self):
        center, size = super().destination_volume()
        shift = self.destination_shift()
        return center - shift[0] + shift, size


def moving_compound_cfg(variant, name):
    cfg = throw_compound_env_cfg(variant, name)
    cfg.target_motion = dict(amplitude=(0., .10, 0.), period=3., phase=0., drive='velocity')
    cfg.rewards.task_context.func = MovingCompoundContext
    cfg.events.reset_target = EventTermCfg(func=reset_target, mode='reset')
    arm = cfg.scene.robot.actuators['arm']
    arm.stiffness = {k: v*(4 if k.startswith('wrist_') else 1) for k, v in arm.stiffness.items()}
    arm.damping = {k: v*(2 if k.startswith('wrist_') else 1) for k, v in arm.damping.items()}
    return cfg


def lighter_cfg(variant):
    return moving_compound_cfg(variant, 'lighter')


def scissors_cfg(variant):
    return moving_compound_cfg(variant, 'scissors')


def tennis_cfg(variant):
    return moving_compound_cfg(variant, 'tennis')


TASK_IDS = []
for name, factory in (('Lighter', lighter_cfg), ('Scissors', scissors_cfg), ('TennisCan', tennis_cfg)):
    TASK_IDS += register_scene_variants(suite='Inertial', task=f'ThrowMovingTarget{name}Robocasa',
        cfg_factory=factory, variants=throw_object_robocasa_task_variants(), randomize=False,
        entry_point='ExtrinsicDexterity.suites.uniform_object.dynamic_destination.throw_moving_target.env:MovingTargetEnv')
