"""Time-stamped, differentiable prediction of a translating target opening."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class TargetMotion:
    amplitude: torch.Tensor
    angular_frequency: torch.Tensor
    phase: torch.Tensor

    @classmethod
    def snapshot(cls, context, reference, env_id=0):
        predict = getattr(context, "target_prediction", None)
        if predict is None:
            return None
        return cls.from_prediction(predict(env_id), reference)

    @classmethod
    def from_prediction(cls, data, reference):
        amplitude = reference.new_tensor(data["amplitude"])
        frequency, phase = float(data["angular_frequency"]), float(data["phase"])
        if (amplitude.shape != (3,) or not torch.isfinite(amplitude).all()
                or amplitude[2] != 0 or not math.isfinite(frequency)
                or frequency <= 0 or not math.isfinite(phase)):
            raise ValueError("Target prediction requires finite horizontal harmonic motion")
        return cls(amplitude, reference.new_tensor(frequency), reference.new_tensor(phase))

    def to(self, reference):
        return TargetMotion(*(value.to(reference) for value in
                              (self.amplitude, self.angular_frequency, self.phase)))

    def displacement(self, elapsed):
        return self.amplitude * (torch.sin(self.phase + self.angular_frequency * elapsed)
                                 - torch.sin(self.phase))[..., None]

    def velocity(self, elapsed):
        return self.amplitude * self.angular_frequency * torch.cos(
            self.phase + self.angular_frequency * elapsed)[..., None]

    def record(self):
        return {name: getattr(self, name).detach().cpu() for name in
                ("amplitude", "angular_frequency", "phase")}


def interception_state(opening, throw_duration, flight_time, motion=None):
    """Opening and velocity at arrival, relative to the start of arm motion."""
    if motion is None:
        return opening, torch.zeros_like(opening)
    arrival = throw_duration + flight_time
    return opening + motion.displacement(arrival), motion.velocity(arrival)
