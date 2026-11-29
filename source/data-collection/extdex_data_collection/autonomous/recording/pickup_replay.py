"""Replay the successful pre-throw action sequence from the initial scene."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PickupPrefix:
    actions: torch.Tensor
    phases: torch.Tensor
    source_attempt: int

    @classmethod
    def capture(cls, episode, source_attempt):
        """Copy commands only; every replay records fresh states and camera frames."""
        def stack(value):
            return (torch.stack(value) if isinstance(value, list) else value).detach().cpu().clone()
        actions = stack(episode.data["actions"])
        phases = stack(episode.data["autonomous"]["phase"]).reshape(-1)
        if (actions.ndim != 2 or actions.shape[0] != len(phases) or not len(phases)
                or not torch.isfinite(actions).all() or int(phases[0]) != 0
                or not set(phases.tolist()) <= {0, 1, 2, 3, 4, 8}):
            raise ValueError("Pickup prefix must run from timestep zero and end before throwing")
        return cls(actions, phases, int(source_attempt))

    def commands(self, device):
        actions = self.actions.to(device=device).clone()
        for action, phase in zip(actions, self.phases.tolist()):
            yield action, int(phase)

    def record(self, recorder, *, replayed):
        recorder.episode.add("autonomous/pickup_replayed", torch.tensor(replayed))
        recorder.episode.add("autonomous/pickup_source_attempt", torch.tensor(self.source_attempt))
        recorder.episode.add("autonomous/pickup_prefix_steps", torch.tensor(len(self.phases)))
