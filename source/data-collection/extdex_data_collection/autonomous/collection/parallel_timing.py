"""Wall-clock waiting at the parallel collector's shared reset barrier."""
import time


class BatchTiming:
    """Track completion and export separately, using monotonic wall time.

    Peer wait begins after a slot's result is saved and ends when the last
    participating slot finishes. It includes work on peers, including their
    intermediate exports, but excludes this slot's own export and final batch
    export/reset overhead. Slot-seconds overlap and must not be read as elapsed
    run time. These measurements do not include stalls before slot completion.
    """

    def __init__(self, env_ids, clock=time.perf_counter):
        self.clock = clock
        self.started = clock()
        self.env_ids = tuple(env_ids)
        self.finished = {}
        self.save_started = {}
        self.saved = {}

    def finish(self, env_id):
        if env_id not in self.finished:
            self.finished[env_id] = self.clock()

    def begin_save(self, env_id):
        self.save_started[env_id] = self.clock()

    def save(self, env_id):
        self.saved[env_id] = self.clock()

    def report(self):
        if set(self.finished) != set(self.env_ids) or set(self.saved) != set(self.env_ids):
            raise RuntimeError('Batch timings require every participating slot to finish and save')
        last_finished = max(self.finished.values())
        return {
            env_id: dict(
                attempt_wall_s=self.finished[env_id] - self.started,
                completion_gap_s=last_finished - self.finished[env_id],
                result_save_s=self.saved[env_id] - self.save_started[env_id],
                peer_wait_s=max(0., last_finished - self.saved[env_id]),
                batch_wall_s=last_finished - self.started,
                batch_slots=len(self.env_ids),
            ) for env_id in self.env_ids
        }
