import numpy as np
import pytest
import json
from extdex_data_collection.autonomous.recording.state_render import pre_action_state


def test_render_uses_pre_action_pose_and_exact_checkpoint_boundary():
    data = {'actions': np.zeros((4, 7)),
            'initial_state': {'robot': {'q': np.array([[10.]])}},
            'states': {'robot': {'q': np.array([[11.], [12.], [13.], [14.]])}},
            'autonomous': {'checkpoint_step': np.array([2]),
                          'throw_checkpoint': {'scene': {'robot': {'q': np.array([[99.]])}}}}}
    assert [pre_action_state(data, i)['robot']['q'].item() for i in range(4)] == [10, 11, 99, 13]
    for index in (-1, 4):
        with pytest.raises(IndexError):
            pre_action_state(data, index)


def test_backfill_counts_only_published_matching_exports(tmp_path):
    from apptainer.render_dynamic import pending
    slot = tmp_path/'slot_0001'
    slot.mkdir()
    collection = slot/'run_000000/collection'
    source = dict(hdf5=str(collection/'dataset.hdf5'), episode='demo_3')
    (slot/'success.json').write_text(json.dumps(source))
    # A partial render does not count as a completed LeRobot episode.
    partial = collection/'.render_aborted/lerobot/meta'
    partial.mkdir(parents=True)
    (partial/'state_render_complete.json').write_text(json.dumps(source))
    jobs, done = pending(tmp_path)
    assert len(jobs) == 1 and done == 0
    meta = collection/'lerobot/meta'
    meta.mkdir(parents=True)
    (meta/'state_render_complete.json').write_text(json.dumps(source))
    assert pending(tmp_path) == ([], 1)
    (meta/'state_render_complete.json').write_text(json.dumps(dict(source, episode='demo_2')))
    with pytest.raises(RuntimeError, match='source changed'):
        pending(tmp_path)


@pytest.mark.parametrize('shared', [False, True])
def test_render_companion_respects_gpu_and_cpu_allocation(tmp_path, monkeypatch, shared):
    from apptainer import render_companion, worker
    from types import SimpleNamespace
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setattr(worker, 'validate_allocation', lambda gpus: None)
    monkeypatch.setattr(worker, 'gpu_uuid', lambda gpu: f'GPU-{gpu}')
    monkeypatch.setattr(render_companion.os, 'sched_getaffinity', lambda _: set(range(16)))
    monkeypatch.setattr(render_companion.signal, 'signal', lambda *_: None)
    commands = []
    def launch(command, **_):
        commands.append(command)
        return SimpleNamespace(poll=lambda: 0, wait=lambda **_: 0)
    monkeypatch.setattr(render_companion.subprocess, 'Popen', launch)
    assert render_companion.run(['python', 'collector.py'], [3, 2], tmp_path, tmp_path,
                                shared=shared) == 0
    collector, renderer = commands
    assert collector[2] == ','.join(map(str, range(16) if shared else range(8, 16)))
    assert renderer[renderer.index('-c')+1] == '0,1,2,3,4,5,6,7'
    assert 'CUDA_VISIBLE_DEVICES=GPU-3' in renderer
    assert 'SLURM_JOB_ID=123' in renderer[renderer.index('bash'):]
