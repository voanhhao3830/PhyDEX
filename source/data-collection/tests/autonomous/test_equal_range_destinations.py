from collections import Counter

import numpy as np
import pytest

from apptainer.parallel_rigid import CATEGORIES, KITCHENS, next_job, job_cell
from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.objects.multiple_destinations import sample_equal_range_pair
from extdex_data_collection.autonomous.objects.scene_layout import clearance, supported
from extdex_data_collection.autonomous.objects.targets import target_catalog


@pytest.mark.parametrize('goal_index', [0, 1])
@pytest.mark.parametrize('eligible', [
    ['target_object/basket/basket036', 'target_object/tray/tray_0'],
    ['target_object/042_wooden_box/base0', 'target_object/062_plasticbox/base8'],
])
def test_pair_preserves_original_range_and_support_with_either_goal_side(goal_index, eligible):
    catalog = target_catalog()
    pool = [key for key, value in catalog.items() if value['kind']=='container']
    robot, anchor = np.array([1.9135381, -3.2930801, .92]), np.array([3.2049295, -3.1714643])
    center, size, quat = [2.75, -3.175, .91], [1.9, .65, .02], [1, 0, 0, 0]
    for seed in (1514, 1515, 1617):
        args = (catalog, pool, center, size, quat, .92, robot, [], seed)
        kwargs = dict(original_anchor=anchor, eligible_goals=eligible, goal_index=goal_index)
        pair = sample_equal_range_pair(*args, **kwargs)
        assert pair == sample_equal_range_pair(*args, **kwargs)
        assert len(pair)==2 and pair[goal_index]['asset_id'] in eligible
        positions = np.array([p['position'] for p in pair])
        assert np.allclose(np.linalg.norm(positions[:, :2]-robot[:2], axis=1), np.linalg.norm(anchor-robot[:2]), atol=1e-10)
        assert positions[0, 1] > anchor[1] > positions[1, 1]
        assert positions[:, 1].mean() == pytest.approx(anchor[1])
        assert np.max(np.abs(positions[:, 1]-anchor[1])) <= .20
        assert clearance(pair[0]['footprint'], pair[1]['footprint']) >= .10
        for item in pair:
            assert supported(item['bounds'], item['position'], 0., center, size, quat)


def test_pair_rejects_unfittable_pool_and_wrong_count():
    with pytest.raises(ValueError, match='exactly two'):
        CollectionConfig(destination_count=3, destination_pool=('target_object/box/base0',),
            destination_layout='equal_range_pair_v1', container_success_mode='center_overlap',
            instruction_name_style='plain')
    catalog = target_catalog()
    with pytest.raises(ValueError, match='No destination has a certified payload fit'):
        sample_equal_range_pair(catalog, list(catalog), [2.75, -3.175, .91], [1.9, .65, .02],
            [1, 0, 0, 0], .92, [1.9135381, -3.2930801, .92], [], 1,
            original_anchor=[3.2049295, -3.1714643], eligible_goals=[], goal_index=0)


def test_resume_dispatches_only_two_targets_and_preserves_legacy_successes():
    counts = Counter({'7/book/3/2': 3, '8/apple/2/1': 10,
                      '8/coffee box/3/0': 61, '9/cereal/3/1': 3})
    quotas = {(2, 0): 2467, (2, 1): 2466, (3, 0): 61, (3, 1): 3, (3, 2): 3}
    plan = dict(seed=713, multiple_destinations=True, destination_quota_scope='global',
        destination_quotas=[dict(count=n, goal_index=i, successes=q) for (n, i), q in quotas.items()],
        source_variant_pools={c: [c+'/0'] for c in CATEGORIES})
    reserved, styles = Counter(), Counter()
    batch = 73
    while sum(counts.values()) < 5000:
        active = []
        for gpu in range(4):
            job = next_job(plan, counts, reserved, styles, batch, gpu, 128)
            if job is None:
                break
            assert job['destination_count']==2
            reserved[job_cell(job)] += job['conditions']
            styles[job['kitchen']] += 1
            active.append(job)
            batch += 1
        assert active
        for job in active:
            reserved[job_cell(job)] -= job['conditions']
            counts[job_cell(job)] += job['conditions']
    assert sum(counts.values())==5000
    totals = Counter()
    for key, value in counts.items():
        k, category, n, i = key.split('/')
        totals[int(n), int(i)] += value
    assert totals==quotas
    for kitchen in KITCHENS:
        for category in CATEGORIES:
            assert sum(v for k,v in counts.items() if k.startswith(f'{kitchen}/{category}/'))==200
