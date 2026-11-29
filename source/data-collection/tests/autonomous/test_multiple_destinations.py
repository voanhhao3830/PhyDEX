from collections import Counter
import json

import numpy as np
import pytest

from apptainer.parallel_rigid import CATEGORIES, KITCHENS, GLOBAL_DESTINATION_QUOTAS, destination_quotas, job_cell, next_job
from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.objects.multiple_destinations import sample_destinations
from extdex_data_collection.autonomous.objects.scene_layout import clearance, supported


@pytest.mark.parametrize('count', [2, 3])
def test_containers_are_supported_separated_and_all_in_front_with_variable_identities(count):
    catalog = {f'target_object/type{i}/base0': dict(name=f'type{i}', kind='container',
        physics='rigid', bounds=[[-.12, -.10, 0.], [.12, .10, .12]]) for i in range(5)}
    names_by_lane = [set() for _ in range(count)]
    protected = [np.array([[.25, -.15], [.65, .15]])]
    for seed in range(24):
        args = (catalog, list(catalog), count, [1., 0., .9], [2.5, 2., .04],
                [1, 0, 0, 0], .92, [0., 0., .92], protected, seed)
        layout = sample_destinations(*args)
        assert layout == sample_destinations(*args)
        assert len(layout) == count
        assert len({p['name'] for p in layout}) == count
        assert all(layout[i]['position'][1]-layout[i+1]['position'][1] >= .15 for i in range(count-1))
        occupied = list(protected)
        for rank, item in enumerate(layout):
            assert .85 <= item['position'][0] <= 1.6
            assert supported(item['bounds'], item['position'], 0., args[3], args[4], args[5])
            assert all(clearance(item['footprint'], other) >= .1 for other in occupied)
            occupied.append(item['footprint'])
            names_by_lane[rank].add(item['name'])
    assert all(len(names) == 5 for names in names_by_lane)


@pytest.mark.parametrize('count', [2, 3])
def test_original_destination_neighborhood_bounds_and_variable_ranks(count):
    catalog = {f'target_object/type{i}/base0': dict(name=f'type{i}', kind='container', physics='rigid',
                           bounds=[[-.09, -.07, 0.], [.09, .07, .12]]) for i in range(5)}
    robot = np.array([2., -3., .92])
    anchor = np.array([3.29, -2.88])
    protected = [np.array([[2.3, -3.1], [2.65, -2.9]])]
    observed = [set() for _ in range(count)]
    for seed in range(16):
        args = (catalog, list(catalog), count, [3.,-2.7,.9], [2.5,1.8,.04],
                [1,0,0,0], .92, robot, protected, seed)
        options = dict(original_anchor=anchor, anchor_radius=.35, forward_span=.15)
        items = sample_destinations(*args, **options)
        assert items == sample_destinations(*args, **options)
        occupied = list(protected)
        for i, item in enumerate(items):
            offset = np.asarray(item['position'][:2])-anchor
            assert np.linalg.norm(offset) <= .35
            assert abs(offset[0]) <= .15
            assert supported(item['bounds'],item['position'],0,args[3],args[4],args[5])
            assert all(clearance(item['footprint'], other) >= .1 for other in occupied)
            occupied.append(item['footprint'])
            observed[i].add(item['name'])
        assert all(items[i]['position'][1]-items[i+1]['position'][1] >= .15 for i in range(count-1))
    assert all(len(names) >= 4 for names in observed)


@pytest.mark.parametrize('seed', [1514, 1515, 1617])
def test_three_real_containers_fit_compact_narrow_counter(seed):
    from extdex_data_collection.autonomous.objects.targets import target_catalog
    catalog=target_catalog()
    pool=[key for key in catalog if key.startswith(('target_object/037_box/',
        'target_object/042_wooden_box/', 'target_object/062_plasticbox/',
        'target_object/basket/', 'target_object/tray/'))]
    anchor=np.array([3.2049295,-3.1714643])
    items=sample_destinations(catalog,pool,3,[2.75,-3.175,.91],[1.9,.65,.02],
        [1,0,0,0],.92,[1.9135381,-3.2930801,.92],[],seed,original_anchor=anchor)
    assert len(items)==3 and len({p['name'] for p in items})==3
    for index,item in enumerate(items):
        assert np.linalg.norm(np.asarray(item['position'][:2])-anchor)<=.35
        assert supported(item['bounds'],item['position'],0,[2.75,-3.175,.91],[1.9,.65,.02],[1,0,0,0])
        assert all(clearance(item['footprint'],other['footprint'])>=.1 for other in items[:index])


@pytest.mark.parametrize('rank', [0, 1, 2])
def test_large_book_gets_fitting_goal_at_every_rank_on_narrow_counter(rank):
    from extdex_data_collection.autonomous.objects.targets import target_catalog
    from test_catalog_targets import load
    catalog = target_catalog()
    pool = [key for key, value in catalog.items() if value['kind'] == 'container']
    fit = load('target_fit').container_fit_options
    size = (.3039, .2053, .0348)
    eligible = [key for key in pool if fit(size, catalog[key], margin=.005)]
    assert eligible == ['target_object/062_plasticbox/base8']
    items = sample_destinations(catalog, pool, 3, [2.75, -3.175, .91], [1.9, .65, .02],
        [1, 0, 0, 0], .92, [1.9135381, -3.2930801, .92], [], 1514,
        original_anchor=[3.2049295, -3.1714643], eligible_goals=eligible, goal_index=rank)
    assert items[rank]['asset_id'] in eligible
    assert all(p['lateral_rank'] == i for i, p in enumerate(items))


def test_payload_filter_never_falls_back_to_an_undersized_goal():
    from extdex_data_collection.autonomous.objects.targets import target_catalog
    catalog = target_catalog()
    pool = [key for key, value in catalog.items() if value['kind'] == 'container']
    with pytest.raises(ValueError, match='No destination has a certified payload fit'):
        sample_destinations(catalog, pool, 3, [1., 0., .9], [2.5, 2., .04],
            [1, 0, 0, 0], .92, [0., 0., .92], [], 1, eligible_goals=[], goal_index=1)


@pytest.mark.parametrize('rank', [0, 1, 2])
def test_full_depth_book_goal_fits_compact_counter_including_middle(rank):
    from extdex_data_collection.autonomous.objects.targets import target_catalog
    from test_catalog_targets import load
    catalog = target_catalog()
    pool = [key for key, value in catalog.items() if value['kind'] == 'container']
    fit = load('target_fit').container_fit_options
    size = (.161533505, .214960754, .053236205)
    eligible = [key for key in pool if fit(size, catalog[key], margin=.005, mode='flat_full_depth_v2')]
    center, surface, quat = [2.75, -3.175, .91], [1.9, .65, .02], [1, 0, 0, 0]
    anchor = np.array([3.2049295, -3.1714643])
    items = sample_destinations(catalog, pool, 3, center, surface, quat, .92,
        [1.9135381, -3.2930801, .92], [], 1514, original_anchor=anchor,
        eligible_goals=eligible, goal_index=rank, goal_first=True)
    assert items[rank]['asset_id'] in eligible
    for index, item in enumerate(items):
        assert supported(item['bounds'], item['position'], 0, center, surface, quat)
        assert np.linalg.norm(np.asarray(item['position'][:2])-anchor) <= .35
        assert all(clearance(item['footprint'], other['footprint']) >= .10 for other in items[:index])
        assert all(item['position'][1] < other['position'][1] for other in items[:index])


def test_cereal_rejects_small_open_box_but_accepts_larger_container():
    from extdex_data_collection.autonomous.objects.targets import target_catalog
    from test_catalog_targets import load
    catalog = target_catalog()
    fit = load('target_fit').container_fit_options
    size = (.031848, .116179, .16)
    assert not fit(size, catalog['target_object/037_box/base0'], margin=.005)
    assert fit(size, catalog['target_object/042_wooden_box/base0'], margin=.005)


def test_success_quotas_balance_destination_roles_despite_failed_conditions():
    plan = dict(seed=713, multiple_destinations=True,
                source_variant_pools={c: [c+'/0'] for c in CATEGORIES})
    counts, reserved, styles = Counter(), Counter(), Counter()
    batch = 0
    while sum(counts.values()) < 5000:
        active = []
        for gpu in range(4):
            job = next_job(plan, counts, reserved, styles, batch, gpu, 32)
            if job is None:
                break
            key = job_cell(job)
            reserved[key] += job['conditions']
            styles[job['kitchen']] += 1
            quota = destination_quotas(job['kitchen'], job['category'])[(job['destination_count'], job['destination_goal_index'])]
            assert counts[key]+reserved[key] <= quota
            active.append(job)
            batch += 1
        for job in active:
            n = job['conditions'] if job['batch_id'] % 3 else job['conditions']//2
            reserved[job_cell(job)] -= job['conditions']
            counts[job_cell(job)] += n
    totals = Counter()
    for k in KITCHENS:
        for c in CATEGORIES:
            for (n, i), quota in destination_quotas(k, c).items():
                assert counts[f'{k}/{c}/{n}/{i}'] == quota
                totals[n] += quota
    assert totals == {2: 2500, 3: 2500}
    assert next_job(plan, counts, reserved, styles, batch, 0, 32) is None


def test_global_role_quotas_allow_128_active_slots_without_overshoot_after_resume():
    plan = dict(seed=713, multiple_destinations=True, destination_quota_scope='global',
                source_variant_pools={c: [c+'/0'] for c in CATEGORIES})
    # Previously exported 32-environment batches remain counted on resume.
    counts = Counter({'7/book/3/2': 3, '10/can/3/1': 2})
    reserved, styles = Counter(), Counter()
    batch, full_batches = 5, 0
    while sum(counts.values()) < 5000:
        active = []
        for gpu in range(4):
            job = next_job(plan, counts, reserved, styles, batch, gpu, 128)
            if job is None:
                break
            reserved[job_cell(job)] += job['conditions']
            styles[job['kitchen']] += 1
            full_batches += job['conditions'] == 128
            active.append(job)
            batch += 1
        assert active
        cells, roles = Counter(), Counter()
        for key in counts.keys() | reserved.keys():
            k, c, n, i = key.split('/')
            cells[k, c] += counts[key] + reserved[key]
            roles[int(n), int(i)] += counts[key] + reserved[key]
        assert all(n <= 200 for n in cells.values())
        assert all(n <= GLOBAL_DESTINATION_QUOTAS[role] for role, n in roles.items())
        for job in active:
            n = job['conditions'] if job['batch_id'] % 3 else job['conditions']//2
            reserved[job_cell(job)] -= job['conditions']
            counts[job_cell(job)] += n
    assert full_batches >= 4
    assert all(n == 200 for n in cells.values()) and len(cells) == 25
    assert roles == GLOBAL_DESTINATION_QUOTAS
    assert next_job(plan, counts, reserved, styles, batch, 0, 128) is None


@pytest.mark.parametrize('values', [dict(destination_count=0), dict(destination_count=4),
    dict(destination_count=2), dict(destination_goal_index=1),
    dict(destination_count=2, destination_pool=('target_object/box/base0',),
         container_success_mode='center_overlap', instruction_name_style='plain', destination_goal_index=2)])
def test_invalid_destination_settings_rejected(values):
    with pytest.raises(ValueError):
        CollectionConfig(**values)


def test_dataset_scene_profile_preserves_each_jobs_destination_count_and_rank(tmp_path, monkeypatch):
    from apptainer.parallel_rigid import prepare
    from apptainer.parallel_irregular import config_for
    from apptainer import production
    from extdex_data_collection.autonomous.objects.scene_profile import apply_scene_profile
    monkeypatch.setattr(production, 'capture_sources', lambda path: None)
    root = tmp_path/'dataset'
    plan = prepare(root, [0], 2, multiple_destinations=True, native=True)
    for count, index in [(2, 1), (3, 2)]:
        job = dict(kitchen=8, style=8, category='can', asset='rigid_object/can/base0',
            seed=712, conditions=2, directory=f'case_{count}', gpu=0)
        values = config_for(plan, root, job)
        values.update(destination_count=count, destination_goal_index=index,
            destination_pool=plan['target_pool'], target_pool=(), target_position_range_m=0.)
        folder = root/job['directory']
        folder.mkdir()
        (folder/'config.json').write_text(json.dumps(values))
        apply_scene_profile(root, folder)
        resolved = CollectionConfig.load(folder/'config.json')
        assert resolved.destination_count == count
        assert resolved.destination_goal_index == index
        assert resolved.target_position_range_m == 0.
