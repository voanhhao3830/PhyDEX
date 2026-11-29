"""Seeded target scheduling and human-readable task instructions (no simulator)."""
import json
from pathlib import Path
import numpy as np


def target_catalog():
    path = Path(__file__).resolve().parents[4] / 'ExtrinsicDexterity/ExtrinsicDexterity/assets/target_catalog.json'
    return json.loads(path.read_text())


def select_target(pool, seed, condition_id, *, sampling='asset'):
    """Balanced shuffled cycles: every target appears once before any repeat.

    Selection depends only on seed and condition ID, never worker assignment or
    attempt count. Call once before constructing a condition's environment.
    """
    pool = sorted(pool)
    if not pool or len(set(pool)) != len(pool):
        raise ValueError('Target pool must be nonempty and contain unique IDs')
    if seed < 0 or condition_id < 0:
        raise ValueError('Seed and condition ID must be nonnegative')
    if sampling == 'category':
        groups = {}
        for asset in pool:
            groups.setdefault(asset.rsplit('/', 1)[0], []).append(asset)
        rng = np.random.default_rng(np.random.SeedSequence([seed, condition_id]))
        category = sorted(groups)[int(rng.integers(len(groups)))]
        variants = groups[category]
        return variants[int(rng.integers(len(variants)))]
    if sampling != 'asset':
        raise ValueError('Unknown target sampling policy')
    cycle, index = divmod(condition_id, len(pool))
    rng = np.random.default_rng(np.random.SeedSequence([seed, cycle]))
    return pool[int(rng.permutation(len(pool))[index])]


def readable_source(asset_id):
    if asset_id.startswith(('primitive/', 'asset/')):
        return asset_id.split('/')[-1].replace('_', ' ')
    parts = asset_id.split('/')
    return parts[-2].replace('_', ' ') if len(parts) >= 2 else asset_id.replace('_', ' ')


def source_identity(usd_path, shape):
    """Derive identity from the actual spawned asset, never a default bottle."""
    path = str(usd_path or '')
    for collection in ('objects_new', 'objects'):
        marker = f'/{collection}/'
        if marker in path:
            relative = path.split(marker, 1)[1].removesuffix('/object.usd')
            if relative.endswith(('.usd', '.usda', '.usdc')):
                relative = str(Path(relative).with_suffix(''))
            return relative if collection == 'objects_new' else f'{collection}/{relative}'
    return f'asset/{Path(path).stem}' if path else f'primitive/{shape}'


def task_instruction(source_name, target, variant=0):
    if target['kind'] == 'hole':
        return f"Pick up the {source_name} and throw it through the top hole marked {target['score']} on the {target['name']}."
    templates = (
        'Pick up the {source} and throw it into the {target}.',
        'Grasp the {source}, then toss it into the {target}.',
        'Lift the {source} and throw it into the {target}.',
        'Pick up the {source} and toss it so that it lands inside the {target}.',
    )
    return templates[variant].format(source=source_name, target=target['name'])


def plain_target_name(target_id, catalog_name):
    category = target_id.split('/')[-2]
    names = {'037_box': 'small open box', '042_wooden_box': 'wooden box',
             '062_plasticbox': 'plastic box', 'basket': 'basket', 'tray': 'tray'}
    return names.get(category, catalog_name)


def episode_task(source_id, source_name, target_id, target, variant=0, *, name_style='catalog'):
    if name_style == 'plain':
        target = dict(target, name=plain_target_name(target_id, target['name']))
    elif name_style != 'catalog':
        raise ValueError('Unknown instruction name style')
    return {'source_object_id': source_id, 'source_object_name': source_name,
            'target_object_id': target_id, 'target_object_name': target['name'],
            'target_hole_id': target.get('hole_id'), 'required_score': target.get('score'),
            'task_prompt': task_instruction(source_name, target, variant), 'scoring_version': 'target_geometry_v2'}
