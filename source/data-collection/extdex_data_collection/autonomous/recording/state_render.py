"""Select recorded pre-action poses for offline RGB export, without resimulation."""
import numpy as np


def sample_tree(tree, index):
    return {key: sample_tree(value, index) if isinstance(value, dict) else value[index]
            for key, value in tree.items()}


def pre_action_state(data, index):
    if index < 0 or index >= len(data['actions']):
        raise IndexError(index)
    autonomous = data.get('autonomous', {})
    if ('throw_checkpoint' in autonomous and
            index == int(np.asarray(autonomous['checkpoint_step']).reshape(-1)[0])):
        return sample_tree(autonomous['throw_checkpoint']['scene'], 0)
    if index == 0:
        return sample_tree(data['initial_state'], 0)
    return sample_tree(data['states'], index-1)
