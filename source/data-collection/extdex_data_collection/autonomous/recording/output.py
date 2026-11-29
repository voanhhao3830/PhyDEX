"""Exclusive output creation and readable per-episode metadata."""
import json
from pathlib import Path


def initialize_output(path, episode_task=None):
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=False)
    if episode_task:
        (directory/'episode_metadata.json').write_text(json.dumps(episode_task, indent=2))
        if 'target_selection' in episode_task:
            (directory/'target_selection.json').write_text(json.dumps(episode_task['target_selection'], indent=2))
    return directory
