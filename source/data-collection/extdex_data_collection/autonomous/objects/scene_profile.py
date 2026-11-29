"""Apply a dataset-scoped scene policy before a persistent worker loads its next job."""
import json
from pathlib import Path

ALLOWED = {'distractor_layout', 'source_random_anchor', 'target_random_anchor', 'target_yaw_range_deg', 'target_position_range_m',
           'destination_layout', 'destination_anchor_radius_m', 'destination_forward_span_m',
           'destination_require_payload_fit', 'destination_payload_margin_m',
           'destination_payload_fit_mode',
           'destination_pair_lateral_limit_m',
           'pickup_forward_range_m', 'pickup_lateral_range_m', 'pickup_maximum_xy_radius_m',
           'source_pickup_forward_range_m', 'source_pickup_maximum_xy_radius_m',
           'grasp_aware_spawn', 'grasp_spawn_max_poses', 'grasp_spawn_max_candidates', 'grasp_spawn_settle_s',
           'instruction_name_style', 'distractor_count_range', 'distractor_min_gap_m', 'distractor_manifest',
           'robot_state_randomization', 'robot_joint_position_range_rad',
           'camera_randomization', 'camera_position_range_m', 'camera_fov_range_deg',
           'lighting_randomization', 'light_intensity_scale_range'}


def apply_scene_profile(root, folder):
    profile = Path(root)/'scene_overrides.json'
    if not profile.exists():
        return
    from ..config import CollectionConfig
    policy = json.loads(profile.read_text())
    overrides = policy['overrides']
    if set(overrides)-ALLOWED:
        raise ValueError(f'Unsupported scene overrides: {sorted(set(overrides)-ALLOWED)}')
    path = Path(folder)/'config.json'
    previous = json.loads(path.read_text())
    merged = {**previous, **overrides}
    # Validate before changing the authoritative saved configuration.
    temporary = path.with_name('config_scene_candidate.json')
    temporary.write_text(json.dumps(merged, indent=2)+'\n')
    try:
        CollectionConfig.load(temporary)
        backup = path.with_name('config_before_scene_overrides.json')
        if not backup.exists():
            backup.write_text(json.dumps(previous, indent=2)+'\n')
        temporary.replace(path)
        (Path(folder)/'scene_overrides.json').write_text(json.dumps(policy, indent=2)+'\n')
    finally:
        temporary.unlink(missing_ok=True)
