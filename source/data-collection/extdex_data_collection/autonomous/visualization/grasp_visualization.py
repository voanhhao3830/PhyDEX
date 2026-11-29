"""Record detection-time geometry and export an offline interactive grasp viewer."""
import argparse
import json
from pathlib import Path

import numpy as np

from extdex_data_collection.autonomous.grasping.perception import depth_cloud, object_mask, transform_points


def candidate_poses_in_env(grasps, source_rotation, source_position, root_rotation, root_position):
    """Common grasp tip frames (+X approach, +Y closing), in environment coordinates."""
    poses = np.repeat(np.eye(4)[None], len(grasps), axis=0)
    rotation = root_rotation @ source_rotation
    translation = root_rotation @ source_position + root_position
    for pose, grasp in zip(poses, grasps):
        pose[:3, :3] = rotation @ grasp.rotation
        pose[:3, 3] = rotation @ (grasp.position + grasp.depth * grasp.rotation[:, 0]) + translation
    return poses


def capture_grasp_scene(env, context, robot, detection, env_id=0):
    """Snapshot the exact RGB-D observation used for inference, before any motion."""
    import torch
    from isaaclab.utils.math import matrix_from_quat

    def array(value):
        return value.detach().cpu().numpy()

    grasps, source_rotation, source_position = detection
    camera = env.scene[context.camera_name].data
    depth = array(camera.output['distance_to_image_plane'][env_id]).squeeze(-1)
    valid = np.isfinite(depth) & (depth > 0) & (depth < 6)
    points = depth_cloud(depth, array(camera.intrinsic_matrices[env_id]))
    points = transform_points(points, array(matrix_from_quat(camera.quat_w_ros[env_id])),
                              array(camera.pos_w[env_id]))
    colors = array(camera.output['rgb'][env_id])[..., :3][valid]
    origin = array(env.scene.env_origins[env_id])
    obj = context.object.data
    object_position = array(obj.root_pos_w[env_id])
    target = object_mask(points, object_position, array(matrix_from_quat(obj.root_quat_w[env_id])),
                         context.spec.size, context.spec.shape)
    # Keep enough of the counter for context while preserving all target pixels.
    nearby = np.flatnonzero((np.linalg.norm(points-object_position, axis=1) < 1.1) & ~target)
    nearby = nearby[::max(1, int(np.ceil(len(nearby)/10000)))]
    target_ids = np.flatnonzero(target)
    target_ids = target_ids[::max(1, int(np.ceil(len(target_ids)/4096)))]
    poses = candidate_poses_in_env(
        grasps, source_rotation, source_position,
        array(matrix_from_quat(robot.data.root_quat_w[env_id])),
        array(robot.data.root_pos_w[env_id])-origin)
    values = dict(points=points[nearby]-origin, colors=colors[nearby],
                  target_points=points[target_ids]-origin, candidate_poses=poses,
                  widths=np.asarray([g.width for g in grasps]), scores=np.asarray([g.score for g in grasps]),
                  object_position=object_position-origin)
    return {name: torch.from_numpy(np.array(value, copy=True)) for name, value in values.items()}


def record_selected_grasp(recorder, robot, position, rotation, candidate_index):
    """Record the candidate chosen for execution and its commanded wrist frame."""
    import torch
    from isaaclab.utils.math import matrix_from_quat
    index = recorder.env_id
    root_rotation = matrix_from_quat(robot.data.root_quat_w[index]).detach().cpu().numpy()
    root_position = (robot.data.root_pos_w[index]-recorder.env.scene.env_origins[index]).detach().cpu().numpy()
    pose = np.eye(4)
    pose[:3, :3] = root_rotation @ rotation
    pose[:3, 3] = root_rotation @ position + root_position
    recorder.episode.add('autonomous/grasp_visualization/selected_index', torch.tensor(candidate_index))
    recorder.episode.add('autonomous/grasp_visualization/wrist_pose', torch.from_numpy(pose))


def gripper_lines(pose, width):
    """Schematic jaws ending at the insertion tip; not a collision mesh."""
    half = width / 2
    local = np.array([[0, -half, 0], [-.06, -half, 0], [-.06, half, 0], [0, half, 0],
                      [np.nan]*3, [-.06, 0, 0], [-.10, 0, 0]])
    return transform_points(local, pose[:3, :3], pose[:3, 3])


def _line(points, name, color, width=3, **kwargs):
    return dict(type='scatter3d', mode='lines', x=points[:, 0].tolist(), y=points[:, 1].tolist(),
                z=points[:, 2].tolist(), name=name, line=dict(color=color, width=width), **kwargs)


def scene_traces(snapshot):
    points, colors = snapshot['points'], snapshot['colors']
    traces = [dict(type='scatter3d', mode='markers', name='Scene RGB-D',
        x=points[:, 0].tolist(), y=points[:, 1].tolist(), z=points[:, 2].tolist(),
        marker=dict(size=2, color=[f'rgb({r},{g},{b})' for r, g, b in colors.astype(int)]),
        hoverinfo='skip')]
    target = snapshot['target_points']
    traces.append(dict(type='scatter3d', mode='markers', name='Target points',
        x=target[:, 0].tolist(), y=target[:, 1].tolist(), z=target[:, 2].tolist(),
        marker=dict(size=3, color='#f59e0b'), hoverinfo='skip'))
    poses, widths, scores = snapshot['candidate_poses'], snapshot['widths'], snapshot['scores']
    selected = int(snapshot.get('selected_index', -1))
    # Separate traces make individual candidates toggleable in the legend.
    for index, (pose, width, score) in enumerate(zip(poses, widths, scores)):
        chosen = index == selected
        label = f'{"SELECTED" if chosen else "Candidate"} {index+1} · score {score:.3f}'
        traces.append(_line(gripper_lines(pose, width), label, '#16a34a' if chosen else '#38bdf8',
                            width=3, opacity=1 if chosen else .55,
                            hovertemplate=label+'<extra></extra>'))
    if 0 <= selected < len(poses):
        pose = poses[selected]
        # Approach runs from behind the grasp toward the tip.
        start, end = pose[:3, 3]-.13*pose[:3, 0], pose[:3, 3]
        traces.append(_line(np.array([start, end]), 'Selected approach → tip', '#16a34a', width=3))
        direction = .025*pose[:3, 0]
        traces.append(dict(type='cone', name='Approach arrow', x=[float(end[0])], y=[float(end[1])], z=[float(end[2])],
                           u=[float(direction[0])], v=[float(direction[1])], w=[float(direction[2])],
                           anchor='tip', sizemode='absolute', sizeref=.025, showscale=False,
                           colorscale=[[0, '#16a34a'], [1, '#16a34a']], showlegend=False,
                           hoverinfo='skip'))
    if 'wrist_pose' in snapshot:
        wrist = snapshot['wrist_pose']
        for axis, (name, color) in enumerate(zip('XYZ', ['#ef4444', '#22c55e', '#3b82f6'])):
            points = np.array([wrist[:3, 3], wrist[:3, 3]+.05*wrist[:3, axis]])
            traces.append(_line(points, f'Commanded wrist {name}', color, width=6))
    return traces


def load_attempts(dataset_file):
    """Read only optional snapshots, including failures and replayed pickups."""
    import h5py
    dataset_file = Path(dataset_file)
    summary_path = dataset_file.with_name('summary.json')
    reasons = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        reasons = {(a['condition_id'], a['attempt_id']): a.get('reason') for a in summary.get('attempts', [])}
    attempts = []
    with h5py.File(dataset_file, 'r') as data:
        for name in sorted(data['data'], key=lambda n: int(n.rsplit('_', 1)[-1])):
            episode = data['data'][name]
            auto = episode.get('autonomous')
            if auto is None:
                continue
            condition, attempt = int(auto['condition_id'][0]), int(auto['attempt_id'][0])
            selected = -1
            traces = []
            center = [0., 0., 0.]
            if 'grasp_visualization' in auto:
                snapshot = {key: value[0] for key, value in auto['grasp_visualization'].items()}
                traces = scene_traces(snapshot)
                center = snapshot['object_position'].tolist()
                selected = int(snapshot.get('selected_index', -1))
                detail = f"{len(snapshot['candidate_poses'])} usable candidates. "
                detail += f'Selected candidate {selected+1} for execution.' if selected >= 0 else 'No grasp selected for execution.'
                if 'pickup_replayed' in auto and bool(auto['pickup_replayed'][0]):
                    detail += f" Pickup replayed from attempt {int(auto['pickup_source_attempt'][0])}; showing its original detection."
            else:
                detail = 'No detection snapshot saved. Enable --visualize_grasps when collecting.'
            success = bool(episode.attrs.get('success', False))
            detail += ' Task succeeded.' if success else ' Task did not succeed.'
            if reasons.get((condition, attempt)):
                detail += ' Reason: '+reasons[(condition, attempt)]
            attempts.append(dict(label=f'{name} · condition {condition} · attempt {attempt}',
                                 detail=detail, traces=traces, center=center))
    if not attempts:
        raise ValueError('Dataset contains no recorded attempts')
    return attempts


def export_grasp_viewer(dataset_file, output=None, *, open_browser=False):
    """Write a self-contained HTML file; no server or network needed to view it."""
    from plotly.offline import get_plotlyjs
    from plotly.utils import PlotlyJSONEncoder
    attempts = load_attempts(dataset_file)
    output = Path(output) if output else Path(dataset_file).with_name('grasps.html')
    payload = json.dumps(attempts, cls=PlotlyJSONEncoder).replace('<', '\\u003c')
    template = Path(__file__).with_name('grasp_viewer.html').read_text()
    html = template.replace('/* PLOTLY_LIBRARY */', get_plotlyjs()).replace('/* ATTEMPT_DATA */', payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    print(f'Grasp visualization: {output.resolve()}', flush=True)
    if open_browser:
        import webbrowser
        if not webbrowser.open(output.resolve().as_uri()):
            print('Could not open a browser automatically; open grasps.html manually.', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_file', required=True)
    parser.add_argument('--output')
    parser.add_argument('--open', action='store_true', dest='open_browser')
    args = parser.parse_args()
    export_grasp_viewer(args.dataset_file, args.output, open_browser=args.open_browser)


if __name__ == '__main__':
    main()
