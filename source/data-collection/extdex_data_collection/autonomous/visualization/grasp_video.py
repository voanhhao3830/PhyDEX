"""Project recorded grasp targets into RGB video using each frame's calibration."""
import numpy as np
from scipy.spatial.transform import Rotation

from extdex_data_collection.autonomous.visualization.grasp_visualization import gripper_lines


PHASES = {0: 'Observation', 1: 'Pregrasp', 2: 'Approach', 3: 'Closing gripper',
          4: 'Lift', 5: 'Throw', 6: 'Braking', 7: 'Landing evaluation', 8: 'Preparation'}


def project_segment(start, end, intrinsics, camera_position, camera_rotation, near=.01):
    """Project an environment-frame segment; clip it against the optical near plane."""
    points = (np.asarray([start, end])-camera_position) @ camera_rotation
    if not np.isfinite(points).all() or (points[:, 2] < near).all():
        return None
    for index in (0, 1):
        if points[index, 2] < near:
            other = points[1-index]
            ratio = (near-points[index, 2])/(other[2]-points[index, 2])
            points[index] += ratio*(other-points[index])
    pixels = points @ intrinsics.T
    return pixels[:, :2]/pixels[:, 2:3]


class GraspVideoOverlay:
    def __init__(self, episode, sensors):
        if 'autonomous/grasp_visualization' not in episode:
            raise ValueError('No grasp snapshot recorded; collect with --visualize_grasps first')
        for name in ('intrinsics', 'position', 'quaternion_ros'):
            if name not in sensors:
                raise ValueError(f'Grasp overlay requires recorded camera {name}')
        self.sensors = sensors
        self.snapshot = {key: value[0] for key, value in episode['autonomous/grasp_visualization'].items()}
        self.times = episode['timestamps'][:]
        self.phases = episode['autonomous/phase'][:].reshape(-1)
        self.selected = int(self.snapshot.get('selected_index', -1))
        self.poses = self.snapshot['candidate_poses']
        self.widths = self.snapshot['widths']
        moved = np.flatnonzero(self.phases != 0)
        # Earlier snapshots lack an explicit time; planning starts after observation.
        self.detection_time = float(self.snapshot.get('detection_time',
            self.times[moved[0]] if len(moved) else self.times[-1]))
        self.success = bool(episode.attrs.get('success', False))
        self.condition = int(episode['autonomous/condition_id'][0])
        self.attempt = int(episode['autonomous/attempt_id'][0])

    def draw(self, frame, index, timestamp, *, last=False):
        import cv2
        result = frame.copy()
        height, width = frame.shape[:2]
        step = np.clip(np.searchsorted(self.times, timestamp, side='right')-1, 0, len(self.phases)-1)
        phase = int(self.phases[step])
        intrinsics = self.sensors['intrinsics'][index]
        position = self.sensors['position'][index]
        quat = self.sensors['quaternion_ros'][index]
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()

        def lines(points, color, thickness):
            for start, end in zip(points[:-1], points[1:]):
                projected = project_segment(start, end, intrinsics, position, rotation)
                if projected is None:
                    continue
                a, b = np.clip(np.rint(projected), -1_000_000, 1_000_000).astype(int)
                visible, a, b = cv2.clipLine((0, 0, width, height), tuple(a), tuple(b))
                if visible:
                    cv2.line(result, a, b, color, thickness, cv2.LINE_AA)

        active = timestamp >= self.detection_time-1e-8 and phase <= 2
        if active:
            for candidate, (pose, jaw_width) in enumerate(zip(self.poses, self.widths)):
                if candidate != self.selected:
                    lines(gripper_lines(pose, jaw_width), (56, 189, 248), 1)
            if 0 <= self.selected < len(self.poses):
                pose = self.poses[self.selected]
                lines(gripper_lines(pose, self.widths[self.selected]), (25, 235, 75), 1)
                lines(np.array([pose[:3, 3]-.10*pose[:3, 0], pose[:3, 3]]), (25, 235, 75), 1)
            if 'wrist_pose' in self.snapshot:
                wrist = self.snapshot['wrist_pose']
                for axis, color in enumerate(((255, 65, 65), (30, 230, 80), (80, 110, 255))):
                    lines(np.array([wrist[:3, 3], wrist[:3, 3]+.05*wrist[:3, axis]]), color, 2)

        scale = max(.35, width/1280)
        line_height = max(16, round(34*scale))
        band = result[:2*line_height+10]
        band[:] = (band.astype(float)*.2).astype(np.uint8)
        if active:
            chosen = f'selected #{self.selected+1}' if self.selected >= 0 else 'none selected'
            title = f'{len(self.poses)} usable grasps | {chosen}'
            subtitle = 'Blue: candidates | Green: selected target | RGB: wrist axes'
        elif timestamp < self.detection_time:
            title, subtitle = 'Observing object', 'Grasp targets appear after detection'
        else:
            title, subtitle = 'Executing motion', 'Grasp target markers hidden after approach'
        cv2.putText(result, title, (10, line_height), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(result, subtitle, (10, 2*line_height), cv2.FONT_HERSHEY_SIMPLEX,
                    scale*.8, (225, 230, 235), 1, cv2.LINE_AA)
        result[-line_height-10:] = (result[-line_height-10:].astype(float)*.2).astype(np.uint8)
        status = f'Condition {self.condition} / attempt {self.attempt} | {PHASES.get(phase, str(phase))} | {timestamp:.2f}s'
        if last:
            status += ' | SUCCESS' if self.success else ' | FAILED'
        cv2.putText(result, status, (10, height-9), cv2.FONT_HERSHEY_SIMPLEX,
                    scale*.8, (255, 255, 255), 1, cv2.LINE_AA)
        return result
