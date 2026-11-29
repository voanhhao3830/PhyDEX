"""Calibrated grasp overlays preserve playback and disappear after approach."""
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from extdex_data_collection.autonomous.visualization.grasp_video import project_segment, GraspVideoOverlay
from extdex_data_collection.autonomous.visualization.video import export_episode


def test_projection_respects_rotated_camera_and_near_plane():
    k = np.array([[100.,0,50], [0,100,40], [0,0,1]])
    camera = np.array([2., -3., 1.])
    rotation = Rotation.from_euler('y', 90, degrees=True).as_matrix()
    local = np.array([[0.,0,1.], [.1,.2,1.]])
    world = local @ rotation.T + camera
    np.testing.assert_allclose(project_segment(*world, k, camera, rotation), [[50,40],[60,60]])
    assert project_segment([0,0,-1],[0,0,-2],k,np.zeros(3),np.eye(3)) is None
    assert np.isfinite(project_segment([0,0,-1],[0,0,1],k,np.zeros(3),np.eye(3))).all()


def test_overlay_keeps_frame_count_and_only_draws_grasps_during_approach(tmp_path):
    path=tmp_path/'dataset.hdf5'
    count=9
    with h5py.File(path,'w') as f:
        e=f.create_group('data/demo_0')
        e.attrs['success']=False
        e['timestamps']=np.arange(count)/30
        e['autonomous/phase']=[0,0,1,1,2,2,3,4,4]
        e['autonomous/condition_id']=[0]
        e['autonomous/attempt_id']=[0]
        sensors=e.create_group('sensors')
        sensors['rgb']=np.full((count,128,128,3),100,dtype=np.uint8)
        sensors['timestamps']=np.arange(count)/30
        sensors['intrinsics']=np.repeat(np.array([[[400.,0,64], [0,400,64], [0,0,1]]]),count,axis=0)
        sensors['position']=np.zeros((count,3))
        sensors['quaternion_ros']=np.repeat([[1.,0,0,0]],count,axis=0)
        pose=np.eye(4)
        pose[:3,:3]=np.array([[0,1,0],[0,0,1],[1,0,0]])
        pose[2,3]=1
        g=e.create_group('autonomous/grasp_visualization')
        g['candidate_poses']=pose[None,None]
        g['widths']=[[.05]]
        g['selected_index']=[0]
        g['detection_time']=[2/30]
        overlay=GraspVideoOverlay(e,sensors)
        def greens(index):
            rgb=overlay.draw(sensors['rgb'][index],index,index/30)
            return ((rgb[:,:,1]>200)&(rgb[:,:,0]<70)&(rgb[:,:,2]<100)).sum()
        assert greens(0)==0
        assert greens(2)>10
        assert greens(7)==0
    video=export_episode(path,tmp_path/'grasps.mp4',grasp_overlay=True)
    import cv2
    capture=cv2.VideoCapture(str(video))
    decoded=0
    while capture.read()[0]: decoded+=1
    assert capture.get(cv2.CAP_PROP_FPS)==30
    capture.release()
    assert decoded==count
    with h5py.File(path) as f:
        assert np.all(f['data/demo_0/sensors/rgb'][:]==100)  # Source frames remain unchanged.
