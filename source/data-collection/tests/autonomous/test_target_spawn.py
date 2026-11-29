import numpy as np
from scipy.spatial.transform import Rotation
import pytest

from extdex_data_collection.autonomous.objects.target_spawn import supported_target_offset


def test_seeded_target_translation_stays_inside_rotated_counter():
    bounds = [[-.12,-.07,0.], [.12,.07,.08]]
    center = np.array([2., -3., .8])
    rotation = Rotation.from_euler('z', 30, degrees=True)
    quat = rotation.as_quat()[[3,0,1,2]]
    size = [.5,.4,.04]
    position = [2.08,-3.,.823]
    corners = np.array([[x,y,z] for x in np.array(bounds)[:,0]
        for y in np.array(bounds)[:,1] for z in np.array(bounds)[:,2]])
    offsets = []
    for seed in range(25):
        offset = supported_target_offset(bounds,position,center,size,quat,.1,seed)
        assert np.max(np.abs(offset[:2])) <= .1 and offset[2] == 0
        local = (corners+position+offset-center) @ rotation.as_matrix()
        assert (np.abs(local[:,:2]) <= np.array(size)[:2]/2-.002).all()
        assert np.array_equal(offset,supported_target_offset(bounds,position,center,size,quat,.1,seed))
        offsets.append(offset)
    assert np.unique(offsets,axis=0).shape[0] == 25


def test_unsupported_target_fails_instead_of_spawning_off_counter():
    with pytest.raises(ValueError,match='No supported target'):
        supported_target_offset([[-1,-1,0],[1,1,.1]], [0,0,1], [0,0,.9],
                                [.2,.2,.2], [1,0,0,0], .1, 713)
