"""Stable collision-hull orientations and bounded, supported pickup proposals."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


def stable_rotations(vertices, center_of_mass, margin=.001):
    """Rest convex-hull faces on the counter only when the actual COM is supported.

    Coplanar triangles are combined into a support polygon. Rotation around world
    Z is sampled separately, so this bank has one representative per stable face.
    """
    vertices=np.unique(np.asarray(vertices,dtype=float),axis=0)
    com=np.asarray(center_of_mass,dtype=float)
    hull=ConvexHull(vertices)
    normals=[]; result=[]
    for equation in hull.equations:
        normal=equation[:3]
        if any(np.dot(normal,other)>1-1e-6 for other in normals):
            continue
        normals.append(normal)
        down=np.array([0.,0.,-1.]);axis=np.cross(normal,down)
        angle=np.arccos(np.clip(np.dot(normal,down),-1,1))
        if np.linalg.norm(axis)<1e-8:
            rotation=Rotation.from_rotvec([angle,0.,0.])
        else:
            rotation=Rotation.from_rotvec(axis/np.linalg.norm(axis)*angle)
        points=rotation.apply(vertices)
        contact=points[points[:,2]<points[:,2].min()+1e-5,:2]
        if len(contact)<3:
            continue
        try:
            polygon=ConvexHull(contact)
        except QhullError:
            continue
        rotated_com = rotation.apply(com)
        signed=polygon.equations[:,:2]@rotated_com[:2]+polygon.equations[:,2]
        if np.max(signed)<=-margin and rotated_com[2] > points[:, 2].min():
            result.append(rotation.as_matrix())
    return result


def propose_pose(rng, vertices, rotation, surface_center, surface_size, surface_quaternion,
                 constraints, proposals=512):
    """Use the same workspace and edge gaps as the dataset's joint layout."""
    rotation=Rotation.from_euler('z',rng.uniform(-np.pi,np.pi))*Rotation.from_matrix(rotation)
    points=rotation.apply(vertices)
    center,size=np.asarray(surface_center),np.asarray(surface_size)
    robot=np.asarray(constraints['robot_position'])
    forward,lateral=constraints['forward_range_m'],constraints['lateral_range_m']
    xy=robot[:2]+rng.uniform([forward[0],lateral[0]],[forward[1],lateral[1]],(proposals,2))
    positions=np.column_stack((xy,np.full(proposals,center[2]+size[2]/2-points[:,2].min()+.001)))
    world=points[None]+positions[:,None]
    surface=Rotation.from_quat(np.asarray(surface_quaternion)[[1,2,3,0]])
    local=(world-center)@surface.as_matrix()
    valid=(np.abs(local[:,:,:2])<=size[:2]/2-.02).all((1,2))
    valid &= np.linalg.norm(xy-robot[:2],axis=1)<=constraints['maximum_xy_radius_m']
    low,high=world[:,:,:2].min(1),world[:,:,:2].max(1)
    for obstacle in constraints['obstacles_xy']:
        obstacle=np.asarray(obstacle)
        distance=np.linalg.norm(np.maximum(0,np.maximum(low-obstacle[1],obstacle[0]-high)),axis=1)
        valid &= distance>=constraints['minimum_gap_m']
    indices=np.flatnonzero(valid)
    if not len(indices):
        return None
    return np.r_[positions[indices[0]],rotation.as_quat()[[3,0,1,2]]]


def supported_pose(pose, vertices, surface_center, surface_size, surface_quaternion, constraints):
    """Check the settled pose as well as the proposal; settling may move an object."""
    pose=np.asarray(pose);points=Rotation.from_quat(pose[[4,5,6,3]]).apply(vertices)+pose[:3]
    center,size=np.asarray(surface_center),np.asarray(surface_size)
    surface=Rotation.from_quat(np.asarray(surface_quaternion)[[1,2,3,0]])
    local=(points-center)@surface.as_matrix()
    if not (np.abs(local[:,:2])<=size[:2]/2-.02+1e-6).all():
        return False
    bottom=points[:,2].min()-(center[2]+size[2]/2)
    if not -.002<=bottom<=.005:
        return False
    relative=pose[:2]-np.asarray(constraints['robot_position'])[:2]
    lo,hi=constraints['forward_range_m'];left,right=constraints['lateral_range_m']
    if not (lo<=relative[0]<=hi and left<=relative[1]<=right
            and np.linalg.norm(relative)<=constraints['maximum_xy_radius_m']):
        return False
    low,high=points[:,:2].min(0),points[:,:2].max(0)
    for obstacle in constraints['obstacles_xy']:
        obstacle=np.asarray(obstacle)
        if np.linalg.norm(np.maximum(0,np.maximum(low-obstacle[1],obstacle[0]-high)))<constraints['minimum_gap_m']:
            return False
    return True
