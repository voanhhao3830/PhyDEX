from types import SimpleNamespace as NS
import pytest
import torch
from extdex_data_collection.autonomous.config import CollectionConfig
from extdex_data_collection.autonomous.planning.motion import CollisionCheckedIKMotion, MotionFailure


def planner(clearance):
    p=object.__new__(CollisionCheckedIKMotion)
    p.model=NS(reference_joint_positions=torch.zeros(6))
    p.joint_limits=torch.tensor([[-2.,2.]]*6)
    p.collision_geometry=NS(clearance=clearance)
    return p


@pytest.mark.parametrize('kind',[0,1])
def test_checks_collision_between_coarse_samples(kind):
    q=torch.zeros((34,6));q[7,0]=.5
    def clearance(rows):
        c=torch.ones((len(rows),2));c[:,kind]=torch.where(rows[:,0]>.4,-.01,1.);return c
    with pytest.raises(MotionFailure,match='world' if kind==0 else 'self'):
        planner(clearance).validate(q)


def test_clear_path_and_invalid_states():
    p=planner(lambda q:torch.ones((len(q),2)))
    p.validate(torch.zeros((20,6)))
    for value in (float('nan'),3.):
        with pytest.raises(MotionFailure,match='joint limits|nonfinite'):
            p.validate(torch.full((1,6),value))


def test_flag_remains_opt_in_and_ik_only():
    assert not CollectionConfig().ik_pickup_collision_check
    with pytest.raises(ValueError,match='motion_source=ik'):
        CollectionConfig.from_dict({'motion_source':'curobo','ik_pickup_collision_check':True})
    assert CollectionConfig.from_dict({'motion_source':'ik','ik_pickup_collision_check':True,'use_collision_constraint':False}).ik_pickup_collision_check
