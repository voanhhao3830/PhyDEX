import torch
from extdex_data_collection.autonomous.planning.pickup_timing import slow_pickup_path


def test_slower_pickup_preserves_waypoints_and_reduces_per_step_motion():
    path = torch.tensor([[0., 0.], [1., 2.], [0., 3.]])
    result = slow_pickup_path(path, .5)
    torch.testing.assert_close(result[::2], path)
    assert len(result) == 2*(len(path)-1)+1
    assert (result[1:]-result[:-1]).abs().max() == (path[1:]-path[:-1]).abs().max()/2
    torch.testing.assert_close(path, torch.tensor([[0., 0.], [1., 2.], [0., 3.]]))
