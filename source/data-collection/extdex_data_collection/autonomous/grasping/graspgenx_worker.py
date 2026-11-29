"""Run with the isolated GraspGenX Python; accepts numeric NPZ files only."""
import argparse
import os
from pathlib import Path
import random
import sys

# The sibling adapter is also named graspgenx.py. Import the installed NVIDIA
# package rather than resolving that sibling as a top-level module.
sys.path = [p for p in sys.path if Path(p).resolve() != Path(__file__).resolve().parent]

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--assets_dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check_runtime", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--planner", choices=("diffusion", "graspmoe"), default="graspmoe")
    parser.add_argument("--num_grasps", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--max_points", type=int, default=2048)
    parser.add_argument("--max_tilt_degrees", type=float, default=180.)
    parser.add_argument("--collision_distance", type=float, default=.003)
    args = parser.parse_args()
    checkpoints, assets = Path(args.checkpoint_dir).resolve(), Path(args.assets_dir).resolve()
    if not checkpoints.is_dir() or not assets.is_dir():
        raise FileNotFoundError("Run scripts/autonomous/setup_graspgenx.sh first")
    # Explicit existing roots prevent upstream's on-import network downloads.
    os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(checkpoints.parent)
    os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(assets.parent.parent)
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    from graspgenx.x_grippers import resolve_gripper_info
    gripper = resolve_gripper_info('robotiq_2f_85', str(assets))
    if gripper.collision_mesh.is_empty:
        raise RuntimeError("Robotiq collision mesh is empty; fetch its Git LFS contents")
    if args.check_runtime:
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.utils.checkpoint_io import load_model_cfg
        GraspGenXSampler(load_model_cfg(str(checkpoints/'gen'), str(checkpoints/'dis')),
                        gripper_info=gripper)
        print("GraspGenX Robotiq 2F-85 model and assets loaded successfully")
        return
    if not args.input or not args.output:
        parser.error("--input and --output are required for inference")
    with np.load(args.input, allow_pickle=False) as data:
        target, background = data["target"], data["background"]
        cached = (data['cached_poses'].copy(), data['cached_scores'].copy()) if 'cached_poses' in data else None
    if target.ndim != 2 or target.shape[1] != 3 or len(target) < 32 or not np.isfinite(target).all():
        raise ValueError("Expected at least 32 finite target XYZ points")
    if len(target) > args.max_points:
        target = target[np.random.choice(len(target), args.max_points, replace=False)]
    from graspgenx.samplers import run_planner_on_object
    if cached is None:
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.utils.checkpoint_io import load_model_cfg
        sampler = GraspGenXSampler(load_model_cfg(str(checkpoints/'gen'), str(checkpoints/'dis')),
                                  gripper_info=gripper)
        poses, scores, tags, _ = run_planner_on_object(
            target, sampler, planner=args.planner, grasp_threshold=args.threshold,
            num_grasps=args.num_grasps, topk_num_grasps=-1,
            moe_obb_density="sparse")
    else:
        poses, scores = cached
        tags = ['cached'] * len(scores)
    # GraspMoE assumes Z-up; both branches are subsequently checked against the
    # same world-down approach cone and observed background geometry.
    branches = np.array([0 if tag == "diff" else 2 if tag == 'cached' else 1 for tag in tags], dtype=np.int8)
    keep = -poses[:, 2, 2] >= np.cos(np.deg2rad(args.max_tilt_degrees)) - 1e-6
    poses, scores, branches = poses[keep], scores[keep], branches[keep]
    if args.collision_distance > 0 and len(poses):
        if cached is not None:
            import trimesh
            sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
            from extdex_data_collection.autonomous.grasping.grasp_collision import collision_free_grasps
            samples, _ = trimesh.sample.sample_surface(gripper.collision_mesh, 2000)
            keep = collision_free_grasps(background, poses, samples, args.collision_distance)
        else:
            from graspgenx.utils.collision_filter import filter_colliding_grasps
            keep = filter_colliding_grasps(background, poses, gripper.collision_mesh,
                                           collision_threshold=args.collision_distance,
                                           num_collision_samples=2000, batch_size=1, device=args.device)
        poses, scores, branches = poses[keep], scores[keep], branches[keep]
    np.savez(args.output, poses=poses, scores=scores, branches=branches)


if __name__ == "__main__":
    main()
