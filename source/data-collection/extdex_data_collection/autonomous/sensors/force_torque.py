"""Pre-action joint reaction measurements; no simulated external-force estimator."""
import math


def window_samples(seconds, step_dt):
    if not math.isfinite(seconds) or not math.isfinite(step_dt) or seconds <= 0 or step_dt <= 0:
        raise ValueError("F/T window and timestep must be finite and positive")
    return max(1, math.ceil(seconds / step_dt - 1e-9))


def configure_recording(env, context, config):
    """Resolve explicit bodies once before any episode starts, including parallel runs."""
    robot = env.scene["robot"]
    names = list(config.ft_body_names) or [context.wrist_body_name]
    missing = set(names) - set(robot.body_names)
    if missing:
        raise ValueError(f"Unknown F/T bodies {sorted(missing)}; available: {robot.body_names}")
    if not math.isclose(env.step_dt, env.physics_dt, abs_tol=1e-12):
        raise ValueError("Autonomous F/T recording requires one physics step per action")
    env._autonomous_ft = {"body_names": names,
                          "body_ids": [robot.body_names.index(name) for name in names],
                          "window_s": config.ft_window_s,
                          "window_samples": window_samples(config.ft_window_s, env.step_dt)}
    return env._autonomous_ft


def measurement_metadata(env):
    settings = env._autonomous_ft
    return {"body_names": settings["body_names"], "axes": ["fx", "fy", "fz", "tx", "ty", "tz"],
            "units": ["N", "N", "N", "N m", "N m", "N m"],
            "source": "robot.data.body_incoming_joint_wrench_b",
            "frame": "child joint frame of each named body's incoming joint (PhysX Tensor API convention)",
            "frame_reference": "https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/"
                               "runtime/source/omni.physics.tensors/docs/api/python.html#"
                               "omni.physics.tensors.impl.api.ArticulationView.get_link_incoming_joint_force",
            "meaning": "joint reaction from parent to child; includes gravity and inertial loads; untared",
            "sample_hz": 1 / env.step_dt, "window_s": settings["window_s"],
            "window_samples": settings["window_samples"],
            "history_order": "oldest to newest, includes current pre-action sample; no future samples",
            "padding": "zero, with validity mask; first sample after reset is invalid",
            "reference": "https://arxiv.org/html/2411.15753v2#A1.SS1"}
