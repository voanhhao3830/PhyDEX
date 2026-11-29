"""Tip interception and torque-free orientation of an axisymmetric practice dart."""
from dataclasses import dataclass, replace
import math
import numpy as np
import torch


def flight_axis(axis, omega, time, inertia_ratio):
    # For an axisymmetric rigid body, its symmetry axis precesses about constant
    # angular momentum L at angular rate L/I_transverse. No aerodynamic steering.
    rate = omega+(inertia_ratio-1)*(omega*axis).sum(-1, keepdim=True)*axis
    angle = rate.norm(dim=-1)*time
    cross = torch.linalg.cross(rate, axis)
    return (axis*angle.cos()[...,None] + cross*(time*torch.sinc(angle/math.pi))[...,None]
            + rate*(rate*axis).sum(-1,keepdim=True)
            *(.5*time.square()*torch.sinc(angle/(2*math.pi)).square())[...,None])


@dataclass(frozen=True)
class DartFlight:
    axis_in_wrist: torch.Tensor
    tip_length: float
    inertia_ratio: float
    max_spin: float = .5
    min_speed: float = 1.
    minimum_wrist_2: float = -2.4
    axis_angle: float = math.radians(12.)
    velocity_angle: float = math.radians(12.)

    def to(self, reference):
        return replace(self, axis_in_wrist=self.axis_in_wrist.to(reference))

    def state(self, model, q, qd, point, flight_time):
        position, velocity = model.point_state(q, qd, point)
        _, rotation = model.forward(q)
        axis = rotation @ self.axis_in_wrist
        omega = model.jacobian(q, point)[3:] @ qd
        arriving_axis = flight_axis(axis, omega, flight_time, self.inertia_ratio)
        tip = position+velocity*flight_time+.5*model.gravity*flight_time.square()+self.tip_length*arriving_axis
        arrival_velocity = velocity+model.gravity*flight_time
        rate = omega+(self.inertia_ratio-1)*(omega*axis).sum()*axis
        tip_velocity = arrival_velocity+self.tip_length*torch.linalg.cross(rate, arriving_axis)
        return tip, axis, arriving_axis, omega, velocity, tip_velocity

    def constraints(self, model, q, qd, point, flight_time, target):
        tip, axis, arrival, omega, velocity, tip_velocity = self.state(model,q,qd,point,flight_time)
        position, _ = model.point_state(q,qd,point)
        return torch.stack((
            (target[0]-position[0]-self.tip_length*axis[0]-.08)/.1,
            (tip_velocity[0]-self.min_speed),
            (arrival[0]-math.cos(self.axis_angle))*10,
            ((arrival*tip_velocity).sum()/tip_velocity.norm().clamp_min(1e-6)-math.cos(self.velocity_angle))*10,
            ((axis*velocity).sum()/velocity.norm().clamp_min(1e-6)-math.cos(math.radians(20.)))*10,
            1-omega.square().sum()/self.max_spin**2,
            1-omega.square().sum()*flight_time.square()/math.radians(20.)**2,
            (q[4]-self.minimum_wrist_2)/.5))


    def initial_parameters(self, model, joint_limits, velocity_limits, q0, point, target, *, seed=712):
        """Solve tip interception and orientation before the full arm trajectory.

        A position-only IK seed with independently clipped joint velocities can
        introduce violent spin. This small endpoint solve respects the actual
        joint limits and produces a feasible directional release first.
        """
        from scipy.optimize import minimize, Bounds
        from extdex_data_collection.autonomous.planning.throw_optimizer import CudaPlanEvaluator, PlanningFailure
        def evaluate(x):
            tip = self.state(model, x[:6], x[6:12], point, x[12])[0]
            constraints = self.constraints(model, x[:6], x[6:12], point, x[12], target)
            cost = .001*(x[:6]-q0).square().sum()+.001*x[6:12].square().sum()+.01*x[12]
            return torch.cat((cost.reshape(1), tip-target, constraints))
        sample = torch.cat((q0, torch.zeros_like(q0), q0.new_full((1,), .15)))
        evaluator = CudaPlanEvaluator(evaluate, sample)
        speed = velocity_limits.detach().cpu().numpy()
        limits = joint_limits.detach().cpu().numpy()
        low = np.r_[limits[:,0]+.01, -speed, .05]
        high = np.r_[limits[:,1]-.01, speed, .5]
        low[4] = max(low[4], self.minimum_wrist_2)
        rng = np.random.default_rng(seed)
        try:
            for _ in range(8):
                start = sample.detach().cpu().numpy().copy()
                start[:6] += rng.normal(0, .35, 6)
                start[6:12] = rng.uniform(-1, 1, 6)*speed*.6
                result = minimize(lambda x: evaluator.values(x)[0], np.clip(start,low,high),
                    jac=lambda x: evaluator.jacobian(x)[0], method="SLSQP", bounds=Bounds(low,high),
                    constraints=(dict(type="eq",fun=lambda x:evaluator.values(x)[1:4],
                                      jac=lambda x:evaluator.jacobian(x)[1:4]),
                                 dict(type="ineq",fun=lambda x:evaluator.values(x)[4:],
                                      jac=lambda x:evaluator.jacobian(x)[4:])),
                    options={"maxiter":250,"ftol":1e-8})
                checked = evaluator.values(result.x)
                if result.success and np.linalg.norm(checked[1:4]) < .002 and checked[4:].min() > -.001:
                    return np.r_[result.x[:12], 2.4, result.x[12]]
        finally:
            evaluator.close()
        raise PlanningFailure("No tip-first dart release satisfies the configured joint limits and target placement")


def task_dart(context, reference):
    cfg = getattr(context.env.cfg, "dart", None)
    if cfg is None:
        return None
    from isaaclab.utils.math import matrix_from_quat
    robot = context.env.scene["robot"]
    if float(robot.data.root_quat_w[0,1:].abs().max()) > 1e-6:
        raise ValueError("Dart target currently requires world-aligned robot-root axes")
    wrist = robot.body_names.index(context.wrist_body_name)
    rotation = matrix_from_quat(robot.data.body_quat_w[0,wrist]).double()
    axis = matrix_from_quat(context.object.data.root_quat_w[0]).double()[:,2]
    return DartFlight((rotation.T@axis).to(reference),cfg["tip_length"],cfg["inertia_ratio"],
                      cfg["max_launch_spin"],cfg["minimum_speed"])


def dart_error(state, target, cfg):
    """YZ aim correction at the upright target, including measured release spin."""
    from scipy.optimize import brentq
    from scipy.spatial.transform import Rotation
    s = torch.as_tensor(np.asarray(state), dtype=torch.float64)
    axis = s.new_tensor(Rotation.from_quat(np.asarray(state)[[4,5,6,3]]).as_matrix()[:,2])
    gravity = s.new_tensor([0.,0.,-9.81])
    def tip(t):
        time = s.new_tensor(t)
        return s[:3]+s[7:10]*time+.5*gravity*time.square()+cfg["tip_length"]*flight_axis(
            axis,s[10:13],time,cfg["inertia_ratio"])
    times = np.linspace(0,1.2,241)
    last = float(tip(0)[0]-target[0])
    for a,b in zip(times[:-1],times[1:]):
        value = float(tip(b)[0]-target[0])
        if last < 0 <= value:
            t = brentq(lambda t: float(tip(t)[0]-target[0]),a,b)
            return (tip(t).numpy()-np.asarray(target))[1:]
        last = value
    return None
