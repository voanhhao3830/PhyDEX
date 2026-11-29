"""Sufficient contact-wrench constraints from a measured, finite finger patch.

Eight-sided inscribed friction pyramids and summed per-finger normal-force
budgets bound a fixed affine force allocation. This is conservative: failure
of this allocation does not prove that every possible contact force fails.
The model is a closed-grip approximation, not an opening-transient model.
"""
from dataclasses import dataclass
import numpy as np
import torch
from scipy.optimize import linprog


def combine_friction(a, b, mode_a='average', mode_b='average'):
    modes = ('average', 'min', 'multiply', 'max')
    if mode_a not in modes or mode_b not in modes:
        raise ValueError('Unknown PhysX friction combine mode')
    mode = modes[max(modes.index(mode_a), modes.index(mode_b))]
    return {'average': lambda: (a+b)/2, 'min': lambda: min(a,b),
            'multiply': lambda: a*b, 'max': lambda: max(a,b)}[mode]()


@dataclass(frozen=True)
class GripConstraint:
    force_map: torch.Tensor
    force_bias: torch.Tensor
    wrench_rows: torch.Tensor
    bounds: torch.Tensor
    residual_map: torch.Tensor
    residual_bias: torch.Tensor
    residual_tolerance: torch.Tensor
    metadata: dict

    def margins(self, wrench):
        cone = self.bounds - wrench @ self.wrench_rows.T
        residual = wrench @ self.residual_map.T - self.residual_bias
        return torch.cat((cone, 1-(residual/self.residual_tolerance).square()), dim=-1)


def build_grip_constraint(points, normals, fingers, mu, normal_budgets, com, reference_wrench,
                          reference):
    """Fit a feasible static allocation, then constrain its affine continuation.

Points/normals/COM and wrench are all in the same wrist frame. Budgets are
measured sustainable loads with a caller-supplied margin, not motor limits.
No fictitious torsional contact moment is added to a point contact.
"""
    points, normals, com = (np.asarray(x, dtype=float) for x in (points, normals, com))
    fingers = np.asarray(fingers, dtype=int)
    mu, caps, w0 = (np.asarray(x, dtype=float) for x in (mu, normal_budgets, reference_wrench))
    n = len(points)
    if (points.shape != (n,3) or normals.shape != (n,3) or fingers.shape != (n,)
            or mu.shape != (n,) or caps.shape != (2,) or com.shape != (3,) or w0.shape != (6,)
            or set(fingers.tolist()) != {0,1} or (caps <= 0).any() or (mu <= 0).any()
            or not all(np.isfinite(x).all() for x in (points,normals,mu,caps,com,w0))
            or not np.allclose(np.linalg.norm(normals,axis=1),1,atol=1e-5)):
        raise ValueError('Invalid measured grip contact model')
    lever = points-com
    length = max(.01, float(np.linalg.norm(lever,axis=1).max()))
    G = np.zeros((6,3*n))
    A, b, scales = [], [], []
    counts = np.bincount(fingers, minlength=2)
    for i, (r, normal) in enumerate(zip(lever,normals)):
        x,y,z = r
        G[:3,3*i:3*i+3] = np.eye(3)
        G[3:,3*i:3*i+3] = [[0,-z,y],[z,0,-x],[-y,x,0]]
        axis = np.eye(3)[np.argmin(np.abs(normal))]
        u = np.cross(normal,axis);u /= np.linalg.norm(u)
        v = np.cross(normal,u)
        directions = [-normal]
        directions += [np.cos(t)*u + np.sin(t)*v - mu[i]*np.cos(np.pi/8)*normal
                       for t in np.arange(8)*np.pi/4]
        for direction in directions:
            row = np.zeros(3*n);row[3*i:3*i+3] = direction
            A.append(row);b.append(0.);scales.append(caps[fingers[i]]/counts[fingers[i]])
    for finger in (0,1):
        row = np.zeros((n,3));row[fingers==finger] = normals[fingers==finger]
        A.append(row.reshape(-1));b.append(caps[finger]);scales.append(caps[finger])
    A,b,scales = np.array(A),np.array(b),np.array(scales)
    A /= scales[:,None];b /= scales
    # Maximize the minimum normalized margin at a gravity-only hold.
    S = np.diag([1,1,1,1/length,1/length,1/length])
    lp = linprog(np.r_[np.zeros(3*n),-1.], A_ub=np.c_[A,np.ones(len(b))],b_ub=b,
                 A_eq=np.c_[S@G,np.zeros(6)],b_eq=S@w0,
                 bounds=[(None,None)]*(3*n)+[(0,None)],method='highs',
                 options={'time_limit':5.})
    if not lp.success:
        raise ValueError('Measured grip cannot support static payload within friction and force budgets: '+lp.message)
    base = lp.x[:-1]
    # Weight incremental load towards contacts carrying more preload. The map
    # preserves wrench balance on supported dimensions; residual rows prohibit
    # invented torque support for degenerate/collinear contact patches.
    normal_load = np.maximum((base.reshape(n,3)*normals).sum(-1),
                             .05*caps[fingers]/counts[fingers])
    weights = np.repeat(np.sqrt(normal_load),3)
    mapping = weights[:,None]*np.linalg.pinv((S@G)*weights[None,:],rcond=1e-8)@S
    bias = base-mapping@w0
    residual_map = np.eye(6)-G@mapping
    tensor = lambda x: torch.as_tensor(x,device=reference.device,dtype=reference.dtype)
    metadata = dict(contact_points_wrist=points.tolist(),contact_normals_wrist=normals.tolist(),
        contact_fingers=fingers.tolist(),effective_friction=mu.tolist(),normal_budgets_n=caps.tolist(),
        static_margin=float(lp.x[-1]),wrench_rank=int(np.linalg.matrix_rank(S@G)),
        static_wrench=w0.tolist(),static_contact_forces=base.reshape(n,3).tolist(),
        model='affine_contact_force_allocation_inscribed_8_sided_cones_closed_grip_only')
    return GripConstraint(tensor(mapping),tensor(bias),tensor(A@mapping),tensor(b-A@bias),
        tensor(residual_map),tensor(G@bias),tensor([1e-4]*3+[length*1e-4]*3),metadata)
