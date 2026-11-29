"""Instantaneous mass properties of rigid and internally moving payloads.

The planner uses a frozen configuration at each measurement. PhysX continues
simulating the independent bodies and their passive constraints during motion.
"""
import torch


def articulated_payload(context):
    return getattr(getattr(getattr(context, "env", None), "cfg", None), "payload_articulation", False)


def payload_bodies(context):
    env = getattr(context, "env", None)
    names = getattr(getattr(env, "cfg", None), "payload_body_names", ())
    return tuple(env.scene[name] for name in names) if names else (context.object,)


def payload_mass(context, env_id=0):
    if articulated_payload(context):
        return float(context.object.root_physx_view.get_masses()[env_id].sum())
    fluid = getattr(getattr(context, "env", None), "fluid_payload", None)
    return sum(float(body.root_physx_view.get_masses()[env_id, 0])
               for body in payload_bodies(context)) + (fluid.mass if fluid is not None else 0.)


def combine_mass_properties(masses, centers, inertias):
    """Combine COM inertias expressed in a common frame using parallel axes."""
    total = masses.sum()
    center = (masses[:, None] * centers).sum(0) / total
    offsets = centers - center
    eye = torch.eye(3, dtype=centers.dtype, device=centers.device)
    shifts = offsets.square().sum(-1)[:, None, None]*eye - offsets[:, :, None]*offsets[:, None, :]
    inertia = (inertias + masses[:, None, None]*shifts).sum(0)
    return total, center, inertia


def payload_properties(context, env_id=0):
    """Return total kg, COM in shell frame, and COM inertia in shell axes."""
    from isaaclab.utils.math import matrix_from_quat
    shell = context.object
    position = shell.data.root_pos_w[env_id].double()
    bodies = payload_bodies(context)
    fluid = getattr(getattr(context, "env", None), "fluid_payload", None)
    if articulated_payload(context):
        view = shell.root_physx_view
        rotation = matrix_from_quat(shell.data.root_quat_w[env_id].double())
        relative = rotation.T @ matrix_from_quat(shell.data.body_quat_w[env_id].double())
        centers = (shell.data.body_com_pos_w[env_id].double()-position) @ rotation
        inertias = view.get_inertias()[env_id].reshape(-1, 3, 3).to(position)
        return combine_mass_properties(view.get_masses()[env_id].to(position), centers,
                                       relative @ inertias @ relative.transpose(-2, -1))
    if len(bodies) == 1 and fluid is None:
        view = shell.root_physx_view
        return (view.get_masses()[env_id, 0].to(position),
                view.get_coms()[env_id, :3].to(position),
                view.get_inertias()[env_id].reshape(3, 3).to(position))
    rotation = matrix_from_quat(shell.data.root_quat_w[env_id].double())
    masses, centers, inertias = [], [], []
    for body in bodies:
        view = body.root_physx_view
        mass = view.get_masses()[env_id, 0].to(position)
        com = view.get_coms()[env_id, :3].to(position)
        inertia = view.get_inertias()[env_id].reshape(3, 3).to(position)
        body_rotation = matrix_from_quat(body.data.root_quat_w[env_id].double())
        relative = rotation.T @ body_rotation
        centers.append(rotation.T @ (body.data.root_pos_w[env_id].double()-position) + relative @ com)
        inertias.append(relative @ inertia @ relative.T)
        masses.append(mass)
    if fluid is not None:
        mass, center, inertia = (value.to(position) for value in fluid.properties())
        masses.append(mass)
        centers.append(rotation.T @ (center-position))
        inertias.append(rotation.T @ inertia @ rotation)
    return combine_mass_properties(torch.stack(masses), torch.stack(centers), torch.stack(inertias))


def apply_payload_mass(context, mass, env_id=0):
    """Scale the whole assembly while preserving each body's nominal mass fraction."""
    from extdex_data_collection.autonomous.collection.throwing import apply_mass
    if articulated_payload(context):
        asset = context.object
        view = asset.root_physx_view
        masses, inertias = view.get_masses().cpu().clone(), view.get_inertias().cpu().clone()
        scale = mass / float(asset.data.default_mass[env_id].sum())
        masses[env_id] = asset.data.default_mass[env_id].cpu() * scale
        inertias[env_id] = asset.data.default_inertia[env_id].cpu() * scale
        ids = torch.tensor([env_id], dtype=torch.int32)
        view.set_masses(masses, ids)
        view.set_inertias(inertias, ids)
        return
    fluid = getattr(getattr(context, "env", None), "fluid_payload", None)
    if fluid is not None:
        if abs(mass-payload_mass(context, env_id)) > 1e-6:
            raise ValueError("Water mass overrides are unsupported: change fill volume in the asset instead.")
        return
    bodies = payload_bodies(context)
    nominal = [float(body.data.default_mass[env_id].sum()) for body in bodies]
    for body, fraction in zip(bodies, nominal):
        apply_mass(body, mass*fraction/sum(nominal), env_id)


def payload_release_state(context, env_id=0):
    """Use assembly COM position/velocity for ballistic feedback after release.

    Orientation and angular velocity retain the shell convention; correction
    only consumes position and linear velocity. Single-body behavior is unchanged.
    """
    from isaaclab.utils.math import matrix_from_quat
    shell = context.object
    state = shell.data.root_state_w[env_id].clone()
    if articulated_payload(context):
        masses = shell.root_physx_view.get_masses()[env_id].to(state)
        state[:3] = (shell.data.body_com_pos_w[env_id] * masses[:, None]).sum(0) / masses.sum()
        state[7:10] = (shell.data.body_com_lin_vel_w[env_id] * masses[:, None]).sum(0) / masses.sum()
        return state
    bodies = payload_bodies(context)
    fluid = getattr(getattr(context, "env", None), "fluid_payload", None)
    if len(bodies) > 1 or fluid is not None:
        mass, com, _ = payload_properties(context, env_id)
        rotation = matrix_from_quat(shell.data.root_quat_w[env_id].double())
        state[:3] += (rotation @ com).to(state)
        momentum = sum(body.root_physx_view.get_masses()[env_id, 0].to(state)
            * body.data.root_state_w[env_id, 7:10] for body in bodies)
        if fluid is not None:
            momentum += (fluid.particle_mass * fluid.state()["velocities"].sum(0)).to(state)
        state[7:10] = momentum / mass.to(state)
    return state


def translate_payload_parts(context, displacement, env_id=0):
    """Translate internal parts along with a collector override of the shell pose."""
    fluid = getattr(getattr(context, "env", None), "fluid_payload", None)
    if fluid is not None:
        fluid.translate(displacement)
    for body in payload_bodies(context)[1:]:
        pose = body.data.root_state_w[env_id, :7].clone()
        pose[:3] += displacement.to(pose)
        body.write_root_pose_to_sim(pose[None],
            env_ids=torch.tensor([env_id], device=pose.device, dtype=torch.long))
