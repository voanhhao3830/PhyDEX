"""Transparent sealed container with actual PhysX PBD water (SI units)."""
from pathlib import Path

SIZE = (.04, .04, .14)
SHELL_MASS = .1
SPACING = .0032
DENSITY = 1000.
PARTICLE_MASS = DENSITY * SPACING**3
GRID = (9, 9, 19)
WATER_MASS = PARTICLE_MASS * GRID[0] * GRID[1] * GRID[2]


def initial_points():
    return [((i-4)*SPACING, (j-4)*SPACING, -.060 + k*SPACING)
            for i in range(GRID[0]) for j in range(GRID[1]) for k in range(GRID[2])]


def create_asset(path):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, PhysxSchema
    from omni.physx.scripts import particleUtils, physicsUtils
    from ExtrinsicDexterity.suites.dynamic_mass_object.static_destination.throw_sliding_mass.asset import create_asset as create_shell
    path = Path(path)
    create_shell(path)
    stage = Usd.Stage.Open(str(path))
    root = '/SlidingTube'
    stage.RemovePrim(root+'/Slider')
    stage.RemovePrim(root+'/Slide')
    system_path = root+'/WaterSystem'
    system = particleUtils.add_physx_particle_system(stage, system_path,
        contact_offset=.0018, rest_offset=.0016,
        particle_contact_offset=SPACING/(2*.99*.6),
        solid_rest_offset=SPACING/2, fluid_rest_offset=SPACING/2,
        enable_ccd=True, solver_position_iterations=16,
        max_velocity=20., max_neighborhood=96, non_particle_collision_enabled=True)
    material = UsdShade.Material.Define(stage, root+'/Looks/Water')
    shader = UsdShade.Shader.Define(stage, str(material.GetPath())+'/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.015, .25, .65))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.08)
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput('surface', Sdf.ValueTypeNames.Token))
    particleUtils.AddPBDMaterialWater(material.GetPrim())
    physicsUtils.add_physics_material_to_prim(stage, system.GetPrim(), material.GetPath())
    UsdShade.MaterialBindingAPI.Apply(system.GetPrim()).Bind(material)
    positions = [Gf.Vec3f(*v) for v in initial_points()]
    points = particleUtils.add_physx_particleset_points(stage, root+'/Water', positions,
        [Gf.Vec3f(0)]*len(positions), [SPACING]*len(positions), system_path,
        self_collision=True, fluid=True, particle_group=0,
        particle_mass=PARTICLE_MASS, density=0.)
    points.CreateDisplayColorAttr([Gf.Vec3f(.015, .25, .65)])
    UsdShade.MaterialBindingAPI.Apply(points.GetPrim()).Bind(material)
    # Keep particle positions unsmoothed for exact per-step state readback.
    # Isosurface mesh smoothing below affects rendering only.
    particleUtils.add_physx_particle_isosurface(stage, system_path,
        enabled=True, grid_spacing=SPACING/2, surface_distance=SPACING*.9,
        max_vertices=100000, max_triangles=200000, max_subgrids=2048,
        num_mesh_smoothing_passes=2)
    stage.GetRootLayer().Save()
    return path
