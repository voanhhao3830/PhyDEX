"""Author a sealed square tube with a freely sliding internal ballast."""
from pathlib import Path

SIZE = (0.04, 0.04, 0.14)
SHELL_MASS = 0.1
SLIDER_MASS = 0.2
TRAVEL = 0.06


def create_asset(path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema, UsdShade, Sdf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/SlidingTube")
    stage.SetDefaultPrim(root.GetPrim())

    # Bind a real RTX glass shader; displayOpacity alone is only a viewport hint.
    glass = UsdShade.Material.Define(stage, "/SlidingTube/Looks/ClearShell")
    shader = UsdShade.Shader.Define(stage, str(glass.GetPath()) + "/Glass")
    shader.CreateImplementationSourceAttr("sourceAsset")
    shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.96, .99, 1.))
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.15)
    shader.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(.1)
    shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(.02)
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
    output = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    glass.CreateSurfaceOutput("mdl").ConnectToSource(output)
    glass.CreateVolumeOutput("mdl").ConnectToSource(output)
    # Portable fallback for viewers without the NVIDIA MDL renderer.
    preview = UsdShade.Shader.Define(stage, str(glass.GetPath()) + "/Preview")
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.65, .9, .95))
    preview.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(.15)
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.05)
    glass.CreateSurfaceOutput().ConnectToSource(preview.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    def body(name, mass, offset):
        prim = UsdGeom.Xform.Define(stage, f"/SlidingTube/{name}")
        prim.AddTranslateOp().Set(Gf.Vec3d(0, 0, offset))
        UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
        UsdPhysics.MassAPI.Apply(prim.GetPrim()).CreateMassAttr(mass)
        api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim.GetPrim())
        api.CreateSolverPositionIterationCountAttr(32)
        api.CreateSolverVelocityIterationCountAttr(8)
        api.CreateEnableCCDAttr(True)
        api.CreateLinearDampingAttr(0.0005)
        api.CreateAngularDampingAttr(0.0005)
        api.CreateSleepThresholdAttr(0.0)
        return prim.GetPrim()

    def cube(parent, name, size, pos, color, opacity=1.):
        mesh = UsdGeom.Cube.Define(stage, f"{parent.GetPath()}/{name}")
        mesh.CreateSizeAttr(1.)
        mesh.AddTranslateOp().Set(Gf.Vec3d(*pos))
        mesh.AddScaleOp().Set(Gf.Vec3d(*size))
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        mesh.CreateDisplayOpacityAttr([opacity])
        if parent.GetName() == "Shell":
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(glass)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        api = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        api.CreateContactOffsetAttr(.001)
        api.CreateRestOffsetAttr(0.)

    shell = body("Shell", SHELL_MASS, 0.)
    PhysxSchema.PhysxContactReportAPI.Apply(shell).CreateThresholdAttr(0.)
    # Four walls plus two caps form a genuinely hollow, closed shell. The
    # transparent walls and caps reveal the opaque orange ballast from every side.
    for sign, label in ((-1, "minus"), (1, "plus")):
        cube(shell, "side_x_"+label, (.004, .04, .128), (sign*.018, 0, 0), (.65, .9, .95), .15)
        cube(shell, "window_y_"+label, (.032, .004, .128), (0, sign*.018, 0), (.65, .9, .95), .15)
        cube(shell, "cap_"+label, (.04, .04, .006), (0, 0, sign*.067), (.65, .9, .95), .15)
    # Fine visual edge marks keep the clear casing readable against plain scenes.
    # They have no collision or mass API; the six original cubes define physics.
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        for a in (-1, 1):
            for b in (-1, 1):
                size = [.0006] * 3
                size[axis] = SIZE[axis]
                pos = [0., 0., 0.]
                pos[others[0]] = a * (SIZE[others[0]] / 2 - .0003)
                pos[others[1]] = b * (SIZE[others[1]] / 2 - .0003)
                edge = UsdGeom.Cube.Define(stage, f"/SlidingTube/Shell/edge_{axis}_{a+1}_{b+1}")
                edge.CreateSizeAttr(1.)
                edge.AddTranslateOp().Set(Gf.Vec3d(*pos))
                edge.AddScaleOp().Set(Gf.Vec3d(*size))
                edge.CreateDisplayColorAttr([Gf.Vec3f(.05, .55, .65)])
    slider = body("Slider", SLIDER_MASS, -TRAVEL/2)
    cube(slider, "ballast", (.028, .028, .06), (0, 0, 0), (1., .25, .025))
    joint = UsdPhysics.PrismaticJoint.Define(stage, "/SlidingTube/Slide")
    joint.CreateBody0Rel().SetTargets([shell.GetPath()])
    joint.CreateBody1Rel().SetTargets([slider.GetPath()])
    joint.CreateAxisAttr("Z")
    joint.CreateLocalPos0Attr(Gf.Vec3f(0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateLocalRot0Attr(Gf.Quatf(1))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    joint.CreateLowerLimitAttr(-TRAVEL/2)
    joint.CreateUpperLimitAttr(TRAVEL/2)
    joint.CreateCollisionEnabledAttr(False)
    # No drive, spring, or scripted motion: gravity and inertia move the weight.
    stage.GetRootLayer().Save()
    return path
