"""Author the rigid practice dart; local +Z points toward its tip."""
from pathlib import Path

SIZE = (.05, .05, .24)
MASS = .06
INERTIA = (.00015, .00015, .000004)


def create_asset(path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
    stage = Usd.Stage.CreateNew(str(Path(path)))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/Dart")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(MASS)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*INERTIA))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
    api = PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim())
    api.CreateEnableCCDAttr(True)
    api.CreateEnableGyroscopicForcesAttr(True)
    api.CreateSolverPositionIterationCountAttr(32)
    api.CreateSolverVelocityIterationCountAttr(8)
    api.CreateLinearDampingAttr(0.)
    api.CreateAngularDampingAttr(0.)
    api.CreateSleepThresholdAttr(0.)
    PhysxSchema.PhysxContactReportAPI.Apply(root.GetPrim()).CreateThresholdAttr(0.)

    def finish(shape, z, color):
        shape.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        col = PhysxSchema.PhysxCollisionAPI.Apply(shape.GetPrim())
        col.CreateContactOffsetAttr(.0005)
        col.CreateRestOffsetAttr(0.)
    shaft = UsdGeom.Cylinder.Define(stage, "/Dart/Shaft")
    shaft.CreateRadiusAttr(.004)
    shaft.CreateHeightAttr(.21)
    finish(shaft, -.015, (.25, .25, .28))
    # Opposing flat grip faces resist rolling as the Robotiq fingers open.
    barrel = UsdGeom.Cube.Define(stage, "/Dart/GripBarrel")
    barrel.CreateSizeAttr(1.)
    finish(barrel, 0., (.95, .50, .05))
    barrel.AddScaleOp().Set(Gf.Vec3d(.024, .024, .10))
    tip = UsdGeom.Cone.Define(stage, "/Dart/Tip")
    tip.CreateRadiusAttr(.007)
    tip.CreateHeightAttr(.04)
    finish(tip, .10, (.75, .78, .80))
    for i, dims in enumerate(((.05, .002, .035), (.002, .05, .035))):
        fin = UsdGeom.Cube.Define(stage, f"/Dart/Fin{i}")
        fin.CreateSizeAttr(1.)
        finish(fin, -.095, (.8, .04, .025))
        fin.AddScaleOp().Set(Gf.Vec3d(*dims))
    stage.GetRootLayer().Save()
