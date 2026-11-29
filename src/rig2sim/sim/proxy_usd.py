"""Write a PhysicsProxySpec as a USD articulation, authoring UsdPhysics directly (D2).

Runs with the Isaac Lab interpreter's packages, for pxr. It does not start the simulator:

    python -m rig2sim.sim.proxy_usd --spec build/proxy/spec.json --out build/proxy/proxy.usda

The layout follows the stock humanoid's USD: one prim per Link with its Collider below it, and
the joints under `joints`. The articulation root sits on the spec's articulation root Link, so
PhysX simulates that Link as the floating base. On the stock humanoid PhysX picks the torso.
Spherical joints are D6 joints with three rotational DOFs named through `mjcf:rot<axis>:name`,
as the stock humanoid names them. Revolute drives use the `angular` instance, which PhysX
reads. PhysX ignores the stock humanoid's `X` instance.
"""

import argparse
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from rig2sim.core import geometry as g
from rig2sim.core.proxy_spec import Box, Capsule, Collider, Link, PhysicsProxySpec, Sphere
from rig2sim.core.units import usd_from_angular_gain, usd_from_radians

ROOT = "proxy"
LOCKED_LOW, LOCKED_HIGH = 1.0, -1.0
"""A UsdPhysics limit with low above high locks the axis."""


def write_usd(spec: PhysicsProxySpec, out: Path) -> None:
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    top = UsdGeom.Xform.Define(stage, f"/{ROOT}").GetPrim()
    stage.SetDefaultPrim(top)
    top.SetCustomDataByKey("rig2sim:spec_hash", spec.spec_hash())
    for link in spec.links:
        _write_link(stage, link, spec.contact_offset_m)
    root = stage.GetPrimAtPath(f"/{ROOT}/{spec.articulation_root}")
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.AddAppliedSchema("PhysxArticulationAPI")
    root.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(
        spec.self_collisions
    )
    root.CreateAttribute(
        "physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int
    ).Set(spec.solver_position_iterations)
    UsdGeom.Scope.Define(stage, f"/{ROOT}/joints")
    links = {link.name: link for link in spec.links}
    for link in spec.links:
        if link.joint is not None and link.parent is not None:
            _write_joint(stage, link, links[link.parent])
    stage.GetRootLayer().Save()


def _write_link(stage: Usd.Stage, link: Link, contact_offset: float) -> None:
    body = UsdGeom.Xform.Define(stage, f"/{ROOT}/{link.name}")
    body.AddTranslateOp().Set(Gf.Vec3d(*link.origin))
    prim = body.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(link.mass)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*link.center_of_mass))
    moments, axes = np.linalg.eigh(np.array(link.inertia.matrix()))
    if np.linalg.det(axes) < 0:
        axes[:, 0] = -axes[:, 0]
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(m) for m in moments)))
    rotation = Gf.Matrix3d(*(float(v) for v in axes.T.flatten())).ExtractRotation().GetQuat()
    mass.CreatePrincipalAxesAttr(Gf.Quatf(rotation))
    _write_collider(stage, f"/{ROOT}/{link.name}/collider", link.collider, contact_offset)


def _write_collider(stage: Usd.Stage, path: str, collider: Collider, contact_offset: float) -> None:
    if isinstance(collider, Sphere):
        shape = UsdGeom.Sphere.Define(stage, path)
        shape.CreateRadiusAttr(collider.radius)
        shape.AddTranslateOp().Set(Gf.Vec3d(*collider.center))
    elif isinstance(collider, Box):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(2.0)
        shape.AddTranslateOp().Set(Gf.Vec3d(*collider.center))
        shape.AddScaleOp().Set(Gf.Vec3f(*collider.half_extents))
    else:
        shape = _capsule(stage, path, collider)
    prim = shape.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(
        contact_offset
    )
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)


def _capsule(stage: Usd.Stage, path: str, capsule: Capsule) -> UsdGeom.Capsule:
    """A UsdGeom capsule lies along its own z axis; turn z onto the segment."""
    shape = UsdGeom.Capsule.Define(stage, path)
    shape.CreateAxisAttr(UsdGeom.Tokens.z)
    shape.CreateRadiusAttr(capsule.radius)
    along = g.sub(capsule.end, capsule.start)
    length = g.norm(along)
    shape.CreateHeightAttr(length)
    shape.AddTranslateOp().Set(Gf.Vec3d(*g.scale(g.add(capsule.start, capsule.end), 0.5)))
    if length > 0:
        turn = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*g.unit(along))).GetQuat()
        shape.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(turn))
    return shape


def _write_joint(stage: Usd.Stage, link: Link, parent: Link) -> None:
    assert link.joint is not None
    path = f"/{ROOT}/joints/{link.joint.name}"
    kind = link.joint.kind
    if kind == "fixed":
        joint: UsdPhysics.Joint = UsdPhysics.FixedJoint.Define(stage, path)
        frame = Gf.Quatf(1, 0, 0, 0)
    elif kind == "revolute":
        (dof,) = link.joint.dofs
        revolute = UsdPhysics.RevoluteJoint.Define(stage, path)
        revolute.CreateAxisAttr(UsdPhysics.Tokens.x)
        revolute.CreateLowerLimitAttr(usd_from_radians(dof.lower))
        revolute.CreateUpperLimitAttr(usd_from_radians(dof.upper))
        joint = revolute
        # The joint frame's x axis is the DOF axis, in both bodies, since their frames align.
        frame = Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*dof.axis)).GetQuat())
        _drive(joint.GetPrim(), "angular", dof.stiffness, dof.damping, dof.effort_limit)
        _armature(joint.GetPrim(), dof.armature)
    else:
        joint = UsdPhysics.Joint.Define(stage, path)
        frame = Gf.Quatf(1, 0, 0, 0)
        prim = joint.GetPrim()
        for axis in ("transX", "transY", "transZ"):
            limit = UsdPhysics.LimitAPI.Apply(prim, axis)
            limit.CreateLowAttr(LOCKED_LOW)
            limit.CreateHighAttr(LOCKED_HIGH)
        for axis, dof in zip(("rotX", "rotY", "rotZ"), link.joint.dofs, strict=True):
            limit = UsdPhysics.LimitAPI.Apply(prim, axis)
            limit.CreateLowAttr(usd_from_radians(dof.lower))
            limit.CreateHighAttr(usd_from_radians(dof.upper))
            _drive(prim, axis, dof.stiffness, dof.damping, dof.effort_limit)
            prim.CreateAttribute(f"mjcf:{axis}:name", Sdf.ValueTypeNames.Token, custom=True).Set(
                dof.name
            )
        _armature(prim, link.joint.dofs[0].armature)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(f"/{ROOT}/{parent.name}")])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(f"/{ROOT}/{link.name}")])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*g.sub(link.origin, parent.origin)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot0Attr(frame)
    joint.CreateLocalRot1Attr(frame)


def _drive(
    prim: Usd.Prim, instance: str, stiffness: float, damping: float, effort: float | None
) -> None:
    drive = UsdPhysics.DriveAPI.Apply(prim, instance)
    drive.CreateTypeAttr(UsdPhysics.Tokens.force)
    drive.CreateStiffnessAttr(usd_from_angular_gain(stiffness))
    drive.CreateDampingAttr(usd_from_angular_gain(damping))
    drive.CreateMaxForceAttr(math.inf if effort is None else effort)


def _armature(prim: Usd.Prim, armature: float) -> None:
    prim.AddAppliedSchema("PhysxJointAPI")
    prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(armature)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a PhysicsProxySpec as a USD articulation.")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = PhysicsProxySpec.model_validate_json(args.spec.read_text(encoding="utf-8"))
    args.out.unlink(missing_ok=True)
    write_usd(spec, args.out)
    print(f"[proxy_usd] {args.out}: {len(spec.links)} Links, spec {spec.spec_hash()[:12]}")


if __name__ == "__main__":
    main()
