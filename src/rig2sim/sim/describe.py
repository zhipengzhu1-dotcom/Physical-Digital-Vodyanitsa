"""Read back what Isaac Lab loads for an articulation: names, limits, gains, masses, inertia,
centres of mass and Colliders. For the D2 round trip and the comparison with the stock humanoid.

    python -m rig2sim.sim.describe --stock --out <description.json>   (the stock body)
    python -m rig2sim.sim.describe --usd <proxy.usda> --spec <spec.json> --out <description.json>

Masses, inertia, centres of mass, limits, gains and default joint positions come from the
simulator, and so do the Link origins, placed by the joint frames with every joint at zero. A
joint frame that disagrees with the authored Link poses shows up there. Colliders come from the
stage, which holds the zero pose.
"""

import argparse
from pathlib import Path
from typing import Any

from isaaclab.app import add_launcher_args

from rig2sim.core.description import (
    ArticulationDescription,
    DescribedCollider,
    DescribedDof,
    DescribedLink,
)
from rig2sim.core.proxy_spec import Box, Capsule, Collider, PhysicsProxySpec, Sphere
from rig2sim.sim.launch import simulation

UNLIMITED = 1e30
SHAPES = ("Capsule", "Sphere", "Cube")


def _moved(collider: Collider, by: tuple[float, float, float]) -> Collider:
    def move(point: tuple[float, float, float]) -> tuple[float, float, float]:
        return (point[0] + by[0], point[1] + by[1], point[2] + by[2])

    if isinstance(collider, Capsule):
        return collider.model_copy(
            update={"start": move(collider.start), "end": move(collider.end)}
        )
    return collider.model_copy(update={"center": move(collider.center)})


def stage_collider(prim: Any, world: Any) -> Collider:
    """The Collider a USD gprim describes, in the world. Its scale is in `world`; a capsule's
    ends sit at plus and minus half its height along its axis."""
    from pxr import Gf

    def point(local: tuple[float, float, float]) -> tuple[float, float, float]:
        return tuple(world.Transform(Gf.Vec3d(*local)))  # pyright: ignore[reportReturnType]

    scale = [world.GetRow3(i).GetLength() for i in range(3)]
    kind = prim.GetTypeName()
    if kind == "Sphere":
        return Sphere(center=point((0, 0, 0)), radius=prim.GetAttribute("radius").Get() * scale[0])
    if kind == "Cube":
        half = prim.GetAttribute("size").Get() / 2
        return Box(
            center=point((0, 0, 0)),
            half_extents=(half * scale[0], half * scale[1], half * scale[2]),
        )
    axis = "XYZ".index(prim.GetAttribute("axis").Get())
    end = [0.0, 0.0, 0.0]
    end[axis] = prim.GetAttribute("height").Get() / 2
    radius = prim.GetAttribute("radius").Get() * scale[(axis + 1) % 3]
    return Capsule(
        start=point((-end[0], -end[1], -end[2])), end=point((end[0], end[1], end[2])), radius=radius
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Describe what Isaac Lab loads for an articulation."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--stock", action="store_true", help="The stock humanoid.")
    source.add_argument("--usd", type=Path, help="A PhysicsProxy USD, with --spec.")
    parser.add_argument("--spec", type=Path, help="The PhysicsProxySpec the USD was written from.")
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.usd is not None and args.spec is None:
        parser.error("--usd needs --spec")

    from isaaclab_physx.physics import PhysxCfg

    with simulation(PhysxCfg(), args) as physics:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.utils import configclass, instantiate, replace
        from pxr import Usd, UsdGeom

        from rig2sim.sim.proxy_asset import proxy_articulation_cfg
        from rig2sim.sim.stock_body import STOCK_BODY_CFG

        if args.stock:
            robot_cfg, name = STOCK_BODY_CFG, "stock body (sim/stock_body.py)"
        else:
            spec = PhysicsProxySpec.model_validate_json(args.spec.read_text(encoding="utf-8"))
            robot_cfg, name = proxy_articulation_cfg(args.usd.resolve(), spec), str(args.usd)
        robot_cfg = replace(robot_cfg, prim_path="/World/envs/env_.*/Robot")

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = robot_cfg

        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=1 / 60, device=args.device, physics=physics)
        )
        scene = instantiate(SceneCfg(num_envs=1, env_spacing=2.0))
        stage = sim_utils.get_current_stage()
        root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        # The spawn turns the Robot prim into the rest pose. Read the stage in the Robot prim's
        # frame, where the USD authors the zero pose.
        to_robot = cache.GetLocalToWorldTransform(root).GetInverse()
        colliders: list[DescribedCollider] = []
        authored: dict[str, tuple[float, float, float]] = {}
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.HasAPI("PhysicsRigidBodyAPI"):
                authored[prim.GetName()] = tuple(
                    (cache.GetLocalToWorldTransform(prim) * to_robot).ExtractTranslation()
                )
            if prim.HasAPI("PhysicsCollisionAPI") and prim.GetTypeName() in SHAPES:
                body = prim
                while not body.HasAPI("PhysicsRigidBodyAPI"):
                    body = body.GetParent()
                world = cache.GetLocalToWorldTransform(prim) * to_robot
                offset = prim.GetAttribute("physxCollision:contactOffset")
                colliders.append(
                    DescribedCollider(
                        link=body.GetName(),
                        collider=stage_collider(prim, world),
                        contact_offset_m=offset.Get()
                        if offset and offset.HasAuthoredValue()
                        else None,
                    )
                )
        articulation = next(
            prim for prim in Usd.PrimRange(root) if prim.HasAPI("PhysicsArticulationRootAPI")
        )
        self_collisions = bool(
            articulation.GetAttribute("physxArticulation:enabledSelfCollisions").Get()
        )
        iterations = int(
            articulation.GetAttribute("physxArticulation:solverPositionIterationCount").Get()
        )
        sim.reset()
        robot = scene["robot"]
        # The zero pose: every joint at zero and the root Link with the world axes. The proxy
        # spawns its root turned into the rest pose.
        upright = robot.data.root_link_pose_w.torch.clone()
        upright[:, 3:7] = torch.tensor((0.0, 0.0, 0.0, 1.0), device=upright.device)
        robot.write_root_link_pose_to_sim_index(root_pose=upright)
        robot.write_joint_position_to_sim_index(
            position=torch.zeros_like(robot.data.joint_pos.torch)
        )
        scene.update(0.0)
        data = robot.data
        origins = data.body_link_pos_w.torch[0].tolist()
        # The stage and the simulator place the root Link a little differently. Move the
        # Colliders, read from the stage, by that much, so every position shares one frame.
        root_link = data.body_names[0]
        shift = tuple(o - a for o, a in zip(origins[0], authored[root_link], strict=True))
        colliders = [
            entry.model_copy(update={"collider": _moved(entry.collider, shift)})
            for entry in colliders
        ]
        masses = data.body_mass.torch[0].tolist()
        inertias = data.body_inertia.torch[0].tolist()
        centres = data.body_com_pos_b.torch[0].tolist()
        limits = data.joint_pos_limits.torch[0].tolist()
        stiffness = data.joint_stiffness.torch[0].tolist()
        damping = data.joint_damping.torch[0].tolist()
        armature = data.joint_armature.torch[0].tolist()
        efforts = data.joint_effort_limits.torch[0].tolist()
        rests = data.default_joint_pos.torch[0].tolist()
        description = ArticulationDescription(
            source=name,
            self_collisions=self_collisions,
            root_link=root_link,
            solver_position_iterations=iterations,
            links=tuple(
                DescribedLink(
                    name=body,
                    mass=masses[index],
                    inertia=tuple(inertias[index]),
                    origin=tuple(origins[index]),
                    center_of_mass=tuple(centres[index]),
                )
                for index, body in enumerate(data.body_names)
            ),
            dofs=tuple(
                DescribedDof(
                    name=joint,
                    lower=limits[index][0],
                    upper=limits[index][1],
                    stiffness=stiffness[index],
                    damping=damping[index],
                    armature=armature[index],
                    effort_limit=None if efforts[index] >= UNLIMITED else efforts[index],
                    rest=rests[index],
                )
                for index, joint in enumerate(data.joint_names)
            ),
            colliders=tuple(colliders),
        )
        args.out.write_text(description.model_dump_json(indent=1), encoding="utf-8")
        print(f"[describe] {name}: {len(description.links)} Links, {len(description.dofs)} DOFs")


if __name__ == "__main__":
    main()
