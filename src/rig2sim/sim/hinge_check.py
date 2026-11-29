"""Check A: does a knee and an elbow move when commanded? In zero gravity, every joint holds its
rest value; at the start the right knee is commanded to +60 deg and the right elbow to -60 deg,
and both are recorded for HOLD_S. A drive PhysX never reads leaves its joint where it was.

    python -m rig2sim.sim.hinge_check --stock plain --out <result.json>
    python -m rig2sim.sim.hinge_check --usd <proxy.usda> --spec <spec.json> --out <result.json>
"""

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import add_launcher_args

from rig2sim.core.proxy_spec import PhysicsProxySpec
from rig2sim.sim.launch import simulation

COMMANDS_DEG = {"right_knee": 60.0, "right_elbow": -60.0}
HOLD_S = 2.0
DT_S = 1 / 60
REPORT_AT_S = (0.1, 0.25, 0.5, 1.0, 2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Command a knee and an elbow in zero gravity.")
    robot = parser.add_mutually_exclusive_group(required=True)
    robot.add_argument("--usd", type=Path)
    robot.add_argument("--stock", choices=("plain", "driven"))
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()

    from isaaclab_physx.physics import PhysxCfg

    with simulation(PhysxCfg(), args) as physics:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.utils import configclass, instantiate, replace
        from isaaclab_assets import HUMANOID_28_CFG

        from rig2sim.sim.proxy_asset import proxy_articulation_cfg
        from rig2sim.sim.stock import DRIVEN_HUMANOID_28_CFG

        if args.usd is not None:
            spec = PhysicsProxySpec.model_validate_json(args.spec.read_text(encoding="utf-8"))
            cfg, name = proxy_articulation_cfg(args.usd.resolve(), spec), "PhysicsProxy"
        elif args.stock == "driven":
            cfg, name = DRIVEN_HUMANOID_28_CFG, "stock humanoid, knee and elbow drives set"
        else:
            cfg, name = HUMANOID_28_CFG, "stock humanoid"

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = replace(cfg, prim_path="/World/envs/env_.*/Robot")

        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=DT_S, device=args.device, gravity=(0.0, 0.0, 0.0), physics=physics
            )
        )
        scene = instantiate(SceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()
        robot = scene["robot"]
        joints = list(robot.data.joint_names)
        rest = robot.data.default_joint_pos.torch.clone()
        robot.write_joint_position_to_sim_index(position=rest)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(rest))
        target = rest.clone()
        for joint, degrees in COMMANDS_DEG.items():
            target[:, joints.index(joint)] = math.radians(degrees)
        stiffness = robot.data.joint_stiffness.torch[0]
        damping = robot.data.joint_damping.torch[0]
        trace: dict[str, list[float]] = {joint: [] for joint in COMMANDS_DEG}
        for _ in range(round(HOLD_S / DT_S)):
            robot.actuators.target_command.set_position_index(value=target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(DT_S)
            for joint in COMMANDS_DEG:
                trace[joint].append(
                    math.degrees(float(robot.data.joint_pos.torch[0, joints.index(joint)]))
                )
        result = {
            "robot": name,
            "commands_deg": COMMANDS_DEG,
            "joints": {
                joint: {
                    "stiffness_n_m_per_rad": float(stiffness[joints.index(joint)]),
                    "damping_n_m_s_per_rad": float(damping[joints.index(joint)]),
                    "start_deg": math.degrees(float(rest[0, joints.index(joint)])),
                    "at_s": {f"{t:g}": trace[joint][round(t / DT_S) - 1] for t in REPORT_AT_S},
                }
                for joint in COMMANDS_DEG
            },
        }
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"[hinge_check] {json.dumps(result)}")


if __name__ == "__main__":
    main()
