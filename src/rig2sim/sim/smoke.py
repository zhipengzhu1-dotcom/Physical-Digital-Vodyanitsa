"""SmokeTest: run one phase of the check on an articulation and measure it. The phases, env
count, length and starting states are in core/smoke.py, the limits in core/thresholds.py.

Runs inside Isaac Lab, one process per phase, since the phases differ in gravity and drives:

    python -m rig2sim.sim.smoke --usd <proxy.usda> --spec <spec.json> --phase Drop \
        --seed <seed> --out <result.json>
    python -m rig2sim.sim.smoke --stock body --phase RandomAction --seed 1 --envs 4096 \
        --position-iterations 8 --contact-offset 0.05 --out <result.json>

`--stock plain` is the stock humanoid as Isaac Lab ships it; `--stock body` is the stock body of
the task this repo owns, its knee and elbow drives authored, the published gains and gear limits
(sim/stock_body.py). Without `--position-iterations` or `--contact-offset` the robot keeps its own.

Penetration comes from PhysX: the separations of the contacts it reports for every Link, with
each other and with the ground. Each contact's depth is also taken over the full thickness of the
thinner of its two Links' Colliders, the ground having none, which shows a Collider passing
through. Each contact's approach speed is its two bodies' relative velocity along the contact
normal two steps before the step that reports it, the ground counting as still. `--scatter` writes
every contact deeper than SCATTER_FLOOR_M as depth and approach speed.

Limit overshoot is how far each DOF's position goes past its limit, without the rotation-vector
flip. PhysX reports a 3-DOF joint's positions as a rotation vector no longer than 180 deg, so a
joint turned to 185 deg reads as 175 deg the other way, and its coordinates jump. Each step takes
the form of the rotation vector closest to the last step's (adding or taking away a full turn
along its axis), so the coordinates move on continuously and a joint 5 deg past a 180 deg limit
reads 5 deg past it. Every joint-step spent in a form other than PhysX's is counted.

RandomAction's actions come from the stock AMP agent's policy network as skrl builds it before any
training, seeded with the phase's seed: its observations are the task's (sim/amp_env.py), scaled
by an untrained RunningStandardScaler, and its actions go through the task's action mapping
(sim/action_mapping.py).

Every result carries the SmokeTest code hash of this file and core/smoke.py as they run
(core/smoke.py smoke_code_hash).
"""

import argparse
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

from isaaclab.app import add_launcher_args

import rig2sim.core.smoke
from rig2sim.core.proxy_spec import PhysicsProxySpec
from rig2sim.core.smoke import (
    DROP_LOWEST_ORIGIN_M,
    DROP_MAX_TILT_RAD,
    MEASURED_PHASES,
    PHASES,
    SETTLE_WINDOW_STEPS,
    SMOKE_DT_S,
    SMOKE_ENVS,
    SMOKE_STEPS,
    TARGET_INTERVAL_STEPS,
    ZERO_G_LOWEST_ORIGIN_M,
    SmokePhaseResult,
    smoke_code_hash,
)
from rig2sim.sim.launch import simulation

AGENT_CFG = "skrl_dance_amp_cfg.yaml"
"""The stock dance task's skrl agent config, in isaaclab_tasks.contrib.humanoid_amp.agents."""
KEY_BODIES = ("right_hand", "left_hand", "right_foot", "left_foot")
REFERENCE_BODY = "torso"
"""What the task's observation reads (sim/amp_env.py, sim/amp_env_cfg.py)."""

CONTACTS_PER_LINK = 16
"""Room in PhysX's contact buffer for each Link of each env."""
SCATTER_FLOOR_M = 0.005
PHYSX_BUFFERS = {
    "gpu_found_lost_pairs_capacity": 2**23,
    "gpu_total_aggregate_pairs_capacity": 2**23,
}
"""PhysX's GPU buffers as the stock dance task sizes them."""


def main() -> None:
    code_hash = smoke_code_hash(Path(rig2sim.core.smoke.__file__), Path(__file__))
    parser = argparse.ArgumentParser(description="Run one SmokeTest phase on an articulation.")
    robot = parser.add_mutually_exclusive_group(required=True)
    robot.add_argument("--usd", type=Path, help="A PhysicsProxy USD, with --spec.")
    robot.add_argument("--stock", choices=("plain", "body"), help="The stock humanoid.")
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--phase", choices=PHASES + MEASURED_PHASES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--envs", type=int, default=SMOKE_ENVS)
    parser.add_argument("--position-iterations", type=int)
    parser.add_argument("--contact-offset", type=float, help="Metres, on every Collider.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scatter", type=Path, help="JSON file for the deep contacts.")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.usd is not None and args.spec is None:
        parser.error("--usd needs --spec")
    spec = (
        None
        if args.spec is None
        else PhysicsProxySpec.model_validate_json(args.spec.read_text(encoding="utf-8"))
    )

    from isaaclab_physx.physics import PhysxCfg

    with simulation(PhysxCfg(**PHYSX_BUFFERS), args) as physics:
        result, scatter = run_phase(args, physics, spec, code_hash)
        args.out.write_text(result.model_dump_json(indent=1) + "\n", encoding="utf-8")
        if args.scatter is not None:
            args.scatter.write_text(json.dumps(scatter), encoding="utf-8")
        print(f"[smoke] {result.model_dump_json()}")


def _articulation(args: argparse.Namespace, spec: PhysicsProxySpec | None) -> tuple[object, str]:
    from isaaclab.utils import replace
    from isaaclab_assets import HUMANOID_28_CFG
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg

    from rig2sim.sim.proxy_asset import proxy_articulation_cfg
    from rig2sim.sim.stock_body import STOCK_BODY_CFG

    if spec is not None:
        cfg, name = proxy_articulation_cfg(args.usd.resolve(), spec), "PhysicsProxy"
    elif args.stock == "body":
        cfg, name = STOCK_BODY_CFG, "stock body: knee and elbow drives, published gains, gears"
    else:
        cfg, name = HUMANOID_28_CFG, "stock humanoid"
    spawn = replace(cfg.spawn, activate_contact_sensors=True)
    if args.position_iterations is not None:
        spawn = replace(
            spawn,
            articulation_props=[
                replace(props, solver_position_iteration_count=args.position_iterations)
                if isinstance(props, PhysxArticulationCfg)
                else props
                for props in spawn.articulation_props
            ],
        )
    return replace(cfg, spawn=spawn, prim_path="/World/envs/env_.*/Robot"), name


def _set_offsets(robot: object, contact_offset: float) -> None:
    """Every Collider's contact offset, and a rest offset of 0 as the PhysicsProxy's spawn sets,
    through PhysX's view. A spawn setting does not reach the stock humanoid's instanced Colliders:
    asked for 5 cm, they kept their 5.45 mm (build/sim/20261130T052803Z/stock-Drop.json)."""
    import torch
    import warp as wp

    view = robot.root_view  # pyright: ignore[reportAttributeAccessIssue]
    contact = wp.to_torch(view.get_contact_offsets())
    rest = wp.to_torch(view.get_rest_offsets())
    envs = wp.from_torch(torch.arange(contact.shape[0], dtype=torch.int32), dtype=wp.int32)
    view.set_contact_offsets(wp.from_torch(torch.full_like(contact, contact_offset)), envs)
    view.set_rest_offsets(wp.from_torch(torch.zeros_like(rest)), envs)


def run_phase(
    args: argparse.Namespace, physics: object, spec: PhysicsProxySpec | None, code_hash: str
) -> tuple[SmokePhaseResult, list[list[float]]]:
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    import warp as wp
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass, instantiate
    from isaaclab.utils.math import quat_mul
    from isaaclab_physx.physics import PhysxManager
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg
    from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

    from rig2sim.sim.action_mapping import rotation_vector_triplets

    zero_g = args.phase == "ZeroGHold"
    robot_cfg, robot_name = _articulation(args, spec)

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        # The stock humanoid task's ground.
        ground = AssetBaseCfg(
            prim_path="/World/ground",
            collision_group=-1,
            spawn=sim_utils.GroundPlaneCfg(
                physics_material=PhysxRigidBodyMaterialCfg(
                    static_friction=1.0, dynamic_friction=1.0, restitution=0.0
                )
            ),
        )
        robot = robot_cfg

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=SMOKE_DT_S,
            device=args.device,
            gravity=(0.0, 0.0, 0.0) if zero_g else (0.0, 0.0, -9.81),
            physics=physics,
        )
    )
    scene = instantiate(SceneCfg(num_envs=args.envs, env_spacing=3.0))
    sim.reset()
    robot = scene["robot"]
    if args.contact_offset is not None:
        _set_offsets(robot, args.contact_offset)
    device = robot.data.joint_pos.torch.device
    count = scene.num_envs

    def as_torch(array: object) -> torch.Tensor:
        return wp.to_torch(array) if isinstance(array, wp.array) else torch.as_tensor(array)

    def finite(values: torch.Tensor) -> torch.Tensor:
        """Peaks are taken over finite values; `non_finite` reports the rest."""
        return torch.where(torch.isfinite(values), values, torch.zeros_like(values))

    rest = robot.data.default_joint_pos.torch.clone()
    pose = robot.data.default_root_pose.torch.clone()
    pose[:, :3] += scene.env_origins
    robot.write_root_link_pose_to_sim_index(root_pose=pose)
    robot.write_joint_position_to_sim_index(position=rest)
    PhysxManager.update_kinematics()
    lowest = robot.data.body_link_pos_w.torch[..., 2].min(dim=1).values - scene.env_origins[:, 2]
    pose[:, 2] += (ZERO_G_LOWEST_ORIGIN_M if zero_g else DROP_LOWEST_ORIGIN_M) - lowest
    generator = torch.Generator(device=device).manual_seed(args.seed)
    if not zero_g:
        heading = 2 * math.pi * torch.rand(count, generator=generator, device=device)
        tilt = DROP_MAX_TILT_RAD * torch.rand(count, generator=generator, device=device)
        half = tilt / 2
        # XYZW: a turn by `tilt` about the horizontal axis at `heading`, after the rest pose.
        turn = torch.stack(
            [
                torch.cos(heading) * torch.sin(half),
                torch.sin(heading) * torch.sin(half),
                torch.zeros_like(half),
                torch.cos(half),
            ],
            dim=-1,
        )
        pose[:, 3:7] = quat_mul(turn, pose[:, 3:7])
    robot.write_root_link_pose_to_sim_index(root_pose=pose)
    robot.write_root_com_velocity_to_sim_index(root_velocity=torch.zeros(count, 6, device=device))
    robot.write_joint_position_to_sim_index(position=rest)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(rest))
    if args.phase == "LimpDrop":
        robot.write_joint_stiffness_to_sim_index(stiffness=0.0)
        robot.write_joint_damping_to_sim_index(damping=0.0)
    robot.actuators.target_command.set_position_index(value=rest)
    scene.write_data_to_sim()

    links = list(robot.data.body_names)
    capacity = CONTACTS_PER_LINK * len(links) * count
    contact_view = PhysxManager.get_physics_sim_view().create_rigid_contact_view(
        [f"/World/envs/env_*/Robot/{name}" for name in links],
        filter_patterns=[],
        max_contact_data_count=capacity,
    )

    def flat_body(path: str) -> int:
        """The flat index env * Links + Link of the Link at a prim path."""
        return int(path.split("/env_")[1].split("/")[0]) * len(links) + links.index(
            path.rsplit("/", 1)[-1]
        )

    ground = count * len(links)
    sensor_body = torch.tensor(
        [flat_body(path) for path in contact_view.sensor_paths], device=device
    )
    known_ids = np.zeros(0, dtype=np.uint64)
    known_bodies = np.zeros(0, dtype=np.int64)

    def bodies_of(ids: np.ndarray) -> torch.Tensor:
        """The flat body index of each other actor PhysX names by id; `ground` for anything
        that is not a Link of an env."""
        nonlocal known_ids, known_bodies
        new = np.setdiff1d(np.unique(ids), known_ids)
        if len(new):
            paths = contact_view.get_other_actor_paths_from_ids(
                wp.array(new, dtype=wp.uint64, device="cpu")
            )
            found = np.array(
                [flat_body(path) if "/Robot/" in path else ground for path in paths],
                dtype=np.int64,
            )
            known_ids = np.concatenate([known_ids, new])
            known_bodies = np.concatenate([known_bodies, found])
            order = np.argsort(known_ids)
            known_ids, known_bodies = known_ids[order], known_bodies[order]
        return torch.from_numpy(known_bodies[np.searchsorted(known_ids, ids)]).to(device)

    iterations = next(
        props.solver_position_iteration_count
        for props in robot_cfg.spawn.articulation_props  # pyright: ignore[reportAttributeAccessIssue]
        if isinstance(props, PhysxArticulationCfg)
    )
    offsets = as_torch(robot.root_view.get_contact_offsets())
    limits = robot.data.joint_pos_limits.torch
    low, high = limits[..., 0], limits[..., 1]
    act = _initial_policy(args.seed, robot, device) if args.phase == "RandomAction" else None
    triplets = rotation_vector_triplets(robot.data.joint_names)
    unwrapped = rest.clone().double()
    flips = 0

    def without_flip(position: torch.Tensor) -> torch.Tensor:
        """Each 3-DOF joint's rotation vector in the form closest to the last step's."""
        nonlocal unwrapped, flips
        out = position.clone()
        for dofs in triplets:
            vector = position[:, dofs]
            turn = 2 * math.pi * vector / vector.norm(dim=1, keepdim=True).clamp(min=1e-9)
            forms = torch.stack([vector, vector - turn, vector + turn])
            nearest = (forms - unwrapped[:, dofs]).norm(dim=-1).argmin(dim=0)
            out[:, dofs] = forms[nearest, torch.arange(len(vector), device=vector.device)]
            flips += int((nearest != 0).sum())
        unwrapped = out
        return out

    targets = rest.clone()
    non_finite = False
    max_speed = max_drift = deepest = largest_share = 0.0
    thickness_by_link = _thickness_by_link()
    thickness = torch.tensor(
        [thickness_by_link[name] for name in links] * count + [math.inf],
        device=device,
        dtype=torch.float64,
    )
    """By flat body index, the ground last, with no thickness."""
    overshoot_by_dof = torch.zeros(limits.shape[1], device=device, dtype=torch.float64)
    speed_by_link = torch.zeros(len(links), device=device, dtype=torch.float64)
    contacts = busiest = 0
    physics_wall = 0.0
    speeds: list[torch.Tensor] = []
    still = torch.zeros(ground + 1, 3, device=device, dtype=torch.float64)
    velocities = [still, still]
    """Flat body velocities after each of the last two steps, the ground still in the last row."""
    scatter: list[torch.Tensor] = []
    deepest_contact: tuple[str, str, float, int] | None = None
    thickness_contact: tuple[str, str, float, int] | None = None

    def name_of(flat: int) -> str:
        return "ground" if flat == ground else links[flat % len(links)]

    for step in range(SMOKE_STEPS):
        if act is not None and step % TARGET_INTERVAL_STEPS == 0:
            targets = act()
        if args.phase == "RandomActionFullRange" and step % TARGET_INTERVAL_STEPS == 0:
            draw = torch.rand(rest.shape, generator=generator, device=device)
            targets = low + (high - low) * draw
        robot.actuators.target_command.set_position_index(value=targets)
        scene.write_data_to_sim()
        started = time.perf_counter()
        sim.step()
        physics_wall += time.perf_counter() - started
        scene.update(SMOKE_DT_S)
        data = robot.data
        joint_pos = data.joint_pos.torch
        velocity = data.body_com_lin_vel_w.torch
        state = torch.cat(
            [
                data.body_link_pose_w.torch.flatten(1),
                data.body_com_vel_w.torch.flatten(1),
                joint_pos,
                data.joint_vel.torch,
            ],
            dim=1,
        )
        non_finite |= bool((~torch.isfinite(state)).any())
        # float64: float32 norms of a blowup's finite velocities overflow to infinity.
        joint_pos, velocity = finite(joint_pos).double(), finite(velocity).double()
        speed = velocity.norm(dim=-1)
        max_speed = max(max_speed, float(speed.max()))
        speed_by_link = torch.maximum(speed_by_link, speed.max(dim=0).values)
        max_drift = max(max_drift, float((joint_pos - rest).abs().max()))
        continuous = without_flip(joint_pos)
        overshoot = torch.maximum(low - continuous, continuous - high).clamp(min=0)
        overshoot_by_dof = torch.maximum(overshoot_by_dof, overshoot.max(dim=0).values)
        speeds.append(speed.mean(dim=1))
        _, _, normals, separations, counts, _, others = contact_view.get_raw_contact_data(
            SMOKE_DT_S
        )
        counts_t = as_torch(counts).long()
        reported = int(counts_t.sum())
        contacts += reported
        busiest = max(busiest, reported)
        if reported:
            usable = min(reported, capacity)
            depth = finite(-as_torch(separations)[:usable].flatten()).clamp(min=0)
            step_deepest = float(depth.max())
            if step_deepest > 0:
                body = torch.repeat_interleave(sensor_body, counts_t)[:usable]
                other = bodies_of(as_torch(others).cpu().numpy()[:usable].astype(np.uint64))
                normal = as_torch(normals)[:usable].double()
                approach = finite(
                    ((velocities[0][body] - velocities[0][other]) * normal).sum(-1).abs()
                )
                if step_deepest > deepest:
                    at = int(depth.argmax())
                    deepest_contact = (
                        name_of(int(body[at])),
                        name_of(int(other[at])),
                        float(approach[at]),
                        step,
                    )
                share = depth.double() / torch.minimum(thickness[body], thickness[other])
                at = int(share.argmax())
                if float(share[at]) > largest_share:
                    largest_share = float(share[at])
                    thickness_contact = (
                        name_of(int(body[at])),
                        name_of(int(other[at])),
                        float(depth[at]),
                        step,
                    )
                deep = depth > SCATTER_FLOOR_M
                if args.scatter is not None and bool(deep.any()):
                    scatter.append(
                        torch.stack(
                            [depth[deep], approach[deep], (other[deep] == ground).float()], 1
                        )
                    )
            deepest = max(deepest, step_deepest)
        velocities = [velocities[1], torch.cat([velocity.flatten(0, 1), still[:1]])]
    settled = torch.stack(speeds[-SETTLE_WINDOW_STEPS:]).mean(dim=0)
    result = SmokePhaseResult(
        phase=args.phase,
        seed=args.seed,
        robot=robot_name,
        spec_hash=None if spec is None else spec.spec_hash(),
        code_hash=code_hash,
        envs=count,
        steps=SMOKE_STEPS,
        dt_s=SMOKE_DT_S,
        solver_position_iterations=iterations,
        contact_offsets_m=(float(offsets.min()), float(offsets.max())),
        physics_wall_s=physics_wall,
        non_finite=non_finite,
        max_link_speed_m_s=max_speed,
        max_joint_drift_rad=max_drift,
        max_limit_overshoot_rad=float(overshoot_by_dof.max()),
        rotation_vector_flips=flips,
        limit_overshoot_by_dof_rad=dict(
            zip(robot.data.joint_names, overshoot_by_dof.tolist(), strict=True)
        ),
        link_speed_by_link_m_s=dict(zip(links, speed_by_link.tolist(), strict=True)),
        thickness_by_link_m=thickness_by_link,
        max_penetration_m=deepest,
        deepest_contact=deepest_contact,
        max_thickness_share=largest_share,
        thickness_contact=thickness_contact,
        settled_link_speed_m_s=float(settled.max()),
        contacts=contacts,
        max_contacts_per_step=busiest,
        contact_capacity=capacity,
    )
    return result, torch.cat(scatter).tolist() if scatter else []


def _initial_policy(seed: int, robot: object, device: object) -> Callable[[], object]:
    """Targets from a newly built Policy's actions: the stock AMP agent's policy network and
    observation scaler as skrl makes them before any training, seeded with `seed`, acting on the
    task's observation of `robot`, mapped as the task maps actions."""
    import gymnasium as gym
    import isaaclab_tasks.contrib.humanoid_amp.agents as agents
    import numpy as np
    import torch
    import yaml
    from skrl.resources.preprocessors.torch import RunningStandardScaler
    from skrl.utils.model_instantiators.torch import gaussian_model

    from rig2sim.sim.action_mapping import pd_targets, rotation_vector_triplets
    from rig2sim.sim.amp_env import compute_obs

    data = robot.data  # pyright: ignore[reportAttributeAccessIssue]
    observation = gym.spaces.Box(-np.inf, np.inf, (81,))
    action = gym.spaces.Box(-np.inf, np.inf, (len(data.joint_names),))
    config = yaml.safe_load((Path(agents.__file__).parent / AGENT_CFG).read_text(encoding="utf-8"))
    policy_cfg = {key: value for key, value in config["models"]["policy"].items() if key != "class"}
    torch.manual_seed(seed)
    policy = gaussian_model(
        observation_space=observation, action_space=action, device=device, **policy_cfg
    ).to(device)
    scaler = RunningStandardScaler(observation, device=device).to(device)
    names = list(data.body_names)
    reference = names.index(REFERENCE_BODY)
    keys = [names.index(name) for name in KEY_BODIES]
    limits = data.joint_pos_limits.torch
    triplets = torch.tensor(rotation_vector_triplets(data.joint_names), device=device)

    def targets() -> torch.Tensor:
        observed = compute_obs(
            data.joint_pos.torch,
            data.joint_vel.torch,
            data.body_pos_w.torch[:, reference],
            data.body_quat_w.torch[:, reference],
            data.body_lin_vel_w.torch[:, reference],
            data.body_ang_vel_w.torch[:, reference],
            data.body_pos_w.torch[:, keys],
        )
        with torch.no_grad():
            actions = policy.act({"observations": scaler(observed)}, role="policy")[0]
        return pd_targets(actions, limits[..., 0], limits[..., 1], triplets)

    return targets


def _thickness_by_link() -> dict[str, float]:
    """Each Link of env 0's robot on the stage: its thinnest Collider's full thickness, a sphere's
    or capsule's diameter, a box's smallest edge."""
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdGeom

    from rig2sim.core.proxy_spec import Box
    from rig2sim.sim.describe import SHAPES, stage_collider

    root_path = "/World/envs/env_0/Robot"
    root = sim_utils.get_current_stage().GetPrimAtPath(root_path)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    thickness: dict[str, float] = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI("PhysicsCollisionAPI") and prim.GetTypeName() in SHAPES:
            collider = stage_collider(prim, cache.GetLocalToWorldTransform(prim))
            size = 2 * (
                min(collider.half_extents) if isinstance(collider, Box) else collider.radius
            )
            link = str(prim.GetPath()).removeprefix(f"{root_path}/").split("/")[0]
            thickness[link] = min(size, thickness.get(link, math.inf))
    return thickness


if __name__ == "__main__":
    main()
