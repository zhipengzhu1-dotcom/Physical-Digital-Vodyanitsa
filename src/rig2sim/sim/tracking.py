"""Per-frame tracking of one ReferenceMotion (CONTRACT.md D1, the half AMP is not): where the
ReferenceMotion is at a clip time, and how well a body agrees with it. It imports torch alone, so
tests check it without Isaac Sim; sim/tracking_env.py uses it.

A Frame is one moment of a body or of the ReferenceMotion, one row per env. Positions are relative
to the env's origin. Rotations are XYZW. The root is the task's reference body, the torso.
"""

from typing import Final, NamedTuple

import torch

POSE_WEIGHT: Final = 0.5
VELOCITY_WEIGHT: Final = 0.1
KEY_WEIGHT: Final = 0.15
ROOT_WEIGHT: Final = 0.25
"""The reward is a weighted sum of four agreements, each between 0 and 1, so it lies between 0 and
1 as well. Guessed, starting from DeepMimic's weights (Peng et al. 2018: pose 0.65, velocity 0.1,
end effectors 0.15, centre of mass 0.1), with weight moved from the pose to the root pose: the
root's place and heading are what AMP does not hold."""
POSE_SCALE: Final = 2.0
"""Per rad^2, summed over the DOFs. DeepMimic's."""
VELOCITY_SCALE: Final = 0.02
"""Per (rad/s)^2, summed over the DOFs. DeepMimic's 0.1 left this agreement under 0.01 through a
short run (measured, build/checks/d1-tracking/short-1.log: about 50 (rad/s)^2 over the 28 DOFs),
too flat to learn from; at 0.02 the same error scores 0.37."""
KEY_SCALE: Final = 40.0
"""Per m^2, summed over the hands and feet. DeepMimic's."""
ROOT_POSITION_SCALE: Final = 10.0
"""Per m^2. DeepMimic's, which it puts on the centre of mass."""
ROOT_ROTATION_SCALE: Final = 2.0
"""Per rad^2 of the angle between the two root orientations. Guessed: the pose scale."""
BLOWUP_LINK_SPEED_M_S: Final = 20.0
"""A Link faster than this is a Blowup, and so is a state that left the numbers. The SmokeTest's
Drop cap. The ReferenceMotion's fastest Link moves at 3.1 m/s and a training env's at about 13
(measured, build/checks/d1-tracking/blowup-probe-E.log)."""


class Frame(NamedTuple):
    dof_positions: torch.Tensor
    """Envs x DOFs. A 3-DOF joint's three are one rotation vector, as PhysX reads them."""
    dof_velocities: torch.Tensor
    root_position: torch.Tensor
    """Envs x 3."""
    root_rotation: torch.Tensor
    """Envs x 4."""
    root_linear_velocity: torch.Tensor
    root_angular_velocity: torch.Tensor
    key_positions: torch.Tensor
    """Envs x 4 x 3: the hands and feet."""


class ReferenceTable:
    """A ReferenceMotion's frames, in the task's DOF order, read at any clip time."""

    def __init__(self, frames: Frame, dt: float) -> None:
        self.frames = frames
        self.dt = dt
        self.count = frames.dof_positions.shape[0]
        self.duration = dt * (self.count - 1)

    def at(self, times: torch.Tensor) -> Frame:
        """The ReferenceMotion at each clip time, interpolated between its two nearest frames.
        Past its end it holds the last frame, standing still: the velocities are zero there."""
        position = (times / self.dt).clamp(0.0, self.count - 1)
        first = position.floor().long().clamp(max=self.count - 2)
        blend = (position - first).unsqueeze(-1)
        moving = (times < self.duration).unsqueeze(-1)

        def between(values: torch.Tensor) -> torch.Tensor:
            a, b = values[first], values[first + 1]
            share = blend.view(-1, *([1] * (a.dim() - 1)))
            return a + share * (b - a)

        a, b = self.frames.root_rotation[first], self.frames.root_rotation[first + 1]
        b = torch.where((a * b).sum(dim=-1, keepdim=True) < 0, -b, b)
        rotation = a + blend * (b - a)
        return Frame(
            dof_positions=between(self.frames.dof_positions),
            dof_velocities=between(self.frames.dof_velocities) * moving,
            root_position=between(self.frames.root_position),
            root_rotation=rotation / rotation.norm(dim=-1, keepdim=True),
            root_linear_velocity=between(self.frames.root_linear_velocity) * moving,
            root_angular_velocity=between(self.frames.root_angular_velocity) * moving,
            key_positions=between(self.frames.key_positions),
        )


def rotate_inverse(rotation: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """`vector` in the frame that `rotation` turns to the world."""
    axis, w = rotation[..., :3], rotation[..., 3:]
    twice = 2 * torch.cross(axis, vector, dim=-1)
    return vector - w * twice + torch.cross(axis, twice, dim=-1)


def rotation_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The angle of the rotation from `a` to `b`, whichever sign either quaternion has."""
    return 2 * torch.acos((a * b).sum(dim=-1).abs().clamp(max=1.0))


def keys_from_root(frame: Frame) -> torch.Tensor:
    """Envs x 4 x 3: the hands and feet relative to the root, in the root's own frame."""
    offsets = frame.key_positions - frame.root_position.unsqueeze(1)
    return rotate_inverse(frame.root_rotation.unsqueeze(1), offsets)


class Agreement(NamedTuple):
    """One agreement per env, each between 0 and 1, and the errors behind the reported numbers."""

    pose: torch.Tensor
    velocity: torch.Tensor
    key: torch.Tensor
    root: torch.Tensor
    joint_error_rad: torch.Tensor
    """Mean absolute DOF position error."""
    root_drift_m: torch.Tensor
    """Horizontal distance between the two roots."""

    @property
    def reward(self) -> torch.Tensor:
        return (
            POSE_WEIGHT * self.pose
            + VELOCITY_WEIGHT * self.velocity
            + KEY_WEIGHT * self.key
            + ROOT_WEIGHT * self.root
        )


def agreement(actual: Frame, reference: Frame) -> Agreement:
    """How well a body agrees with the ReferenceMotion's frame: joint rotations, joint velocities,
    hand and foot positions relative to the root, and the root's pose."""
    pose_error = actual.dof_positions - reference.dof_positions
    velocity_error = actual.dof_velocities - reference.dof_velocities
    key_error = keys_from_root(actual) - keys_from_root(reference)
    root_offset = actual.root_position - reference.root_position
    root_angle = rotation_angle(actual.root_rotation, reference.root_rotation)
    return Agreement(
        pose=torch.exp(-POSE_SCALE * pose_error.square().sum(dim=-1)),
        velocity=torch.exp(-VELOCITY_SCALE * velocity_error.square().sum(dim=-1)),
        key=torch.exp(-KEY_SCALE * key_error.square().sum(dim=(-1, -2))),
        root=torch.exp(
            -ROOT_POSITION_SCALE * root_offset.square().sum(dim=-1)
            - ROOT_ROTATION_SCALE * root_angle.square()
        ),
        joint_error_rad=pose_error.abs().mean(dim=-1),
        root_drift_m=root_offset[:, :2].norm(dim=-1),
    )


def blown_up(link_velocities: torch.Tensor, *states: torch.Tensor) -> torch.Tensor:
    """Per env: a Blowup. `link_velocities` is envs x Links x 3; each of `states` has one row per
    env. The task ends such an env at once, so its state never reaches an observation: one env
    that flew off made the observation normaliser useless for the rest of a full run.

    Measured, cause not found: the two full runs that finished counted 241 and 169, about one in
    1.4 to 1.9 million env-steps, more as training went on. A probe with an early Policy caught
    two, on the first step after a reset, with a leg flung at 53 and 73 m/s
    (build/checks/d1-tracking/blowup-probe-2.log). The M4 task, which resets 0.15 m above the
    ground, shows no trace of one in its normaliser."""
    finite = torch.isfinite(link_velocities).all(dim=(-1, -2))
    for state in states:
        finite &= torch.isfinite(state).flatten(start_dim=1).all(dim=-1)
    speed = link_velocities.norm(dim=-1).max(dim=-1).values
    return ~finite | (speed > BLOWUP_LINK_SPEED_M_S)
