"""The config of the tracking task (CONTRACT.md D1, the half AMP is not): her ReferenceMotion on
her PhysicsProxy, rewarded for agreeing with it frame by frame. The body, actuation, effort
limits, action mapping and domain randomisation are ProxyDanceEnvCfg's, the M4 task's."""

from __future__ import annotations

import math

from isaaclab.utils import configclass

from rig2sim.sim.amp_env_cfg import ProxyDanceEnvCfg

AMP_OBSERVATION = 81
"""The M4 task's observation, which the ReferenceMotion's next frame is given in as well."""


@configclass
class ProxyTrackingEnvCfg(ProxyDanceEnvCfg):
    observation_space = 2 * AMP_OBSERVATION + 3 + 1
    """The body's own observation, the ReferenceMotion's next frame in the same form, the offset
    from the root to that frame's root, and the clip phase."""

    reset_lift_m = 0.0
    """A reset places the body in the ReferenceMotion's pose, on the ground, where the reward
    wants it. The 0.15 m lift of the AMP task would start every episode with a root error."""

    clear_ground_contacts: bool = True
    """Hold an env clear of the ground for the first physics step after a reset, then put it back
    in the state the reset left it in (TrackingEnv._apply_action). PhysX keeps a foot's friction
    anchors on the ground from one step to the next and checks them only along the contact normal,
    so a reset that moves a standing foot to another spot on the ground keeps its anchor where it
    stood, and friction pulls it back there: the Blowups on the first step after a reset. The
    clearing step costs the env its first physics step: the first control step of an episode runs
    1/60 s of physics, not 1/30 s."""

    end_hold_s: float = 0.0
    """Past the clip's end the ReferenceMotion holds its last frame. In training an episode times
    out this long into that hold. The ReferenceMotion's own ending holds a two-foot stand for the
    evaluator's 10 s (core/motion.py), so an episode ends with the clip. Before the ending, a 10 s
    hold of the dance's last pose stood in for it: with 2 s a full run kept 74.6% upright under
    pushes, and 64 of its 65 falls came in the hold (measured, build/checks/d1-tracking/falls/)."""

    def play_mode(self) -> None:
        super().play_mode()
        # The evaluator and the Rollout run past the clip's end without a reset.
        self.end_hold_s = math.inf
