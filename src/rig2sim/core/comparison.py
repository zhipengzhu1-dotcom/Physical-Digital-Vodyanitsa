"""The PhysicsProxy against the stock humanoid, both as Isaac Lab loads them, at the zero pose:
total mass, height, centre-of-mass height over height, foot length and width over height, and for
the hips, knees and ankles effort limit over m g L and stiffness over m g h, the stance authority,
with h the centre-of-mass height."""

from rig2sim.core import geometry as g
from rig2sim.core.description import ArticulationDescription, collider_bounds
from rig2sim.core.stack import Frozen

GRAVITY_M_S2 = 9.81


class Proportions(Frozen):
    total_mass_kg: float
    height_m: float
    """From the lowest to the highest Collider point at rest."""
    com_height_over_height: float
    foot_length_over_height: float
    foot_width_over_height: float
    leg_length_m: float
    """Hip to knee to ankle, between the Link origins at rest. The L of m g L."""
    effort_over_mgl: dict[str, float | None]
    """By joint group. None when a DOF in it has no effort limit."""
    stiffness_over_mgh: dict[str, float]
    """By joint group, the group's least stiff DOF: the stance authority."""


def proportions(loaded: ArticulationDescription) -> Proportions:
    links = {link.name: link for link in loaded.links}
    bounds = [collider_bounds(entry.collider) for entry in loaded.colliders]
    bottom = min(low[2] for low, _ in bounds)
    height = max(high[2] for _, high in bounds) - bottom
    mass = sum(link.mass for link in loaded.links)
    com_z = (
        sum(link.mass * (link.origin[2] + link.center_of_mass[2]) for link in loaded.links) / mass
    )
    feet = [
        collider_bounds(entry.collider) for entry in loaded.colliders if entry.link == "left_foot"
    ]
    foot_low = (min(low[0] for low, _ in feet), min(low[1] for low, _ in feet))
    foot_high = (max(high[0] for _, high in feet), max(high[1] for _, high in feet))
    leg = g.norm(g.sub(links["left_shin"].origin, links["left_thigh"].origin)) + g.norm(
        g.sub(links["left_foot"].origin, links["left_shin"].origin)
    )
    efforts: dict[str, float | None] = {}
    stiffnesses: dict[str, float] = {}
    for group in ("hip", "knee", "ankle"):
        dofs = [dof for dof in loaded.dofs if f"_{group}" in dof.name]
        limits = [dof.effort_limit for dof in dofs]
        efforts[group] = (
            None
            if any(limit is None for limit in limits)
            else max(limit for limit in limits if limit is not None) / (mass * GRAVITY_M_S2 * leg)
        )
        stiffnesses[group] = min(dof.stiffness for dof in dofs) / (
            mass * GRAVITY_M_S2 * (com_z - bottom)
        )
    return Proportions(
        total_mass_kg=mass,
        height_m=height,
        com_height_over_height=(com_z - bottom) / height,
        foot_length_over_height=(foot_high[0] - foot_low[0]) / height,
        foot_width_over_height=(foot_high[1] - foot_low[1]) / height,
        leg_length_m=leg,
        effort_over_mgl=efforts,
        stiffness_over_mgh=stiffnesses,
    )


def render_comparison(proxy: Proportions, stock: Proportions) -> list[str]:
    def effort(value: float | None) -> str:
        return "no limit" if value is None else f"{value:.3f}"

    rows = [
        ("Total mass", f"{proxy.total_mass_kg:.2f} kg", f"{stock.total_mass_kg:.2f} kg"),
        ("Height", f"{proxy.height_m:.3f} m", f"{stock.height_m:.3f} m"),
        (
            "Centre-of-mass height / height",
            f"{proxy.com_height_over_height:.3f}",
            f"{stock.com_height_over_height:.3f}",
        ),
        (
            "Foot length / height",
            f"{proxy.foot_length_over_height:.3f}",
            f"{stock.foot_length_over_height:.3f}",
        ),
        (
            "Foot width / height",
            f"{proxy.foot_width_over_height:.3f}",
            f"{stock.foot_width_over_height:.3f}",
        ),
        ("Leg length L", f"{proxy.leg_length_m:.3f} m", f"{stock.leg_length_m:.3f} m"),
        *(
            (
                f"Effort limit / (m g L), {group}s",
                effort(proxy.effort_over_mgl[group]),
                effort(stock.effort_over_mgl[group]),
            )
            for group in ("hip", "knee", "ankle")
        ),
        *(
            (
                f"Stiffness / (m g h), {group}s, least stiff DOF",
                f"{proxy.stiffness_over_mgh[group]:.3f}",
                f"{stock.stiffness_over_mgh[group]:.3f}",
            )
            for group in ("hip", "knee", "ankle")
        ),
    ]
    return [
        "| Quantity | PhysicsProxy | Stock humanoid |",
        "| :--- | ---: | ---: |",
        *(f"| {name} | {ours} | {theirs} |" for name, ours, theirs in rows),
    ]
