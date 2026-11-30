"""The PhysicsProxy report: what the generator built and what the static checks measured."""

import math

from rig2sim.core.intake import Check
from rig2sim.core.proxy import LinkFit
from rig2sim.core.proxy_spec import Box, Capsule, Collider, PhysicsProxySpec, Sphere


def render_spec_report(
    spec: PhysicsProxySpec, fits: tuple[LinkFit, ...], checks: tuple[Check, ...]
) -> str:
    fit = {entry.link: entry for entry in fits}
    lines = [
        "# PhysicsProxy report",
        "",
        f"- PhysicsProxySpec hash `{spec.spec_hash()}`",
        f"- From `{spec.source}`, sha256 `{spec.source_sha256}`",
        f"- {len(spec.links)} Links, "
        f"{sum(len(link.joint.dofs) for link in spec.links if link.joint)} DOFs, "
        f"total mass {sum(link.mass for link in spec.links):.2f} kg, "
        f"self-collisions {'on' if spec.self_collisions else 'off'}",
        "",
        "## Static checks",
        "",
        "| Check | Measured | Result |",
        "| :--- | :--- | :--- |",
        *(
            _row(check.name, check.measured, "; ".join(check.failures) or "pass")
            for check in checks
        ),
        "",
        "## Links",
        "",
        "Masses are segment fractions of the total in the config. Colliders are fitted to the "
        "vertices that ride rigidly on each Link's joint, then shrunk to clear the non-adjacent "
        "ones.",
        "",
        "| Link | Parent | Joint | Mass kg | Collider | Vertices | Shrunk mm |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: |",
    ]
    for link in spec.links:
        joint = f"{link.joint.name} ({link.joint.kind})" if link.joint else "free"
        lines.append(
            _row(
                link.name,
                link.parent or "",
                joint,
                f"{link.mass:.3f}",
                _describe(link.collider),
                str(fit[link.name].vertices),
                f"{fit[link.name].shrunk_m * 1000:.1f}",
            )
        )
    lines += [
        "",
        "## DOFs",
        "",
        "A DOF means what it means on the stock humanoid: zero is its zero pose, limbs straight "
        "down. Rest is the VisualRig's rest pose. Limits and armature are the stock humanoid's. "
        "Drives are the published AMP humanoid's scaled to this body (core/proxy.py "
        "scaled_drives): effort limits by mass times leg length, leg gains by the weight moment, "
        "every other DOF's gains by the inertia it moves, all over the stock humanoid's.",
        "",
        "| DOF | Axis | Lower deg | Upper deg | Rest deg | Stiffness N m/rad | "
        "Damping N m s/rad | Armature | Effort limit N m |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for link in spec.links:
        for dof in link.joint.dofs if link.joint else ():
            lines.append(
                _row(
                    dof.name,
                    "(" + ", ".join(f"{value:+.3f}" for value in dof.axis) + ")",
                    f"{math.degrees(dof.lower):.0f}",
                    f"{math.degrees(dof.upper):.0f}",
                    f"{math.degrees(dof.rest):+.1f}",
                    f"{dof.stiffness:.0f}",
                    f"{dof.damping:.0f}",
                    f"{dof.armature:g}",
                    "none" if dof.effort_limit is None else f"{dof.effort_limit:.1f}",
                )
            )
    return "\n".join(lines) + "\n"


def _describe(collider: Collider) -> str:
    if isinstance(collider, Capsule):
        length = math.dist(collider.start, collider.end)
        return f"capsule r {collider.radius * 1000:.0f} mm, segment {length * 1000:.0f} mm"
    if isinstance(collider, Sphere):
        return f"sphere r {collider.radius * 1000:.0f} mm"
    assert isinstance(collider, Box)
    return "box " + " x ".join(f"{2 * half * 1000:.0f}" for half in collider.half_extents) + " mm"


def _row(*cells: str) -> str:
    return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"
