"""The spawner of the PhysicsProxy (sim/proxy_asset.py). It imports pxr, so only Isaac Lab's spawn,
after Kit starts, imports this module."""

from pathlib import Path
from typing import Any

from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils import clone
from pxr import Sdf, Usd


@clone
def spawn_proxy(
    prim_path: str,
    cfg: Any,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Usd.Prim:
    """Isaac Lab's `spawn_from_usd`, after refusing a USD written from another PhysicsProxySpec
    than `cfg.spec_hash` names (INV-09). verify fast rewrites spec.json and only verify sim
    rewrites the USD, so the two can fall out of step."""
    written = written_spec_hash(Path(cfg.usd_path))
    if written != cfg.spec_hash:
        raise ValueError(
            f"{cfg.usd_path} was written from PhysicsProxySpec {(written or 'none')[:12]}, not "
            f"{cfg.spec_hash[:12]}; write it again with rig2sim.sim.proxy_usd"
        )
    return spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)


def written_spec_hash(usd: Path) -> str | None:
    """The PhysicsProxySpec hash sim/proxy_usd.py stamps on the USD's default prim."""
    layer = Sdf.Layer.FindOrOpen(str(usd))
    prim = layer.GetPrimAtPath(layer.defaultPrim and f"/{layer.defaultPrim}")
    # USD keeps the key "rig2sim:spec_hash" as a dictionary "rig2sim" holding "spec_hash".
    return None if prim is None else prim.customData.get("rig2sim", {}).get("spec_hash")
