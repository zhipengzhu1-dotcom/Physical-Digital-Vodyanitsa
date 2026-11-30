"""What every `verify` command that runs Isaac Lab needs: the tasks, the EULA, the packages."""

import os
import subprocess
from dataclasses import dataclass

from rig2sim.verify.process import uv_executable
from rig2sim.verify.repo import DOTENV, REPO_ROOT

EULA_URL = "https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html"


@dataclass(frozen=True)
class Task:
    gym_id: str
    rl_library: str
    algorithm: str
    iterations: int
    seed: int
    on_proxy: bool = False
    """The task runs the PhysicsProxy, so its Policies carry its PhysicsProxySpec hash (INV-09)."""


TASKS = {
    "stock": Task(
        gym_id="IsaacContrib-Humanoid-AMP-Dance-Direct",
        rl_library="skrl",
        algorithm="AMP",
        iterations=400,
        seed=42,
    ),
    "stock-body": Task(
        gym_id="Rig2sim-AMP-Dance-StockBody",
        rl_library="skrl",
        algorithm="AMP",
        iterations=400,
        seed=42,
    ),
    "proxy": Task(
        gym_id="Rig2sim-AMP-Dance-Proxy",
        rl_library="skrl",
        algorithm="AMP",
        iterations=400,
        seed=42,
        on_proxy=True,
    ),
    "tracking": Task(
        gym_id="Rig2sim-Tracking-Dance-Proxy",
        rl_library="skrl",
        algorithm="PPO",
        iterations=400,
        seed=42,
        on_proxy=True,
    ),
}


def sim_environment() -> dict[str, str] | None:
    """The environment for Isaac Sim processes, or None when the EULA has not been accepted."""
    environment = dict(os.environ)
    if DOTENV.exists():
        for line in DOTENV.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator and not key.lstrip().startswith("#"):
                environment[key.strip()] = value.strip()
    if environment.get("OMNI_KIT_ACCEPT_EULA", "").lower() not in ("yes", "y", "1"):
        print(
            "Isaac Sim needs the NVIDIA Omniverse License Agreement accepted before it runs.\n"
            f"Read {EULA_URL}\n"
            f"and, if you accept it, put OMNI_KIT_ACCEPT_EULA=YES in {DOTENV}"
        )
        return None
    # Isaac Lab prints box-drawing characters; a redirected stdout on Windows is cp1252 otherwise.
    environment["PYTHONUTF8"] = "1"
    return environment


def sync_sim_group() -> bool:
    """Install the Isaac Lab interpreter's packages, exactly as locked."""
    uv = uv_executable()
    if uv is None:
        print("uv is not on PATH; cannot install the sim dependency group")
        return False
    synced = subprocess.run([uv, "sync", "--group", "sim", "--locked"], cwd=REPO_ROOT, check=False)
    return synced.returncode == 0
