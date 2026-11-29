"""Start Isaac Lab so that an error inside the simulation reaches the log."""

import contextlib
import sys
import traceback
from collections.abc import Iterator
from typing import Any

from isaaclab.app import launch_simulation


@contextlib.contextmanager
def simulation(cfg: Any, args: Any) -> Iterator[Any]:
    """`launch_simulation` closes Kit, and ends the process, when its block ends. A traceback
    that leaves the block is lost with it, so this prints it first. Yields what
    `launch_simulation` yields: the resolved physics config."""
    with launch_simulation(cfg, args) as physics:
        try:
            yield physics
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            raise
