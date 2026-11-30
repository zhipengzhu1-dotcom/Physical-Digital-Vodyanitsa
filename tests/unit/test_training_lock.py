"""`verify train` refuses to start while another training run holds build/train.lock, and a lock
file that a finished or crashed run left behind does not block (verify/train.py)."""

import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from rig2sim.verify import train
from rig2sim.verify.train import TrainingLockedError, run_train, training_lock

HOLDER = """
import sys
from pathlib import Path
from rig2sim.verify.train import training_lock
with training_lock("the other run", Path(sys.argv[1])):
    print("held", flush=True)
    sys.stdin.read()
"""


@contextmanager
def held_by_another_process(path: Path) -> Generator[None]:
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        yield
    finally:
        holder.communicate("")


def train_now() -> int:
    return run_train(task="proxy", num_envs=64, rebaseline_reason=None, clip=False, full=False)


@pytest.fixture
def calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The training runs that got past the lock. The lock lives in tmp_path."""
    started: list[str] = []

    def stand_in(*, task: str, **_: object) -> int:
        started.append(task)
        return 0

    monkeypatch.setattr(train, "TRAIN_LOCK", tmp_path / "train.lock")
    monkeypatch.setattr(train, "_train", stand_in)
    return started


def test_a_run_refuses_to_start_while_another_process_trains(
    tmp_path: Path, calls: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with held_by_another_process(tmp_path / "train.lock"):
        assert train_now() == 1
    assert calls == []
    assert "another training run holds" in capsys.readouterr().out
    assert train_now() == 0
    assert calls == ["proxy"]


def test_the_refusal_names_the_holder(tmp_path: Path) -> None:
    lock = tmp_path / "train.lock"
    with (
        held_by_another_process(lock),
        pytest.raises(TrainingLockedError, match="the other run"),
        training_lock("this run", lock),
    ):
        pass


def test_a_lock_file_left_behind_does_not_block(tmp_path: Path, calls: list[str]) -> None:
    lock = tmp_path / "train.lock"
    lock.write_text("verify train --task proxy, process 4242, started yesterday", encoding="utf-8")
    assert train_now() == 0
    assert calls == ["proxy"]
    assert "process 4242" not in lock.read_text(encoding="utf-8")
