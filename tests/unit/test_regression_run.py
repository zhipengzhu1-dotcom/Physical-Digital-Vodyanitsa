"""`verify sim` counts its regression run only when no test skipped and every file under
tests/regressions ran a test that passed (verify/sim.py regression_gaps_in)."""

from pathlib import Path

from rig2sim.verify.sim import regression_gaps_in


def junit(tmp_path: Path, cases: str) -> Path:
    path = tmp_path / "regressions.xml"
    path.write_text(
        f'<?xml version="1.0"?><testsuites><testsuite name="pytest">{cases}</testsuite>'
        "</testsuites>",
        encoding="utf-8",
    )
    return path


def regression_files(tmp_path: Path, *names: str) -> Path:
    tests = tmp_path / "regressions"
    tests.mkdir()
    for name in names:
        (tests / name).write_text("", encoding="utf-8")
    return tests


def passed(module: str, name: str = "test_it") -> str:
    return f'<testcase classname="tests.regressions.{module}" name="{name}" time="1"/>'


def test_every_file_passing_leaves_no_gap(tmp_path: Path) -> None:
    tests = regression_files(tmp_path, "test_a.py", "test_b.py")
    results = junit(tmp_path, passed("test_a") + passed("test_b"))
    assert regression_gaps_in(results, tests) == []


def test_a_skipped_test_is_a_gap_even_when_its_file_has_another_that_passed(
    tmp_path: Path,
) -> None:
    tests = regression_files(tmp_path, "test_a.py")
    skipped = (
        '<testcase classname="tests.regressions.test_a" name="test_replay" time="0">'
        '<skipped type="pytest.skip" message="no Isaac Sim here"/></testcase>'
    )
    results = junit(tmp_path, passed("test_a") + skipped)
    assert regression_gaps_in(results, tests) == ["test_a::test_replay skipped: no Isaac Sim here"]


def test_a_file_that_ran_nothing_or_only_failed_is_a_gap(tmp_path: Path) -> None:
    tests = regression_files(tmp_path, "test_a.py", "test_deselected.py", "test_failing.py")
    failing = (
        '<testcase classname="tests.regressions.test_failing" name="test_it" time="1">'
        '<failure message="assert False"/></testcase>'
    )
    results = junit(tmp_path, passed("test_a") + failing)
    assert regression_gaps_in(results, tests) == [
        "test_deselected.py ran no test that passed",
        "test_failing.py ran no test that passed",
    ]


def test_no_results_file_is_a_gap(tmp_path: Path) -> None:
    tests = regression_files(tmp_path, "test_a.py")
    assert regression_gaps_in(tmp_path / "missing.xml", tests) == [
        "pytest wrote no results to missing.xml"
    ]
