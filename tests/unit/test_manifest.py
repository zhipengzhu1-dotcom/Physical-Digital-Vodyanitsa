"""INV-01: the manifest comparison finds every way a SourceAsset can differ from its pin."""

import hashlib
from pathlib import Path

import pytest

from rig2sim.core.manifest import find_manifest_failures, parse_manifest
from rig2sim.verify import intake

A, B = "a" * 64, "b" * 64


def test_manifest_lines_parse_in_both_sha256sum_modes() -> None:
    text = f"{A}  source/rig/body.pmx\n{B} *source/rig/tex/顔.png\n"
    assert parse_manifest(text) == {"source/rig/body.pmx": A, "source/rig/tex/顔.png": B}


@pytest.mark.parametrize("line", ["not a hash  file", f"{A[:-1]}  file", f"{A} file", A])
def test_line_that_sha256sum_would_not_write_is_refused(line: str) -> None:
    with pytest.raises(ValueError, match="line 1 is not a sha256sum line"):
        parse_manifest(line + "\n")


def test_file_listed_twice_is_refused() -> None:
    with pytest.raises(ValueError, match="line 2 lists file a second time"):
        parse_manifest(f"{A}  file\n{B}  file\n")


def test_files_that_match_the_manifest_have_no_failures() -> None:
    assert find_manifest_failures({"x": A, "y": B}, {"x": A, "y": B}) == []


def test_changed_file_fails() -> None:
    assert find_manifest_failures({"x": A}, {"x": B}) == [
        f"x has sha256 {B}, and the manifest says {A}"
    ]


def test_file_the_manifest_does_not_list_fails() -> None:
    assert find_manifest_failures({"x": A}, {"x": A, "new": B}) == ["new is not in the manifest"]


def test_listed_file_that_is_gone_fails() -> None:
    assert find_manifest_failures({"x": A, "y": B}, {"x": A}) == [
        "y is in the manifest and missing"
    ]


def test_verify_fast_fails_on_any_file_under_source_that_the_manifest_does_not_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = tmp_path / "source" / "rig" / "body.pmx"
    listed.parent.mkdir(parents=True)
    listed.write_bytes(b"body")
    manifest = tmp_path / "MANIFEST.sha256"
    manifest.write_text(
        f"{hashlib.sha256(b'body').hexdigest()} *source/rig/body.pmx\n", encoding="utf-8"
    )
    monkeypatch.setattr(intake, "ASSETS_DIR", tmp_path)
    monkeypatch.setattr(intake, "SOURCE_ASSETS_DIR", tmp_path / "source")
    monkeypatch.setattr(intake, "MANIFEST", manifest)
    assert intake.source_assets_match_manifest()

    for unlisted in ("source/new/motion.vmd", "source/rig/.hidden"):
        (tmp_path / unlisted).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / unlisted).write_bytes(b"x")
    capsys.readouterr()
    assert not intake.source_assets_match_manifest()
    assert capsys.readouterr().out.splitlines() == [
        "INV-01: source/new/motion.vmd is not in the manifest",
        "INV-01: source/rig/.hidden is not in the manifest",
    ]
