"""C2 and INV-02: no third-party asset data and nothing generated is tracked by git."""

import subprocess
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "assets/MANIFEST.sha256"

ASSET_SUFFIXES = {
    # meshes and scenes
    ".abc", ".blend", ".dae", ".fbx", ".glb", ".gltf", ".obj", ".ply", ".pmd", ".pmx", ".stl",
    ".usd", ".usda", ".usdc", ".usdz", ".x",
    # textures and images
    ".bmp", ".dds", ".exr", ".hdr", ".jpeg", ".jpg", ".png", ".spa", ".sph", ".tga", ".tif",
    ".tiff", ".webp",
    # motions and arrays
    ".bvh", ".npy", ".npz", ".pkl", ".vmd", ".vpd",
    # policies and clips
    ".mp4", ".onnx", ".pt",
}  # fmt: skip
LARGEST_TRACKED_BINARY_BYTES = 256 * 1024


def git(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=REPO_ROOT,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def listed(command: str, *arguments: str) -> list[str]:
    """The paths a git listing command prints, read NUL-separated so any file name survives."""
    listing = git(command, "-z", *arguments)
    assert listing.returncode == 0, listing.stderr
    return [name for name in listing.stdout.split("\0") if name]


def test_listing_limited_to_a_path_still_gives_clean_names() -> None:
    """`-z` after a `--` would be read as a path, and every name would end in a newline."""
    assert listed("ls-files", "--", "pyproject.toml") == ["pyproject.toml"]


def with_asset_extension(paths: list[str]) -> list[str]:
    return [path for path in paths if PurePosixPath(path).suffix.lower() in ASSET_SUFFIXES]


def is_large_binary(path: Path) -> bool:
    if path.stat().st_size <= LARGEST_TRACKED_BINARY_BYTES:
        return False
    with path.open("rb") as file:
        return b"\0" in file.read(8192)


def test_asset_extensions_are_recognised_in_any_folder_and_case() -> None:
    paths = [
        "assets/source/vodyanitsa/body.pmx",
        "docs/Screenshot.PNG",
        "motion/dance.vmd",
        "policy.onnx",
        "src/rig2sim/core/stack.py",
        "perf/history.jsonl",
        "uv.lock",
    ]
    assert with_asset_extension(paths) == paths[:4]


def test_large_binaries_are_told_from_large_text_and_small_binaries(tmp_path: Path) -> None:
    over_the_limit = LARGEST_TRACKED_BINARY_BYTES + 1
    large_binary = tmp_path / "large.bin"
    large_binary.write_bytes(b"\0" * over_the_limit)
    large_text = tmp_path / "large.lock"
    large_text.write_text("x" * over_the_limit, encoding="utf-8")
    small_binary = tmp_path / "small.bin"
    small_binary.write_bytes(b"\0" * LARGEST_TRACKED_BINARY_BYTES)
    assert is_large_binary(large_binary)
    assert not is_large_binary(large_text)
    assert not is_large_binary(small_binary)


def test_no_tracked_file_has_an_asset_extension() -> None:
    assert with_asset_extension(listed("ls-files")) == []


def test_no_large_binary_is_tracked() -> None:
    tracked = [REPO_ROOT / name for name in listed("ls-files")]
    assert [path for path in tracked if path.exists() and is_large_binary(path)] == []


def test_nothing_under_build_or_assets_is_tracked_except_the_manifest() -> None:
    generated_or_asset = [
        name for name in listed("ls-files") if PurePosixPath(name).parts[0] in ("build", "assets")
    ]
    assert [name for name in generated_or_asset if name != MANIFEST] == []


def test_every_file_present_under_assets_is_ignored_except_the_manifest() -> None:
    not_ignored = listed("ls-files", "--others", "--exclude-standard", "--", "assets")
    assert [name for name in not_ignored if name != MANIFEST] == []


def test_gitignore_covers_generated_output_and_asset_data() -> None:
    for ignored in (
        "build/train/x.pt",
        "assets/source/vodyanitsa/x.pmx",
        "assets/source/vodyanitsa/tex/y.png",
        "assets/notes.txt",
        "renders/x.png",
    ):
        assert git("check-ignore", "--quiet", ignored).returncode == 0, ignored
    assert git("check-ignore", "--quiet", MANIFEST).returncode == 1
