"""C2 and INV-02: no third-party asset data and nothing generated is tracked by git."""

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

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
        ["git", *arguments], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )


def tracked_files() -> list[Path]:
    listing = git("ls-files", "-z")
    assert listing.returncode == 0, listing.stderr
    return [REPO_ROOT / name for name in listing.stdout.split("\0") if name]


def is_binary(path: Path) -> bool:
    with path.open("rb") as file:
        return b"\0" in file.read(8192)


def test_no_tracked_file_has_an_asset_extension() -> None:
    assets = [path for path in tracked_files() if path.suffix.lower() in ASSET_SUFFIXES]
    assert assets == []


def test_no_large_binary_is_tracked() -> None:
    large = [
        path
        for path in tracked_files()
        if path.exists() and path.stat().st_size > LARGEST_TRACKED_BINARY_BYTES and is_binary(path)
    ]
    assert large == []


def test_nothing_under_build_or_assets_is_tracked_except_the_manifest() -> None:
    generated_or_asset = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in tracked_files()
        if path.relative_to(REPO_ROOT).parts[0] in ("build", "assets")
    ]
    assert [name for name in generated_or_asset if name != "assets/MANIFEST.sha256"] == []


def test_gitignore_covers_generated_output_and_asset_data() -> None:
    for ignored in ("build/train/x.pt", "assets/source/x.pmx", "assets/x/y.png", "renders/x.png"):
        assert git("check-ignore", "--quiet", ignored).returncode == 0, ignored
    assert git("check-ignore", "--quiet", "assets/MANIFEST.sha256").returncode == 1
