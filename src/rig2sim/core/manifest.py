"""INV-01: every SourceAsset matches its hash in assets/MANIFEST.sha256."""

import re

_LINE = re.compile(r"^(?P<sha256>[0-9a-f]{64}) [ *](?P<path>.+)$")
"""One line as `sha256sum` writes it: the hash, a space, a space or `*`, the path."""


def parse_manifest(text: str) -> dict[str, str]:
    """The sha256 of every SourceAsset by its path relative to `assets/`."""
    hashes: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        match = _LINE.match(line)
        if match is None:
            raise ValueError(f"line {number} is not a sha256sum line: {line!r}")
        if match["path"] in hashes:
            raise ValueError(f"line {number} lists {match['path']} a second time")
        hashes[match["path"]] = match["sha256"]
    return hashes


def find_manifest_failures(manifest: dict[str, str], present: dict[str, str]) -> list[str]:
    """Compare the manifest with the sha256 of every file found under `assets/source/`."""
    return [
        *(f"{path} is not in the manifest" for path in sorted(present.keys() - manifest.keys())),
        *(f"{path} is in the manifest and missing" for path in sorted(manifest.keys() - present)),
        *(
            f"{path} has sha256 {present[path]}, and the manifest says {manifest[path]}"
            for path in sorted(manifest.keys() & present.keys())
            if manifest[path] != present[path]
        ),
    ]
