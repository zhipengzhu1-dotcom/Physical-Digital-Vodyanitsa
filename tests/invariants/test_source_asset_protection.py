"""C1: SourceAssets are never modified.

The project settings deny the agent's file tools any edit under assets/source/. In Claude Code
an `Edit(...)` rule covers every file-writing tool, and a path that starts with one slash is
relative to the project. What a shell command does is not reliably covered, so INV-01, the
manifest comparison in `verify fast`, stays the check that notices any change.
"""

import json
from pathlib import Path

SETTINGS = Path(__file__).resolve().parents[2] / ".claude" / "settings.json"


def test_project_settings_deny_edits_under_assets_source() -> None:
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    assert "Edit(/assets/source/**)" in settings["permissions"]["deny"]
