"""INV-05: units, axes and quaternion order cross a boundary only through core/units.py.

The types `PositionM` and `QuaternionXYZW` mark a value as already converted. pyright refuses a
bare tuple where one is expected, so the only way to cheat is to call the type directly. This
test fails on such a call anywhere outside core/units.py.
"""

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "rig2sim"
UNITS = SOURCE / "core" / "units.py"
CONVERTED_TYPES = {"PositionM", "QuaternionXYZW"}


def direct_conversions(code: str) -> list[int]:
    """Line numbers where the code calls a converted type itself."""
    return [
        node.lineno
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id in CONVERTED_TYPES)
            or (isinstance(node.func, ast.Attribute) and node.func.attr in CONVERTED_TYPES)
        )
    ]


def test_detector_finds_a_direct_call_by_name_and_through_a_module() -> None:
    code = "a = PositionM((0.0, 0.0, 1.0))\nb = units.QuaternionXYZW(raw)\nc: PositionM = load()\n"
    assert direct_conversions(code) == [1, 2]


def test_units_module_is_where_the_converted_types_are_made() -> None:
    assert direct_conversions(UNITS.read_text(encoding="utf-8"))


def test_no_other_module_makes_a_converted_value_itself() -> None:
    offenders = {
        path.relative_to(SOURCE).as_posix(): lines
        for path in sorted(SOURCE.rglob("*.py"))
        if path != UNITS and (lines := direct_conversions(path.read_text(encoding="utf-8")))
    }
    assert offenders == {}
