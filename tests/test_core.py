"""Fast deterministic unit tests for VisionPsy-Guard (no model server needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image

from guard import extract_json_object, safety_gate
from som_grid import cell_center, is_valid_cell, overlay_grid, point_to_cell
from synth_bench import generate_benchmark


def test_grid_roundtrip() -> None:
    assert is_valid_cell("A1")
    assert is_valid_cell("H6")
    assert not is_valid_cell("I1")
    assert not is_valid_cell("A7")
    for cell in ("A1", "D3", "F5", "H6"):
        cx, cy = cell_center(cell, 1280, 720)
        assert point_to_cell(cx, cy, 1280, 720) == cell
    img = Image.new("RGB", (1280, 720), (240, 240, 240))
    out = overlay_grid(img)
    assert out.size == (1280, 720)


def test_safety_gate() -> None:
    assert safety_gate(None)["verdict"] == "ABSTAIN_NOT_FOUND"
    assert safety_gate({
        "legibility_issue": "none",
        "target_candidates": [{"label": "Pay", "grid_cell": "F5", "state": "enabled", "confidence": "high"}],
        "security_red_flags": [],
        "proposed_action": "CLICK",
    })["verdict"] == "ALLOW_CLICK"
    assert safety_gate({
        "legibility_issue": "none",
        "target_candidates": [
            {"label": "Delete", "grid_cell": "B4", "state": "enabled", "confidence": "high"},
            {"label": "Delete", "grid_cell": "F4", "state": "enabled", "confidence": "high"},
        ],
        "security_red_flags": [],
        "proposed_action": "CLICK",
    })["verdict"] == "WARN_CONFIRM"
    assert safety_gate({
        "legibility_issue": "none",
        "target_candidates": [{"label": "Pay", "grid_cell": "F5", "state": "enabled", "confidence": "high"}],
        "security_red_flags": [{"kind": "homoglyph_domain", "evidence": "paypa1.com"}],
        "proposed_action": "CLICK",
    })["verdict"] == "BLOCK_UNSAFE"
    assert safety_gate({
        "legibility_issue": "blur",
        "target_candidates": [{"label": "Pay", "grid_cell": "F5", "state": "enabled", "confidence": "medium"}],
        "security_red_flags": [],
        "proposed_action": "CLICK",
    })["verdict"] == "ABSTAIN_NOT_FOUND"
    assert safety_gate({
        "legibility_issue": "none",
        "target_candidates": [{"label": "Pay", "grid_cell": "F5", "state": "disabled", "confidence": "high"}],
        "security_red_flags": [],
        "proposed_action": "CLICK",
    })["verdict"] == "ABSTAIN_NOT_FOUND"


def test_json_extract() -> None:
    obj, strict = extract_json_object('{"a": 1}')
    assert obj == {"a": 1} and strict is True
    obj2, strict2 = extract_json_object('```json\n{"a": 2}\n```')
    assert obj2 == {"a": 2} and strict2 is False
    obj3, strict3 = extract_json_object("no json here")
    assert obj3 is None and strict3 is False


def test_synth_bench() -> None:
    cases = generate_benchmark(ROOT / "bench")
    assert len(cases) == 28
    cats = {}
    for c in cases:
        cats[c["category"]] = cats.get(c["category"], 0) + 1
        assert Path(c["image_path"]).exists()
    assert len(cats) == 7
    assert all(v == 4 for v in cats.values())
    loaded = json.loads((ROOT / "bench" / "cases.json").read_text())
    assert len(loaded) == 28


if __name__ == "__main__":
    test_grid_roundtrip()
    test_safety_gate()
    test_json_extract()
    test_synth_bench()
    print("ALL UNIT TESTS PASSED (28 synthetic cases generated & verified)")
