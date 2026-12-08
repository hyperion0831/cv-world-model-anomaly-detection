"""scripts/data_collection/keyboard_control_aloha.py: the --difficulty levels of the real-robot rollouts (easy / medium / hard) -> start set.
The three levels are checked against the rollout package when it is present (rollout/pusht/, not in git); the rest needs no package."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "data_collection"))
from keyboard_control_aloha import DIFFICULTY_RANGE, DIFFICULTY_STARTS, resolve_starts  # noqa: E402

BUNDLE = REPO / "rollout" / "pusht"
CENTRE = (60.0, 71.0, -155.0)
# level -> (pixel half-range, degree half-range, number of starts) as documented in ROLLOUT.md
EXPECTED = {"easy": (5.0, 15.0, 20), "medium": (5.0, 30.0, 20), "hard": (10.0, 30.0, 15)}


def _bundle(tmp_path: Path) -> Path:
    for f in DIFFICULTY_STARTS.values():
        (tmp_path / f).write_text(json.dumps({"home_m": [0, 0, 0, 0], "draws": []}))
    return tmp_path


def test_levels_are_consistent():
    assert list(DIFFICULTY_STARTS) == ["easy", "medium", "hard"]
    assert set(DIFFICULTY_RANGE) == set(DIFFICULTY_STARTS)
    assert DIFFICULTY_STARTS["easy"] == "starts.json"            # the old default must stay the default


def test_default_is_easy_and_levels_pick_their_file(tmp_path):
    b = _bundle(tmp_path)
    assert resolve_starts(b, None, None) == (b / "starts.json", "easy")
    for level, name in DIFFICULTY_STARTS.items():
        assert resolve_starts(b, None, level) == (b / name, level)


def test_custom_starts_and_conflicts(tmp_path):
    b = _bundle(tmp_path)
    assert resolve_starts(b, str(b / "starts_medium.json"), None) == (b / "starts_medium.json", "custom")
    with pytest.raises(SystemExit, match="not both"):
        resolve_starts(b, str(b / "starts.json"), "hard")


def test_missing_file_is_refused_with_a_hint(tmp_path):
    b = _bundle(tmp_path)
    (b / "starts_medium.json").unlink()
    with pytest.raises(SystemExit, match="starts_medium.json.*medium level needs it"):
        resolve_starts(b, None, "medium")
    with pytest.raises(SystemExit, match="not found"):
        resolve_starts(b, str(b / "nope.json"), None)


@pytest.mark.skipif(not (BUNDLE / "starts.json").exists(), reason="rollout package not present")
@pytest.mark.parametrize("level", list(EXPECTED))
def test_package_start_files_match_the_documented_ranges(level):
    dpos, ddeg, n = EXPECTED[level]
    path, _ = resolve_starts(BUNDLE, None, level)
    P = np.array([d["T_start"] for d in json.loads(path.read_text())["draws"]])
    assert len(P) == n
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0  # noqa: E731
    assert np.abs(P[:, 0] - CENTRE[0]).max() <= dpos + 1e-6
    assert np.abs(P[:, 1] - CENTRE[1]).max() <= dpos + 1e-6
    assert np.abs(wrap(P[:, 2] - CENTRE[2])).max() <= ddeg + 1e-6
