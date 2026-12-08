"""interactive_world_sim/real_world/joint_effort.py: reading, summarising and displaying the torque proxy."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from interactive_world_sim.real_world.joint_effort import (arm_joint_mask, effort_summary, effort_text,  # noqa: E402
                                                           read_effort)


def test_read_effort_takes_the_latest_sample_and_tolerates_absence():
    hist = np.arange(3 * 14, dtype=np.float32).reshape(3, 14)        # the ring buffer's history, latest last
    assert read_effort({"curr_joint_effort": hist}).tolist() == hist[-1].tolist()
    assert np.isnan(read_effort({"curr_joint_pos": np.zeros((1, 14))})).all()


def test_arm_mask_excludes_the_grippers():
    m = arm_joint_mask(14)
    assert m.sum() == 12 and not m[6] and not m[13]


def test_summary_uses_arm_joints_only_and_handles_nan():
    e1 = np.zeros(14); e1[6] = 900.0; e1[2] = -120.0                 # a loaded gripper must not count
    e2 = np.zeros(14); e2[9] = 300.0
    s = effort_summary([e1, e2, None])
    assert s["effort_arm_abs_max"] == 300.0
    assert s["effort_abs_max"][6] == 900.0 and s["effort_abs_max"][2] == 120.0
    assert s["effort_abs_mean"][9] == 150.0
    assert effort_summary([]) == dict(effort_abs_max=None, effort_abs_mean=None, effort_arm_abs_max=None)
    assert effort_summary([np.full(14, np.nan)])["effort_arm_abs_max"] is None


def test_overlay_text():
    e = np.zeros(14); e[1] = -250.0; e[8] = 40.0; e[13] = 999.0
    assert effort_text(e) == "|I| max mA  arm0 250  arm1 40"
    assert effort_text(np.full(14, np.nan)) == "|I| n/a"
