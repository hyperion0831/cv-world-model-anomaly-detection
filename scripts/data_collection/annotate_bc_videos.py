#!/usr/bin/env python
"""Draw the task onto the raw videos of pusht_bc_policy_aloha.py runs: videos/N/0.mp4 -> videos/N/annotated.mp4.

The same overlay as the live "BC policy" window: green = the T's start pose, red = the target, dots = the commanded
grippers, the WM's crop (white dashes), and per step the T's error to the target from policy_log/episode_N.npz. The raw
video starts when c was pressed and runs at 30 fps; the policy log is one row per step, nominally 3 frames per step,
more when the loop ran below 10 Hz, so the steps are spread evenly over the video. The raw 0.mp4 is never modified.

Episodes recorded by the current BC script already get annotated.mp4 while they run (10 fps, from the live window);
this script is for the earlier ones, and skips any episode that has it (--force redoes them).

usage (the iws env, from the repo root):
  python scripts/data_collection/annotate_bc_videos.py data/real_bc_runs/20261006 [--bundle DIR] [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keyboard_control_aloha import FREQUENCY, draw_task, load_bundle, put_text   # noqa: E402

GOAL_VIDEO = "annotated.mp4"


def bundle_of(rec: dict, override: str | None) -> str:
    """--bundle, else the bundle the episode was run with (logged; older logs only have the ckpt, <bundle>/bc.pt)."""
    if override:
        return override
    if rec.get("bundle"):
        return rec["bundle"]
    return str(Path(rec["ckpt"]).parent)


def annotate(run: Path, rec: dict, bundle: dict) -> str:
    ep = rec["episode"]
    src, dst = run / "videos" / str(ep) / "0.mp4", run / "videos" / str(ep) / GOAL_VIDEO
    log_path = run / "policy_log" / f"episode_{ep}.npz"
    log = dict(np.load(log_path)) if log_path.exists() else None
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # frames per policy step: 3 at 10 Hz, more when the loop ran slow -- spread the logged steps over the whole video
    per_step = n_frames / len(log["t"]) if log is not None and len(log["t"]) and n_frames > 0 else fps / FREQUENCY
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    tmp = dst.with_suffix(".tmp.mp4")
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    while True:
        ok, frame = cap.read()                 # BGR, as draw_task expects
        if not ok:
            break
        lines = [f"episode {ep}  start pose {rec['start_draw']}  {rec['ended']} ({rec['steps']} steps)"]
        cmd = None
        if log is not None and len(log["t"]):
            i = min(int(n / per_step), len(log["t"]) - 1)
            cmd = log["cmd_world"][i]
            pe, ae = float(log["pos_err"][i]), float(log["ang_err"][i])
            lines.append(f"step {int(log['t'][i])}  " + (f"pos {pe:.1f}px ang {ae:.1f}deg" if np.isfinite(pe) else "T not detected")
                         + ("  SUCCESS" if log["success"][i] else ""))
        draw_task(frame, rec["start_pose"], bundle["goal"], cmd, bundle["calib_A"], bundle["calib_c"], cam=bundle["cam"])
        put_text(frame, lines)
        out.write(frame)
        n += 1
    cap.release()
    out.release()
    if n == 0:
        tmp.unlink(missing_ok=True)
        return f"episode {ep}: no frames in {src}"
    tmp.replace(dst)
    return f"episode {ep}: {n} frames -> {dst}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="output dir(s) of pusht_bc_policy_aloha.py (holding episodes.jsonl)")
    ap.add_argument("--bundle", default=None, help="the task bundle; default: the one logged with each episode")
    ap.add_argument("--force", action="store_true", help=f"redo episodes that already have {GOAL_VIDEO}")
    args = ap.parse_args()
    bundles: dict = {}
    for run in map(Path, args.runs):
        recs = {}
        for line in (run / "episodes.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["episode"]] = r                  # the last record of an episode id wins
        for ep in sorted(recs):
            rec = recs[ep]
            if not (run / "videos" / str(ep) / "0.mp4").exists():
                print(f"episode {ep}: no raw video, skipped")
                continue
            if (run / "videos" / str(ep) / GOAL_VIDEO).exists() and not args.force:
                print(f"episode {ep}: has {GOAL_VIDEO}, skipped")
                continue
            b = bundle_of(rec, args.bundle)
            if b not in bundles:
                bundles[b] = load_bundle(b)
            print(annotate(run, rec, bundles[b]), flush=True)


if __name__ == "__main__":
    main()
