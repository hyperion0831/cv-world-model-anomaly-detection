"""Mint a goal .pt from a stored MuJoCo sim episode frame.

Reads a stored `obs/images/top_pov` frame from
a sim-collected hdf5 (data/mujoco/pusht schema), runs the CV labeler with the
SIM_RED preset, and persists the same goal payload schema that
PushTWMEnv.load_goal consumes (cx, cy, sin_theta, cos_theta, theta_deg).

Extras over the real-domain script:
  - meta.env_state carries the MuJoCo ground-truth T pose (x, y, z, quat wxyz)
    of the goal frame, enabling ground-truth success evaluation.

HARD precondition: CV must succeed on the goal frame (the goal IS the reward
target); fails loudly otherwise.

Usage:
    python scripts/mint_sim_goal.py \
        --hdf5 data/mujoco/pusht/val/episode_3.hdf5 --frame 250 \
        --out repro_assets/goals/sim_val3_f250.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.cv_labeler import CVLabeler  # noqa: E402
from env.state_viz import render_state_on_image  # noqa: E402

RESOLUTION = 128


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", required=True, help="sim episode hdf5 path")
    parser.add_argument("--frame", type=int, required=True, help="frame index")
    parser.add_argument("--out", required=True, help="output goal .pt path")
    parser.add_argument("--preset", default="SIM_RED", help="CV HSV preset")
    args = parser.parse_args()

    with h5py.File(args.hdf5, "r") as f:
        n_frames = f["obs/images/top_pov"].shape[0]
        assert 0 <= args.frame < n_frames, (
            f"frame {args.frame} out of range [0, {n_frames})"
        )
        rgb_u8 = f["obs/images/top_pov"][args.frame]  # (128,128,3) uint8, RGB
        env_state = f["env_state"][args.frame]  # (7,) T pos+quat ground truth

    assert rgb_u8.shape == (RESOLUTION, RESOLUTION, 3), rgb_u8.shape

    labeler = CVLabeler(preset=args.preset, resolution=RESOLUTION)
    result = labeler.label(rgb_u8)

    if not result.success:
        raise RuntimeError(
            f"CV failed on goal frame {args.hdf5}:{args.frame} — cannot mint goal.\n"
            f"contour_count={result.contour_count} "
            f"contour_area={result.contour_area:.1f} "
            f"icp_residual={result.icp_residual}\n"
            f"Pick a different frame or recalibrate the {args.preset} preset."
        )

    # Quality gates from G0: partially-visible T frames flip ICP branches
    # (95% flip rate out-of-FOV); icp_residual > nonflip-p99 marks low
    # confidence. A goal IS the reward target — hard-fail on both.
    gx, gy = float(env_state[0]), float(env_state[1])
    if abs(gx) > 0.17 or abs(gy) > 0.17:
        raise RuntimeError(
            f"goal frame T at ({gx:+.3f},{gy:+.3f}) m is outside the fully-"
            f"visible FOV bound (|x|,|y|<=0.17) — CV pose untrustworthy there."
        )
    if result.contour_area < 450 or result.icp_residual > 0.55:
        raise RuntimeError(
            f"goal frame CV quality too low: contour_area="
            f"{result.contour_area:.0f} (need >=450), icp_residual="
            f"{result.icp_residual:.3f} (need <=0.55)."
        )

    state_vec = torch.tensor(
        [result.cx, result.cy, result.sin_theta, result.cos_theta],
        dtype=torch.float32,
    )
    payload = {
        "state": state_vec,
        "cx": float(result.cx),
        "cy": float(result.cy),
        "sin_theta": float(result.sin_theta),
        "cos_theta": float(result.cos_theta),
        "theta_rad": float(result.theta_rad),
        "theta_deg": float(result.theta_deg),
        "resolution": RESOLUTION,
        "meta": {
            "preset": args.preset,
            "hsv_lower": labeler.hsv_lower.tolist(),
            "hsv_upper": labeler.hsv_upper.tolist(),
            "source_hdf5": str(args.hdf5),
            "source_frame": int(args.frame),
            "contour_area": float(result.contour_area),
            "icp_residual": float(result.icp_residual),
            "env_state": [float(v) for v in env_state],
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)

    overlay = render_state_on_image(
        rgb_u8,
        cx=result.cx,
        cy=result.cy,
        sin_theta=result.sin_theta,
        cos_theta=result.cos_theta,
        color=(0, 220, 0),
        label="goal",
    )
    upscaled = cv2.resize(
        overlay, (overlay.shape[1] * 4, overlay.shape[0] * 4),
        interpolation=cv2.INTER_NEAREST,
    )
    overlay_path = out_path.with_suffix(".overlay.png")
    cv2.imwrite(str(overlay_path), cv2.cvtColor(upscaled, cv2.COLOR_RGB2BGR))

    print("=" * 60)
    print("SIM GOAL MINTED")
    print("=" * 60)
    print(f"source:        {args.hdf5}:{args.frame}")
    print(f"preset:        {args.preset}")
    print(f"cx, cy:        ({result.cx:.3f}, {result.cy:.3f}) px")
    print(
        f"theta_deg:     {result.theta_deg:+.3f}  "
        f"(sin {result.sin_theta:+.4f}, cos {result.cos_theta:+.4f})"
    )
    print(f"contour area:  {result.contour_area:.1f} px")
    print(f"ICP residual:  {result.icp_residual:.4f}")
    print(f"gt env_state:  {np.round(env_state, 4).tolist()}")
    print(f"goal .pt:      {out_path}")
    print(f"overlay PNG:   {overlay_path}")


if __name__ == "__main__":
    main()
