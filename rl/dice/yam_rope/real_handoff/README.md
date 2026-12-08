# Rope BC on the real YAM: the files besides the checkpoints (12-01)

Copies of the small files the rope BC and world model were made from, laid out as `../paths.sh` expects, so
`ROPE_BC_DIR=rl/dice/yam_rope/real_handoff/bc` resolves. Checkpoints are not in git: put `state_<N>.pt` into
`bc/runs/2026-11-30_18-49-56_42/checkpoint/` and point `ROPE_WM_CKPT` at the world model (stage 3, `epoch=5-step=20000.ckpt`).

| file | what |
|---|---|
| `bc/runs/2026-11-30_18-49-56_42/.hydra/` | training config of the BC (3000 epochs, saved every 500; RL starts from `state_2000.pt`) |
| `bc/runs/2026-11-30_18-49-56_42/delta_meta.json` | the increment action: target = state + scale x clip(a, -1, 1); scale = 10 mm in world-model units, per dim |
| `bc/data/yam_rope_bc20_top_d10/convert_meta.json` | metres -> world-model units: normalised = metres x `affine.scale` + `affine.offset`; `alignment` is the BC's frame / pose pairing |
| `bc/rollout_s2000/`, `bc/rollout_s3000/` | `summary.json` + `sheet.png`: BC `state_2000` / `state_3000` rolled out in the world model from 25 starts (20 demo starts + 5 unseen), 180 steps, 4-step chunks, no RTC |
| `rope_v2_iws/manifest.json` | the world-model dataset: conventions, split, reached range, per-step checks |
| `wm_demos/yam_rope_bc20_top/start00_v0.hdf5` | one BC demo; rows 0-8 of `/obs/images/camera_0_color` and `/action` are the real warm-up from the dataset |

## Conventions

- **Pose / action = where the fingertips actually were:** `obs/ee_actual_task` (forward kinematics of the measured follower
  joints, fingertip centre, task frame, metres), order `arm0_x, arm0_y, arm0_z, arm1_x, arm1_y, arm1_z` as in
  `manifest.json` `action.names`. The commands (`action`, `joint_action`, `obs/ee_leader_task`, `obs/follower_cmd`) are never read.
- **Training range (for clipping):** [-1, 1] in world-model units, i.e. metres in [(-1 - offset) / scale, (1 - offset) / scale].
  The world-model environment clips every command to exactly this.

  | | arm0 x | arm0 y | arm0 z | arm1 x | arm1 y | arm1 z |
  |---|---|---|---|---|---|---|
  | min (m) | 0.0993 | 0.0233 | -0.0016 | 0.1090 | -0.2236 | -0.0002 |
  | max (m) | 0.4008 | 0.2253 | 0.1028 | 0.4111 | -0.0152 | 0.1036 |

  `manifest.json` `action.reached_range_all_episodes` is up to 0.6 mm wider in y; use the table.
- **Image:** the whole 640 x 480 scene frame (`camera_0_color`) resized to 128 x 128 with `cv2.INTER_AREA`, no crop (squeezed
  horizontally). The dataset stores frames as JPEG 2000 (level 50, about 47 dB), and the demo's warm-up rows are decoded from
  it, so a fresh resize of the same raw frame matches them to about 47 dB, not bit for bit.
- **Timing:** 10 Hz, no skipped or shifted frames: frame k is paired with the pose of step k. The camera frame can be up to
  48 ms older than the joint reading of the same step (recorded, not corrected). BC: input k = (frame 8+k, pose 8+k),
  target = pose 9+k.

## Code

- Dataset builder: branch `yam`, `scripts/data_collection/build_yam_iws_dataset.py` + `interactive_world_sim/real_world/yam/iws_data.py`.
- dice-rl: `external/dice-rl` at `a3a6049`. The rope environment, BC and RL scripts are in `rl/dice/yam_rope/` on this branch.
