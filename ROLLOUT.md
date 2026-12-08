# Real-robot rollout (PushT)

## Setup
1. Check out this branch.
2. Copy the rollout package to `rollout/` at the repo root. It is not in git.
   - `rollout/pusht/` holds the BC, goal, units, calibration, start poses and `TASK.md` (the task description).
   - RL checkpoints are not in the package.
3. Self-check without the robot: `python rollout/check_package.py`

## 1. Test the BC (the BC every RL checkpoint was trained on)
```bash
python scripts/data_collection/pusht_bc_policy_aloha.py
```
- **BC:** always `rollout/pusht/bc.pt` (30 demos, state_3000).
- **Start poses / difficulty:** `--difficulty easy|medium|hard` (both scripts; default `easy`). See "Difficulty" below.

## Difficulty (start-pose range)
Only the randomization range of the T's start pose changes; the goal, the success test and the policies do not. All levels are around the start centre (60, 71) px, −155° in the 128 × 128 policy image (1 px ≈ 0.96 cm horizontally, 0.61 cm vertically).

| `--difficulty` | Range | Starts | File in `rollout/pusht/` |
|---|---|---|---|
| `easy` (default) | ±5 px, ±15° | 20 | `starts.json` |
| `medium` | ±5 px, ±30° | 20 | `starts_medium.json` |
| `hard` | ±10 px, ±30° | 15 | `starts_full_test15.json` (the held-out test starts of the BC / RL evaluation) |

```bash
python scripts/data_collection/pusht_bc_policy_aloha.py --difficulty medium
python scripts/data_collection/pusht_rl_policy_aloha.py --ckpt /path/to/model_step_40000.pth --difficulty hard
```
- **Start-up line:** `difficulty medium (+-5 px / +-30 deg): 20 starts from .../starts_medium.json`.
- **Output folder:** `easy` keeps the old default; `medium` / `hard` append `_medium` / `_hard` (e.g. `data/real_rl_runs/on_model_step_40000_hard/`). Not with `-o`.
- **Per episode:** `episodes.jsonl` records `difficulty` (`custom` with `--starts`), `starts` and `start_draw`.
- **Another file:** `--starts <json>`; it cannot be combined with `--difficulty`.
- **`starts file not found`:** the package in `rollout/pusht/` is older than 2026-11-08 and lacks `starts_medium.json`; copy it there.
- **Change a level or add one:**
  1. Make a starts json like `starts.json` (`home_m` + `draws[].T_start = [cx, cy, deg]`; the recipe is in its `recipe` field).
  2. Put it in `rollout/pusht/`.
  3. Edit `DIFFICULTY_STARTS` (file) and `DIFFICULTY_RANGE` (start-up text) at the top of `scripts/data_collection/keyboard_control_aloha.py`; `--difficulty` takes its choices from them.
  4. `python rollout/check_package.py`.

## 2. Run an RL checkpoint
```bash
python rollout/check_package.py --ckpt /path/to/model_step_40000.pth      # optional: checks it belongs to this BC
python scripts/data_collection/pusht_rl_policy_aloha.py --ckpt /path/to/model_step_40000.pth
```
- **Checkpoints:** `model_step_<N>.pth` of the runs trained on this BC (`rollout/pusht/rl/`), N = 2000 … 40000.
  - Copy the ones you need anywhere and switch by changing `--ckpt`.
- **Wrong checkpoints are refused:** a checkpoint trained on another BC or for another goal will not run.
- **`--strategy`:**
  - `max_q_min` (default): the best of `--num-samples 16` candidates, as judged by the critic.
  - `standard`: one sample.
  - `base`: only the checkpoint's frozen BC.

## During an episode (both scripts)
- `n`: next start pose; place the T on the green outline.
- `h`: grippers to HOME.
- `c`: run.
- `s`: stop and save.
- `backspace`: drop the episode.
- `q`: quit.

An episode stops by itself on success (≤ 4 px and ≤ 6° from the red target) or after 400 steps (`--cap`). Logs go to `data/real_bc_runs/<date>/` or `data/real_rl_runs/<run name>/` (`episodes.jsonl`, recordings; `_medium` / `_hard` appended for those levels).

## Workstation additions (merged from the robot workstation, 2026-11-07)
Step-by-step operator guide (Chinese): [scripts/data_collection/REAL_ALOHA_ROLLOUT.md](scripts/data_collection/REAL_ALOHA_ROLLOUT.md); teleop data collection: [REAL_ALOHA.md](scripts/data_collection/REAL_ALOHA.md).

- **Safety layer** (`scripts/data_collection/rollout_safety.py`, limits in `rollout_safety.json`, `--safety` for another file): per-arm xy box (commands clipped, stop if the wrist is > 3 cm outside), per-joint current limits, the stop pedal `s`, a motor-fault check before every start, and a time-limited shutdown so `q` really exits.
- **Real-time chunking** (`rl/dice/rtc.py`, `ChunkExecutor`): the 4-step chunk is re-queried every 2 steps and the overlap step blends old and new 50/50.
  - `--rtc-exec N`: steps between queries; 0 = the old execute-the-whole-chunk schedule.
  - `--rtc-mode blend|new`, `--rtc-blend W`: how the overlap step is formed.
  - The real-robot scripts default to `--rtc-exec 2 --rtc-blend 0.5`; `rl/dice/evaluate_wm.py` and `rl/dice/evaluate_residual.py --env wm` default to off.
- **Inference latency:** timed at start-up (mean / p95 / max against the 100 ms cycle). Per step it goes to `policy_log/episode_N.npz` (`infer_ms`, `busy_ms`), per episode to `episodes.jsonl` (`infer_ms_*`, `busy_ms_*`, `overrun_cycles`).
- **Joint current** (`interactive_world_sim/real_world/joint_effort.py`): the puppet's `joint_states.effort` (mA) is written to `obs/joint_effort` in the hdf5 and to `effort` in the npz, and summarised per episode (`effort_abs_max`, `effort_abs_mean`, `effort_arm_abs_max`).
- **RL output folders:** `model_step_N.pth` runs go to `data/real_rl_runs/<its folder>_model_step_N/` (e.g. `on_model_step_40000`), so `rl/on/` and `rl/off/` do not share a folder.
- **Self-check with `rollout/` as a symlink:** `PYTHONPATH=$PWD/scripts/data_collection python rollout/check_package.py ...` (the script resolves its path through the link).
- Tests: `pytest tests/rl` (RTC schedule, safety limits, effort helpers).
