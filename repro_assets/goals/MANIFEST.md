# repro_assets/goals — MANIFEST

Goal `.pt` files are UNTRACKED (artifact policy). They have been lost before: the
historical `task1` (L20-CW90) and `task2` (up10-CCW90) goals vanished and had to be
recovered from archived `summary.json` `goal_state` fields. This file records the
definition of every goal so any of them can be regenerated exactly.

## Common start pose

All goals below are relative to the SAME start:

    hdf5   data/mujoco/pusht/val/episode_2.hdf5
    frame  45
    CV     cx = 70.42488544392116
           cy = 66.95126866392845
           theta_deg = 59.14822653038715
    preset SIM_RED, resolution 128

## Goals

| file | cx | cy | theta_deg | dx px | dy px | dtheta deg |
|---|---|---|---|---|---|---|
| `sim_ep2f45_left15_ccw30_goal.pt` | 55.424885444 | 66.951268664 | 29.148226530 | -15 | +0 | -30 |
| `sim_ep2f45_left15_cw30_goal.pt` | 55.424885444 | 66.951268664 | 89.148226530 | -15 | +0 | +30 |
| `sim_ep2f45_left20_ccw45_goal.pt` | 50.424885444 | 66.951268664 | 14.148226530 | -20 | +0 | -45 |
| `sim_ep2f45_left20_cw45_goal.pt` | 50.424885444 | 66.951268664 | 104.148226530 | -20 | +0 | +45 |
| `sim_ep2f45_left20_cw90_goal.pt` | 50.424885444 | 66.951268664 | 149.148226530 | -20 | +0 | +90 |
| `sim_ep2f45_left30_cw100_goal.pt` | 40.424885444 | 66.951268664 | 159.148226530 | -30 | +0 | +100 |
| `sim_ep2f45_left25_up5_cw100_goal.pt` | 45.424885444 | 61.951268664 | 159.148226530 | -25 | -5 | +100 |

Sign convention: `dx<0` = left on screen; `dtheta>0` = clockwise on screen.

## Regeneration

    cx = start_cx + dx ;  cy = start_cy + dy ;  theta_deg = start_theta + dtheta
    theta_rad = radians(theta_deg) ; sin_theta = sin(theta_rad) ; cos_theta = cos(theta_rad)
    state = float32 tensor([cx, cy, sin_theta, cos_theta])
    resolution = 128
    meta = {source, start_cv, task}

`scripts/mint_sim_goal.py` CANNOT produce these: it only reads a pose out of a real
frame (`--hdf5 --frame`); it has no "offset by (dx,dy,dtheta)" mode. These are synthetic
offset goals and must be written directly.

## Task mapping

| task | goal file | note |
|---|---|---|
| task1 (ADJUSTED, 2026-08-11) | `sim_ep2f45_left25_up5_cw100_goal.pt` | L25-U5-CW100: the L30 goal shifted +5px right / 5px up at the user's request. cx=45.42 is back inside the demonstrated envelope (all-time min 42.79). |
| task1 (2026-08-07, superseded) | `sim_ep2f45_left30_cw100_goal.pt` | L30-CW100. **cx=40.42 is OUTSIDE the demonstrated envelope** (T never reached cx<=40.42 in 4230 archived+current frames; all-time min 42.79). Chosen knowingly; theta has 20.85 deg of wrap margin. |
| task1 (historical) | `sim_ep2f45_left20_cw90_goal.pt` | L20-CW90, rebuilt 2026-08-07 from archived `goal_state` (exact match). Superseded. |
| task2 (historical) | MISSING | up10-CCW90: cx=70.424885444 cy=56.951268664 theta=-30.851773470 |
| task3 | `sim_ep2f45_left15_cw30_goal.pt` | |
| task4 | `sim_ep2f45_left20_cw45_goal.pt` | |
| task5 | `sim_ep2f45_left15_ccw30_goal.pt` | |
| task6 | `sim_ep2f45_left20_ccw45_goal.pt` | |

## Real domain (CHANGED 2026-11-12)

Not an offset of the common start above: a goal of the real PushT world model
`outputs/pusht_real/checkpoints/pusht_real.ckpt`, preset REAL, resolution 128.

| task | goal file | cx | cy | theta_deg | note |
|---|---|---|---|---|---|
| ours_medium_up11, ours_medium_up11_train30 (`collect/teleop_wm.py`) | `ours_medium_up11_goal.pt` | 64.0 | 59.0 | 25.0 | starts around (60, 71) at about -155 deg (`reset_sets/ours_medium_up11_bank`, `reset_sets/ours_medium_up11_train30_bank`); rotate the T 180 deg and push it up into the outline. Byte copy of `outputs/diagnostics/medium_center_20261029/ours_medium_up11_goal.pt` (its `meta` still names the model by its old path) |

## Angle hazard

Avoid goals whose `theta_deg` lands within ~15 deg of the +-180 wrap. Precedent: the old
"medium" task (theta=178) was retired for exactly this. The CV-ICP estimator also has a
known +-90/180 relabel failure mode whose fix (filled-T IoU tiebreaker) was validated but
never landed — a relabel at the goal makes the reward see cos(180)=-1, i.e. the planner is
maximally punished for being correct.
