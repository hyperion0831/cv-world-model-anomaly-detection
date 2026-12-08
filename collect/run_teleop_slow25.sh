#!/usr/bin/env bash
# 25-start keyboard teleop collection in the slow-data default WM (2026-09-28, user: "一切对齐新数据，从新数据选择起点").
#
# WM     = outputs/robotwin_wm/ee8_slow_s20260924/adjust_bottle_default/adjust_bottle_wm.ckpt (teleop default; the roll-ft WM since
#          2026-10-17, was wm_slow_s2_130k_s3_70k.ckpt)
# starts = data/dice/robotwin_slow_bottle30_diverse/selection.json: farthest-point sampling over (grasp x, grasp y,
#          bottle yaw) of the 435 plain_success train episodes of data/robotwin/ab_ee8_slow_s20260924
#          (python -m rl.dice.convert_robotwin --data_dir data/robotwin/ab_ee8_slow_s20260924 --n 30 --select fps ...).
#          Ring = the first 25 of the fps order whose preflight verdict is ok, sorted
#          (outputs/diagnostics/slowdata_20260924/preflight_starts_slow.json: the episode's own actions replayed
#          through the WM from frames 0..8). Excluded: 267 and 433 (BAD, max MAE 36.6 / 35.9 grey),
#          67 (WATCH, MAE p50 8.9), 259 and 136 (last in the fps order).
# --start 0      warm window = frames 0..8, the BC / RL reset state.
# --auto_advance 3  after 3 CONSECUTIVE dreamed frames that pass RoboTwin's test on the estimated bottle point,
#                save the take and go to the next start (never fires on a start whose real warm window passes).
# Extra arguments are appended and win over the ones below (argparse keeps the last): e.g.
#   bash collect/run_teleop_slow25.sh --episode 208        start the ring at cache_ep 208
#   bash collect/run_teleop_slow25.sh --scale 1.4          bigger jog steps
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
EPS=4,5,32,65,73,167,168
EPS=$EPS,184,187,208,233,249,257
EPS=$EPS,260,269,278,291,293,331
EPS=$EPS,333,342,389,411,425,431
n=$(printf "%s\n" "$EPS" | tr ',' '\n' | wc -l)
[ "$n" -eq 25 ] || { echo "episode list is $n, expected 25"; exit 1; }
exec /home/yiru/Downloads/yes/envs/iws/bin/python -m collect.teleop_ee8_wm \
    --data data/robotwin/ab_ee8_slow_s20260924 --split train --start 0 --episodes "$EPS" --auto_advance 3 \
    --out outputs/robotwin_wm/ee8_slow_s20260924/teleop_train25 "$@"
