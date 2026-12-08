#!/usr/bin/env bash
# One command: Robometer-4B reward panel + teleop (2026-10-15, user: "一个bash就跑").
#   bash collect/run_teleop_robometer.sh bottle                 RoboTwin bottle teleop, 25-start ring (collect/run_teleop_slow25.sh), adjust_bottle_wm
#   bash collect/run_teleop_robometer.sh pusht-easy|pusht-medium|pusht-real      PushT teleop (collect/teleop_wm.py --task easy|medium|ours_medium_up11)
#     CHANGED (2026-11-12): pusht-real = the up11 task on the real model outputs/pusht_real, in its OURS policy units, box 4 px / 6 deg
#     (as collect/run_teleop_up11.sh; saves land in data/wm_demos/ours_medium_up11 unless --out); pusht-ours-v1/v2 removed (folders deleted)
# Anything after the task name goes to the teleop (e.g. --seed 7, --rm_prompt 'text', --script ...). The panel starts ON (--robometer is added);
# keys inside the teleop: m panel on/off, p next prompt.
# The reward server (Robometer's own env: torch 2.8 / py3.10, it cannot be imported in iws) is started here when none is running, waited for
# (~30 s for the 8.9 GB model), and stopped again when the teleop exits; a server that was already running is reused and left alone.
# Env: CKPT (bottle WM, default adjust_bottle_wm.ckpt, the only bottle WM since 10-17), OUT (bottle takes, default teleop_awm25),
#      RM_BACKEND=dummy (no model, plumbing), RM_WAIT (seconds to wait, default 180).
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
R=$PWD
TASK=${1:-}; [ -n "$TASK" ] && shift
case "$TASK" in
  bottle|pusht-easy|pusht-medium|pusht-real) ;;   # CHANGED (2026-11-12): pusht-ours-v1/v2 removed
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;   # CHANGED (2026-11-12): the header is 11 lines now
esac
SOCK=${SOCK:-/tmp/foundation_reward.sock}; PIDF=/tmp/foundation_reward.pid; LOG=/tmp/foundation_reward_server.log
STARTED=""
cleanup() { if [ -n "$STARTED" ] && kill -0 "$STARTED" 2>/dev/null; then kill "$STARTED"; wait "$STARTED" 2>/dev/null; echo "[robometer] server stopped"; fi; }
trap cleanup EXIT
if [ -S "$SOCK" ] && [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "[robometer] reusing the running server (pid $(cat "$PIDF"))"
else
  BACKEND=(); [ "${RM_BACKEND:-}" = "dummy" ] && BACKEND=(--backend dummy)
  : > "$LOG"
  bash "$R/collect/run_robometer_server.sh" "${BACKEND[@]}" > "$LOG" 2>&1 &
  STARTED=$!
  echo "[robometer] starting the server (pid $STARTED, log $LOG) ..."
  for _ in $(seq 1 "${RM_WAIT:-180}"); do
    grep -q "listening on" "$LOG" 2>/dev/null && break
    kill -0 "$STARTED" 2>/dev/null || { echo "[robometer] the server died:"; tail -15 "$LOG"; STARTED=""; exit 1; }
    sleep 1
  done
  grep -q "listening on" "$LOG" || { echo "[robometer] the server did not come up in ${RM_WAIT:-180} s (see $LOG)"; exit 1; }
  echo "[robometer] server ready"
fi
export PYTHONPATH=$R:$R/external/dice-rl:$R/external/gym-aloha MUJOCO_GL=egl
unset PYOPENGL_PLATFORM
PY=/home/yiru/Downloads/yes/envs/iws/bin/python
case "$TASK" in
  # CHANGED (2026-10-18): the grip WM was deleted 10-17 -> adjust_bottle_wm.ckpt; new takes go to their own dir (OUT)
  bottle)         bash "$R/collect/run_teleop_slow25.sh" --ckpt "${CKPT:-$R/outputs/robotwin_wm/ee8_slow_s20260924/adjust_bottle_default/adjust_bottle_wm.ckpt}" \
                    --out "${OUT:-$R/outputs/robotwin_wm/ee8_slow_s20260924/teleop_awm25}" --robometer "$@" ;;
  pusht-easy)     "$PY" -m collect.teleop_wm --task easy --robometer "$@" ;;
  pusht-medium)   "$PY" -m collect.teleop_wm --task medium --robometer "$@" ;;
  # CHANGED (2026-11-12): real_centre1 (deleted camera-1 model) -> ours_medium_up11 (policy units from its TASKS entry)
  pusht-real)     "$PY" -m collect.teleop_wm --task ours_medium_up11 --pos_tol 4 --ang_tol 6 --robometer "$@" ;;
esac
