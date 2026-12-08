#!/usr/bin/env bash
# rm_server.sh start [server args] | stop -- the mp Robometer LoRA ($MP_RM_CKPT, a merged checkpoint) on
# $MP_RM_SOCK, frames upsampled to 256 (as trained): the reward of the mp DICE-RL run, of its dataset relabel and of its evaluations.
# `start --backend dummy` = no model (plumbing tests). Needs the Robometer code tree and its python ($ROBOMETER_DIR, $ROBOMETER_PY) and ~10 GB of GPU memory. Log / pid: $MP_RL_DIR/logs.
set -u
source "$(dirname "$(readlink -f "$0")")/paths.sh"
L=$MP_RL_DIR/logs; mkdir -p "$L"
case "${1:-start}" in
  start)
    if [ -S "$MP_RM_SOCK" ] && [ -f "$L/rm_server.pid" ] && kill -0 "$(cat "$L/rm_server.pid")" 2>/dev/null; then echo "already up (pid $(cat "$L/rm_server.pid"))"; exit 0; fi
    [ -x "$ROBOMETER_PY" ] || { echo "no Robometer python at $ROBOMETER_PY (set ROBOMETER_DIR / ROBOMETER_PY)"; exit 1; }
    [ -d "$MP_RM_CKPT" ] || { echo "no mp LoRA checkpoint at $MP_RM_CKPT (set MP_RM_CKPT)"; exit 1; }
    : > "$L/rm_server.log"
    ( cd "$REPO" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$ROBOMETER_DIR CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} exec setsid "$ROBOMETER_PY" -u \
        rl/reward/robometer_server.py --model-path "$MP_RM_CKPT" --sock "$MP_RM_SOCK" --upsample 256 "${@:2}" ) >> "$L/rm_server.log" 2>&1 &
    P=$!                                            # the subshell execs setsid, which execs python: the same pid
    for i in $(seq 1 200); do grep -q "listening on" "$L/rm_server.log" && break; kill -0 $P 2>/dev/null || break; python3 -c "import time; time.sleep(3)"; done
    kill -0 $P 2>/dev/null && grep -q "listening on" "$L/rm_server.log" && tr '\0' ' ' < /proc/$P/cmdline | grep -q "robometer_server.py" \
      || { echo "server not up"; tail -n 20 "$L/rm_server.log"; exit 1; }
    echo $P > "$L/rm_server.pid"; echo "ready (pid $P, $MP_RM_SOCK)" ;;
  stop) [ -f "$L/rm_server.pid" ] && kill "$(cat "$L/rm_server.pid")" 2>/dev/null; rm -f "$L/rm_server.pid"; echo stopped ;;
  *) echo "usage: rm_server.sh start|stop"; exit 2 ;;
esac
