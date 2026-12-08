#!/bin/bash
# collect.sh STAGE NW [WID0] -- NW collection workers of mpcollect.py on this machine (RTX 5090), sharing the claim queue
# <MP>/out/<STAGE>.  Every worker runs inside a restart loop: SAPIEN's head-camera render hangs now and then on this machine and the
# 90 s step watchdog then kills the worker (the claimed job goes back to the queue); the loop starts a new one.  A worker that ends on
# its own (queue empty / STOP / render device unusable) writes DONE_<stage>_w<wid>_<host>, which ends its loop.
# Stop: touch <MP>/out/<STAGE>/STOP (every worker finishes its episode and exits).  Logs: <MP>/logs/local_<STAGE>_w<wid>_<ts>.log
# usage: setsid nohup bash collect.sh main 8 > <MP>/logs/collect_main.out 2>&1 < /dev/null &
set -u
STAGE=$1; NW=$2; WID0=${3:-900}          # WID0: first worker id (another batch of workers next to a running one: 920, ...)
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/env.sh
export MP_OUT=$MP/out/$STAGE
mkdir -p $MP/logs $MP_OUT
[ -f $MP_OUT/jobs_$STAGE.json ] || { echo "no $MP_OUT/jobs_$STAGE.json -- run mpcollect.py plan first"; exit 1; }
TS=$(date +%m%d_%H%M%S); HOST=$(uname -n)
echo "[$(date '+%m-%d %H:%M:%S')] local $STAGE: $NW workers | code md5 $(cd $HERE && md5sum mp_sim.py mpcollect.py ws_85.json | cut -c1-8 | tr '\n' ' ')"
cd $RT
for w in $(seq 0 $((NW - 1))); do
  WID=$((WID0 + w))
  (
    n=0
    rm -f "${MP_OUT:?}/DONE_${STAGE:?}_w${WID:?}_${HOST:?}"
    while [ ! -e $MP_OUT/STOP ]; do
      $P -u $HERE/mpcollect.py worker --stage $STAGE --wid $WID >> $MP/logs/local_${STAGE}_w${WID}_$TS.log 2>&1
      rc=$?
      [ -e "$MP_OUT/DONE_${STAGE}_w${WID}_${HOST}" ] && break
      n=$((n + 1))
      echo "[$(date '+%m-%d %H:%M:%S')] worker $w (wid $WID) ended rc=$rc without DONE: restart $n"
      [ $n -ge 300 ] && break
      sleep 5
    done
    echo "[$(date '+%m-%d %H:%M:%S')] worker $w loop ends ($(cat "$MP_OUT/DONE_${STAGE}_w${WID}_${HOST}" 2>/dev/null))"
  ) &
  echo $! >> $MP/logs/local_${STAGE}_$TS.pids
  sleep 4
done
echo "supervisor loops: $(tr '\n' ' ' < $MP/logs/local_${STAGE}_$TS.pids) (pid file $MP/logs/local_${STAGE}_$TS.pids)"
wait
echo "[$(date '+%m-%d %H:%M:%S')] local $STAGE ended"
