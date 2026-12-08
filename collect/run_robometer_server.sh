#!/usr/bin/env bash
# Start the zero-shot Robometer-4B reward server that the teleop panels talk to (2026-10-15).
#   bash collect/run_robometer_server.sh                    # the real model (outputs/robometer_4b, 8.9 GB, ~10 GB of GPU memory), foreground
#   bash collect/run_robometer_server.sh --backend dummy    # no model: progress = k/15 per frame, for plumbing tests
# then, in another terminal:  bash collect/run_teleop_slow25.sh --robometer      (or press m inside any teleop)
# Stop it with Ctrl-C, or from another shell:  kill $(cat /tmp/foundation_reward.pid)
# Env overrides: SOCK (default /tmp/foundation_reward.sock, <= 100 chars), ROBOMETER_MODEL (local dir or HF id), ROBOMETER_PY.
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
PY=${ROBOMETER_PY:-/mnt/slow/robometer/.venv/bin/python}
MODEL=${ROBOMETER_MODEL:-$PWD/outputs/robometer_4b}
SOCK=${SOCK:-/tmp/foundation_reward.sock}
[ -x "$PY" ] || { echo "no Robometer python at $PY (the uv env of /mnt/slow/robometer)"; exit 1; }
if [ -f /tmp/foundation_reward.pid ] && kill -0 "$(cat /tmp/foundation_reward.pid)" 2>/dev/null; then
  echo "a server is already running (pid $(cat /tmp/foundation_reward.pid)); stop it first: kill $(cat /tmp/foundation_reward.pid)"; exit 1
fi
echo $$ > /tmp/foundation_reward.pid      # a stale socket file from a crash is replaced by the server itself
exec "$PY" rl/reward/robometer_server.py --model-path "$MODEL" --sock "$SOCK" "$@"
