#!/usr/bin/env bash
# eval_watch.sh RUN_DIR [TRAINER_PID] (2026-11-30; in the repository 2026-12-01) -- evaluate every checkpoint the rope RL run writes
# (model_step_N.pth, N = 2000, 4000, ...), one at a time, oldest first: eval_rl.py (25 eval starts, max_q_min, cap 200) for seeds 0 and
# 1, then score.py (the RL's own reward reader + the rope-height rule) -> $ROPE_RL_DIR/eval/<run name>/step_N_s{0,1}.npz + .score.json
# and a line in eval_curve.jsonl. Waits until a checkpoint is 60 s old. Stop: touch $ROPE_RL_DIR/eval/<run name>/STOP.
# With TRAINER_PID (or $ROPE_RL_DIR/logs/trainer.pid): exits when that process is gone and nothing is left to evaluate.
set -u
RUN=${1:?run dir}; NAME=$(basename "$RUN")
source "$(dirname "$(readlink -f "$0")")/paths.sh"
D=$ROPE_RL_DIR; E=$D/eval/$NAME; Y=$REPO/rl/dice/yam_rope
TP=${2:-$(cat "$D/logs/trainer.pid" 2>/dev/null)}
export PYTHONPATH=$REPO:$REPO/external/dice-rl TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} OMP_NUM_THREADS=4
mkdir -p "$E"
log() { echo "[eval_watch $(date '+%m-%d %H:%M:%S')] $*" >> "$E/watch.log"; }
pending() {   # the checkpoints (step, oldest first) that are multiples of 2000 and not evaluated yet
  ls "$RUN"/model_step_*.pth 2>/dev/null | sed 's/.*model_step_\([0-9]*\)\.pth/\1/' | sort -n | while read -r s; do
    [ $((s % 2000)) -eq 0 ] && [ "$s" -gt 0 ] && [ ! -e "$E/step_$s.done" ] && echo "$s"; done
}
log "started (pid $$) on $RUN"
while [ ! -e "$E/STOP" ]; do
  todo=""
  for f in $(pending); do
    [ $(( $(date +%s) - $(stat -c %Y "$RUN/model_step_$f.pth") )) -ge 60 ] && { todo=$f; break; }
  done
  if [ -z "$todo" ]; then
    [ -n "$TP" ] && ! kill -0 "$TP" 2>/dev/null && [ -z "$(pending)" ] && { log "trainer gone and everything evaluated -- exit"; exit 0; }
    python3 -c "import time; time.sleep(120)"; continue
  fi
  log "step $todo: evaluating"
  ok=1
  for S in 0 1; do
    "$PY" "$Y/eval_rl.py" --ckpt "$RUN/model_step_$todo.pth" --seed $S --out "$E/step_${todo}_s$S.npz" >> "$E/eval.log" 2>&1 || ok=0
  done
  "$PY" "$Y/score.py" "$E/step_${todo}_s0.npz" "$E/step_${todo}_s1.npz" >> "$E/score.log" 2>&1 || ok=0
  if [ $ok = 1 ]; then
    "$PY" - "$E" "$todo" >> "$E/eval_curve.jsonl" <<'PYEOF'
import json, sys
E, s = sys.argv[1], int(sys.argv[2]); out = dict(step=s)
for seed in (0, 1):
    out[f"s{seed}"] = json.load(open(f"{E}/step_{s}_s{seed}.score.json"))["summary"]
print(json.dumps(out))
PYEOF
    touch "$E/step_${todo}.done"; log "step $todo: done"
  else
    log "step $todo: FAILED (see eval.log / score.log); retry in 10 min"; python3 -c "import time; time.sleep(600)"
  fi
done
log "STOP -- exit"
