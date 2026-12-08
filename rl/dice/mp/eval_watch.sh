#!/usr/bin/env bash
# eval_watch.sh RUN_DIR TRAINER_PID -- = rl/dice/yam_rope/eval_watch.sh for the mp RL: every model_step_N.pth (N = 2000,
# 4000, ...) once it is 60 s old, oldest first: eval_rl.py (25 eval starts, max_q_min, cap 300) for seeds 0 and 1, scored with the mp
# Robometer LoRA -> eval/<run>/step_N_s{0,1}.npz + .score.json + a line in eval_curve.jsonl. Stop: touch eval/<run>/STOP; exits when the
# trainer is gone and nothing is left.
set -u
source "$(dirname "$(readlink -f "$0")")/paths.sh"
RUN=${1:?run dir}; TP=${2:-}; H=$MP_RL_DIR; NAME=$(basename "$RUN"); E=$H/eval/$NAME
SOCK=$MP_RM_SOCK
export PYTHONPATH=$REPO:$REPO/external/dice-rl TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4
mkdir -p "$E"; log() { echo "[eval_watch $(date '+%m-%d %H:%M:%S')] $*" >> "$E/watch.log"; }
pending() { ls "$RUN"/model_step_*.pth 2>/dev/null | sed 's/.*model_step_\([0-9]*\)\.pth/\1/' | sort -n | while read -r s; do
  [ $((s % 2000)) -eq 0 ] && [ "$s" -gt 0 ] && [ ! -e "$E/step_$s.done" ] && echo "$s"; done; }
log "started (pid $$) on $RUN"
while [ ! -e "$E/STOP" ]; do
  todo=""; for f in $(pending); do [ $(( $(date +%s) - $(stat -c %Y "$RUN/model_step_$f.pth") )) -ge 60 ] && { todo=$f; break; }; done
  if [ -z "$todo" ]; then
    [ -n "$TP" ] && ! kill -0 "$TP" 2>/dev/null && [ -z "$(pending)" ] && { log "trainer gone and everything evaluated -- exit"; exit 0; }
    python3 -c "import time; time.sleep(120)"; continue
  fi
  # one evaluation at a time on the card (the IWS and the physics evaluation together ran the 32 GB card out of
  # memory at 2k): this checkpoint's physics evaluation (phys_watch.sh -> eval_phys/<run>/step_N.json | .failed) goes first
  PE=$H/eval_phys/$NAME
  if [ -d "$PE" ] && [ ! -e "$PE/step_$todo.json" ] && [ ! -e "$PE/step_$todo.failed" ]; then python3 -c "import time; time.sleep(60)"; continue; fi
  log "step $todo: evaluating"; ok=1
  for S in 0 1; do
    ( cd $REPO && $PY rl/dice/mp/eval_rl.py --ckpt "$RUN/model_step_$todo.pth" --seed $S --out "$E/step_${todo}_s$S.npz" --bank $H/banks/eval25/manifest.json \
      --socket $SOCK ) >> "$E/eval.log" 2>&1 || ok=0
  done
  if [ $ok = 1 ]; then
    $PY - "$E" "$todo" >> "$E/eval_curve.jsonl" <<'PYEOF'
import json, sys
E, s = sys.argv[1], int(sys.argv[2]); out = dict(step=s)
for seed in (0, 1):
    out[f"s{seed}"] = json.load(open(f"{E}/step_{s}_s{seed}.score.json"))["summary"]
print(json.dumps(out))
PYEOF
    touch "$E/step_$todo.done"; log "step $todo: done"
  else   # up to 3 tries before the checkpoint is given up
    n=$(( $(cat "$E/step_$todo.tries" 2>/dev/null || echo 0) + 1 )); echo $n > "$E/step_$todo.tries"
    if [ $n -ge 3 ]; then log "step $todo: FAILED $n times (see eval.log) -- given up"; touch "$E/step_$todo.done"
    else log "step $todo: FAILED (try $n, see eval.log); again in 5 min"; python3 -c "import time; time.sleep(300)"; fi
  fi
done
log "STOP -- exit"
