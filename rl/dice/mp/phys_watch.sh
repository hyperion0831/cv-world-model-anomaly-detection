#!/usr/bin/env bash
# phys_watch.sh RUN_DIR TRAINER_PID GPU -- every
# model_step_N.pth (N = 2000, 4000, ...) of an mp RL run, once 60 s old, oldest first: RoboTwin physics (eval_physics_rl.py = the BC's
# protocol: the 25 BC starts, cap 300, seed 0, max_q_min 16) on GPU -> eval_phys/<run>/step_N.json(l) + step_N_frames/, one line per
# checkpoint in eval_phys/<run>/curve.txt. A render hang is resumed from the jsonl (up to 4 tries). Exits when the trainer is gone and
# every checkpoint is evaluated; stop by hand: touch eval_phys/<run>/STOP.
set -u
RUN=${1:?run dir}; TP=${2:?trainer pid}; GPU=${3:?gpu}; NAME=$(basename "$RUN")
source "$(dirname "$(readlink -f "$0")")/paths.sh"; H=$MP_RL_DIR; MP_TOOLS=$REPO/rl/dice/mp
E=$H/eval_phys/$NAME; DATA=${MP_PHYS_DATA:-$MP_BC_DIR/data/mp_bc10_padcorner_ft155k_d10}   # its convert_meta.json (the affine)
BANK=${MP_PHYS_BANK:-$MP_STARTS}
mkdir -p "$E"; log() { echo "[phys_watch $(date '+%m-%d %H:%M:%S')] $*" >> "$E/watch.log"; }
source "$MP_SIM/env.sh"
pending() { ls "$RUN"/model_step_*.pth 2>/dev/null | sed 's/.*model_step_\([0-9]*\)\.pth/\1/' | sort -n | while read -r s; do
  [ $((s % 2000)) -eq 0 ] && [ "$s" -gt 0 ] && [ ! -e "$E/step_$s.json" ] && [ ! -e "$E/step_$s.failed" ] && echo "$s"; done; }
log "started (pid $$) on $RUN, GPU $GPU"
while [ ! -e "$E/STOP" ]; do
  todo=""; for s in $(pending); do [ $(( $(date +%s) - $(stat -c %Y "$RUN/model_step_$s.pth") )) -ge 60 ] && { todo=$s; break; }; done
  if [ -z "$todo" ]; then
    ! kill -0 "$TP" 2>/dev/null && [ -z "$(pending)" ] && { log "trainer gone and everything evaluated -- exit"; exit 0; }
    python3 -c "import time; time.sleep(120)"; continue
  fi
  log "step $todo: physics"
  for try in 1 2 3 4; do [ -f "$E/step_$todo.json" ] && break
    ( cd $RT && CUDA_VISIBLE_DEVICES=$GPU TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 MP_OUT=/tmp/mp_phys_${NAME}_$todo \
      PYTHONPATH=$MP_SIM:$REPO:$REPO/external/dice-rl timeout 2400 $P -u $MP_TOOLS/eval_physics_rl.py \
      --ckpt "$RUN/model_step_$todo.pth" --data $DATA --bank $BANK --out "$E/step_$todo" --cap 300 --save_dir "$E/step_${todo}_frames" ) >> "$E/phys.log" 2>&1
  done
  if [ -f "$E/step_$todo.json" ]; then
    python3 -c "import json,sys; d=json.load(open(sys.argv[1]))['summary']; print(sys.argv[2], ' | '.join(f\"{k} any {v['success_any']}/{v['n']} end {v['success_end']}\" for k, v in d.items()))" \
      "$E/step_$todo.json" "step $todo" >> "$E/curve.txt"
    log "step $todo: done"
  else touch "$E/step_$todo.failed"; log "step $todo: FAILED after 4 tries"; fi
done
log "STOP -- exit"
