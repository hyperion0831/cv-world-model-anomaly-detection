#!/bin/bash
# eval_watch.sh (2026-12-06) -- every new checkpoint of arms B and C, one at a time: ood/eval_rl.py (20 train + 20 test starts, SAM3 success, the detector only watching) -> eval/<arm>/. Ends when both trainers are gone. Never
# touches the training.
set -u
R=/home/yiru/Documents/iws_dice; O=$R/outputs/ood_rl_20261206; PY=$HOME/venvs/sam3_est/bin/python
export PYTHONPATH=$R:$R/external/dice-rl:$R/external/gym-aloha IWS_REPO=$R IWS_DICE_DATA_DIR=$O/data/ours_medium_up11_bc20_d01_sam3 CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CAP=${CAP:-4.0}   # GB of GPU memory for an eval; it waits until CAP + 1.5 GB are free, so that it cannot push a training out of memory
unset PYOPENGL_PLATFORM; cd $R
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $O/logs/eval.log; }
while true; do
  todo=""; alive=0
  for a in B C; do p=$(cat $O/logs/${a}_sam3_bcw0.5_s42.pid 2>/dev/null); [ -n "$p" ] && kill -0 $p 2>/dev/null && alive=1; done
  for k in $(ls $O/rl/*/[BC]_sam3_bcw0.5_s42_*/model_step_*.pth 2>/dev/null | sed -E 's/.*model_step_([0-9]+)\.pth$/\1 &/' | sort -n | cut -d' ' -f2); do
    a=$(basename $(dirname $k) | cut -c1); s=$(basename $k .pth); s=${s#model_step_}; [ -f $O/eval/$a/done_$s ] || { todo="$a $s $k"; break; }
  done
  if [ -n "$todo" ]; then
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$free" -lt $(python3 -c "print(int(($CAP+1.5)*1024))") ] && { [ "${said:-}" = "$todo" ] || log "waiting for GPU memory ($free MiB free) for: ${todo%% /*}"; said=$todo; python3 -c 'import time; time.sleep(60)'; continue; }
    set -- $todo; mkdir -p $O/eval/$1; python3 -c "import time; time.sleep(30)"; t0=$(date +%s)
    if nice -n 10 $PY -u ood/eval_rl.py $3 --gpu-gb $CAP --group 4 --out $O/eval/$1 > $O/eval/$1/step_$2.log 2>&1; then
      touch $O/eval/$1/done_$2; for b in train test; do log "arm $1 $(grep -a '^\[eval\]' $O/eval/$1/step_$2.log | grep "\"bank\": \"$b\"" | $PY -c "import json,sys; d=json.loads(sys.stdin.read()[6:]); print(f\"step {d['step']} {d['bank']}: success {d['success']}/{d['n']}, without alarm {d['clean']}, wins under 60 steps {d['fast_wins_lt60']}, alarmed {d['alarmed']}, win steps median {d['win_steps_median']}\")") | $(( $(date +%s) - t0 )) s"; done
    else log "arm $1 step $2: EVAL FAILED (eval/$1/step_$2.log), retry in 10 min"; python3 -c "import time; time.sleep(600)"; fi
    continue
  fi
  [ $alive = 0 ] && { log "both trainers gone, all checkpoints evaluated"; exit 0; }
  python3 -c "import time; time.sleep(60)"
done
