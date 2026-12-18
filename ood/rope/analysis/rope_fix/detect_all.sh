#!/bin/bash
# detect_all.sh (2026-12-18): detect_npz.py on every evaluated rollout of noebm_s43 / fixV / fixVHD (10 checkpoints x 2 seeds), as the
# evaluations finish (an npz counts once its score.json exists; seed 0 first, the fixed runs first); loops until all 60 are done. -> res/det/<run>_step<N>_s<S>.npz
cd "$(dirname "$0")"
PY=/home/yiru/venvs/sam3_est/bin/python
BL=/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval/yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346
FX=/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_fix_20261216/eval
declare -A D=([noebm_s43]=$BL [fixV]=$FX/yam_rope_bc2000_bcw2.5_noebm_fixV_s43_1216-221828 [fixVHD]=$FX/yam_rope_bc2000_bcw2.5_noebm_fixVHD_s43_1216-221658)
while true; do
  args=(); left=0
  for s in 0 1; do for r in fixV fixVHD noebm_s43; do for st in $(seq 2000 2000 20000); do
    [ -e ../res/det/${r}_step${st}_s${s}.npz ] && continue
    left=$((left+1))
    [ -e ${D[$r]}/step_${st}_s${s}.score.json ] && args+=("${r}_step${st}_s${s}=${D[$r]}/step_${st}_s${s}.npz")
  done; done; done
  echo "[detect_all $(date +%H:%M)] left $left, ready ${#args[@]}"
  [ $left -eq 0 ] && exit 0
  if [ ${#args[@]} -gt 0 ]; then $PY detect_npz.py "${args[@]:0:3}" || exit 1; else sleep 600; fi   # 3 at a time, so the order is re-checked
done
