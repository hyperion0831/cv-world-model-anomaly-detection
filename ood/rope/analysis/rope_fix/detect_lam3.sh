#!/bin/bash
# detect_lam3.sh (2026-12-18): detect_npz.py on the energy-guided rope run (ASM matched reference, lambda 3, seed 42), evaluation seed 0,
# all 10 checkpoints, for the head-to-head with the fixed runs (user 12-18: follow the narrative of "Stay in Your Comfort Zone" and compare
# how we patch the holes with how it does). -> res/det/lam3_step<N>_s0.npz
cd "$(dirname "$0")"
PY=/home/yiru/venvs/sam3_est/bin/python
D=/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval/yam_rope_bc2000_bcw2.5_ebm_matched_lam3_s42_1201-025855
for st in 4000 8000 12000 16000 20000 2000 6000 10000 14000 18000; do
  [ -e ../res/det/lam3_step${st}_s0.npz ] && continue
  $PY detect_npz.py lam3_step${st}_s0=$D/step_${st}_s0.npz || exit 1
done
echo "[detect_lam3 $(date +%H:%M)] done"
