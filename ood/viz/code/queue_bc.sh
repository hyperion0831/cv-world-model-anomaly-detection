#!/bin/bash
# queue_bc.sh (2026-12-21): after cz_masks.py, the rope detector on the two BC evaluations (reference row of the rope raster) -> rope_fix_20261216/res/det/bc_base_s{0,1}.npz
while pgrep -f cz_masks.py > /dev/null; do sleep 10; done
/home/yiru/venvs/sam3_est/bin/python /home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216/code/detect_npz.py bc_base_s0=/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval/bc_base_s0.npz bc_base_s1=/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval/bc_base_s1.npz
