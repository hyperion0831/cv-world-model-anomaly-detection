#!/usr/bin/env bash
# link_assets.sh [OLD_REPO] -- fill data/, outputs/ and output/ of this repository with links to the models and datasets the configs and
# launchers read (they are not in git). The directories that runs write into are real directories here, and only their inputs are links,
# so run outputs stay here (an existing demo set is the exception: see data/wm_demos). Running it again adds what is missing and changes nothing else.
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
O=${1:-/home/yiru/Documents/interactive_world_sim}
miss=0
link() {   # link <path in this repository> [<path in OLD_REPO>, default the same]
  local dst=$1 src=$O/${2:-$1}
  [ -e "$dst" ] && return
  [ -e "$src" ] || { echo "missing $src"; miss=$((miss + 1)); return; }
  mkdir -p "$(dirname "$dst")" && ln -s "$(readlink -f "$src")" "$dst"
}
each() { local d=$1 s=${2:-$1} p; mkdir -p "$d"; for p in "$O/$s"/*; do [ -e "$p" ] && link "$d/$(basename "$p")" "$s/$(basename "$p")"; done; }

# ---- datasets
for p in mujoco yam rope robotwin robotwin_assets wm_demo; do link data/$p; done
each data/dice; each data/wm_demos                                  # recording into a linked demo set adds to the old one: give a new --out

# ---- world models, estimator, reward models
for p in pusht_real iws_sim_s5_stage2_long robotwin_wm robotwinckpt robometer_4b robometer_lora_yam_rope_20261130 robometer_lora_mp_20261201 \
         11-11/expc/lp_e10_inview_prod lp_iws_rl_20261126 diagnostics/bottle_pose_20260915 diagnostics/lp_iws_bc_20261126; do link outputs/$p; done
link interactive_world_sim/algorithms/common/metrics/i3d_torchscript.pt

# ---- PushT
each output/pushtckpt
each outputs/delta_rl_20261119/bc; each outputs/delta_rl_20261119/data

# ---- YAM rope (rl/dice/yam_rope/paths.sh)
for p in s3_run s2_ckpt teleop; do link outputs/yam_rope_v2_wm_20261127/$p; done
each outputs/yam_rope_v2_wm_20261127/bc/data; each outputs/yam_rope_v2_wm_20261127/bc/runs
each outputs/yam_rope_rl_20261130/data; each outputs/yam_rope_rl_20261130/banks

# ---- move_pillbottle_pad (rl/dice/mp/paths.sh)
M=outputs/move_pillbottle_pad_20261129
link outputs/mp/wm/s3_65k_dyn_155k.ckpt $M/teleop/ckpt_ft/s3_65k_dyn_155k.ckpt
link outputs/mp/wm/config.yaml          $M/teleop/ckpt/config_local.yaml
link outputs/mp/bc_starts               $M/bc_starts_20261201
each outputs/mp/bc/data $M/bc10_20261203_ft155k/data; each outputs/mp/bc/runs $M/bc10_20261203_ft155k/runs
each outputs/mp/rl/data $M/ctrl_20261203/data; each outputs/mp/rl/banks $M/ctrl_20261203/banks
echo "link_assets: done, $miss missing"
